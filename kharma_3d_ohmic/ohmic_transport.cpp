#include "ohmic_transport.hpp"
#include "boundary_types.hpp"
#include "domain.hpp"
#include "native_ohmic_readout.hpp"
#include "staggered_ohmic_flux.hpp"

#include <stdexcept>

using namespace parthenon;

namespace agn_pilot {
namespace {

// Slots in the block-local cell scratch pack. Q is the instantaneous stage
// readout, not an extra source of conserved energy.
constexpr int jq=3, eta=4, heat=5;

struct CellPack {
  const GRCoordinates& g;
  const VariablePack<Real>& prims, &scratch;
  VarMap map;

  KOKKOS_INLINE_FUNCTION OhmicSample operator()(int i, int j, int k) const {
    const auto s=read_cell(g,prims,map,k,j,i);
    return {s.g,{scratch(0,k,j,i),scratch(1,k,j,i),scratch(2,k,j,i)},
            s.wv,scratch(jq,k,j,i),scratch(eta,k,j,i)};
  }
};

struct EdgePack {
  const VariablePack<Real>& pack;
  KOKKOS_INLINE_FUNCTION double operator()(int d, int i, int j, int k) const {
    return pack(d==0 ? E1 : d==1 ? E2 : E3,0,k,j,i);
  }
};

} // namespace

void AddOhmicTransport(ParameterInput* pin, StateDescriptor& pkg) {
  auto& p=pkg.AllParams();
  const bool active=pin->GetOrAddBoolean("agn_ohm","enabled",false);
  p.Add("agn_ohm_enabled",active);
  if (!active) return;
  if (pin->GetOrAddString("eos","type","IdealGas")!="IdealGas") {
    throw std::invalid_argument("AGN Ohm transport requires the gamma-law EOS");
  }
  if (Globals::nghost<2) throw std::invalid_argument("AGN Ohm transport needs two ghost cells");
  OhmicTransport s{
    {pin->GetOrAddReal("agn_ohm","eta_bg",0.),
     pin->GetOrAddReal("agn_ohm","eta_anom",1.e-4),
     pin->GetOrAddReal("agn_ohm","current_cut",0.413017456),
     pin->GetOrAddReal("agn_ohm","current_width",0.0413017456),
     pin->GetOrAddReal("agn_ohm","density_cut",3.e-4),
     pin->GetOrAddReal("agn_ohm","density_width",3.e-5)},
    pin->GetReal("agn_ohm","dt_max"),
    pin->GetOrAddReal("agn_ohm","pulse_eta",0.),
    pin->GetOrAddReal("agn_ohm","t_on",0.),
    pin->GetOrAddReal("agn_ohm","t_off",0.5),
    pin->GetOrAddReal("agn_ohm","r_lo",6.),
    pin->GetOrAddReal("agn_ohm","r_hi",8.)};
  if (!(s.dt_max>0. && std::isfinite(s.dt_max) && s.closure.eta_bg>=0. &&
        s.closure.eta_anom>=0. && s.closure.current_width>0. && s.closure.density_width>0. &&
        s.pulse_amplitude>=0. && s.t_off>s.t_on && s.r_hi>s.r_lo)) {
    throw std::invalid_argument("Invalid AGN Ohm transport parameters");
  }
  p.Add("agn_ohm",s);
  pkg.AddField(cells_name,Metadata(std::vector<MetadataFlag>{Metadata::Real,Metadata::Derived,
      Metadata::Cell,Metadata::OneCopy},std::vector<int>{6}));
  pkg.AddField(current_edge_name,Metadata({Metadata::Real,Metadata::Derived,
      Metadata::Edge,Metadata::OneCopy}));
  pkg.AddField(emf_name,Metadata({Metadata::Real,Metadata::Derived,
      Metadata::Edge,Metadata::OneCopy,Metadata::FillGhost}));
}

TaskStatus CalculateOhmicEMF(MeshData<Real>* md, double t) {
  auto pm=md->GetMeshPointer();
  const auto opt=pm->packages.Get("B_CT")->Param<OhmicTransport>("agn_ohm");
  const auto gam=1.+pm->packages.Get("eos")->Param<Real>("gm1");
  const int ndim=pm->ndim;
  const auto amp=(t>=opt.t_on && t<opt.t_off) ? opt.pulse_amplitude : 0.;
  // At a physical edge the native curl is one-sided; exterior cell source
  // samples are zero. At block edges the same synchronized primitives enter
  // the stencil on both sides of the exchange.
  for (int bl=0; bl<md->NumBlocks(); ++bl) {
    auto* rc=md->GetBlockData(bl).get();
    auto block=rc->GetBlockPointer();
    const auto interior=KDomain::GetRange(rc,IndexDomain::interior);
    const auto halo=KDomain::GetRange(rc,IndexDomain::interior,-1,1);
    bool phys[BOUNDARY_NFACES];
    for (int f=0; f<BOUNDARY_NFACES; ++f)
      phys[f]=KBoundaries::IsPhysicalBoundary(block,static_cast<BoundaryFace>(f));
    PackIndexMap map;
    const auto& P=rc->PackVariables({"prims.rho","prims.u","prims.uvec","prims.B"},map);
    const VarMap prims(map,false);
    const auto& C=rc->PackVariables(std::vector<std::string>{cells_name});
    const auto& J=rc->PackVariables(std::vector<std::string>{current_edge_name});
    const auto& E=rc->PackVariables(std::vector<std::string>{emf_name});
    block->par_for("agn_ohm_cell",halo.ks,halo.ke,halo.js,halo.je,halo.is,halo.ie,
      KOKKOS_LAMBDA(int k,int j,int i) {
        const int index[3]{i,j,k};
        const int lo[3]{interior.is,interior.js,interior.ks};
        const int hi[3]{interior.ie,interior.je,interior.ke};
        int into[3]{};
        for (int d=0; d<ndim; ++d) {
          if ((phys[2*d] && index[d]<lo[d]) || (phys[2*d+1] && index[d]>hi[d])) {
            for (int s=0; s<=heat; ++s) C(s,k,j,i)=0.;
            return;
          }
          if (phys[2*d] && index[d]==lo[d]) into[d]=1;
          if (phys[2*d+1] && index[d]==hi[d]) into[d]=-1;
        }
        const auto& g=P.GetCoords();
        auto closure=opt.closure;
        if (amp>0.) {
          const auto r=g.r(k,j,i);
          if (opt.r_lo<r && r<opt.r_hi) {
            const double x=(2.*r-opt.r_lo-opt.r_hi)/(opt.r_hi-opt.r_lo);
            closure.eta_anom+=amp*::exp(1.-1./(1.-x*x));
          }
        }
        const auto read=native_readout(g,P,prims,k,j,i,ndim,into,closure,gam);
        for (int d=0; d<3; ++d) C(d,k,j,i)=component(read.sources.current,d);
        C(jq,k,j,i)=read.sources.charge;
        C(eta,k,j,i)=read.eta;
        C(heat,k,j,i)=read.heat;
      });

    for (int d=0; d<3; ++d) {
      const TE edge=d==0 ? E1 : d==1 ? E2 : E3;
      auto b=KDomain::GetRange(rc,IndexDomain::interior,edge);
      // Transverse interpolation needs one halo along each edge's own axis.
      if (d==0) { --b.is; ++b.ie; }
      if (d==1 && ndim>=2) { --b.js; ++b.je; }
      if (d==2 && ndim>=3) { --b.ks; ++b.ke; }
      block->par_for("agn_ohm_edge_current",b.ks,b.ke,b.js,b.je,b.is,b.ie,
        KOKKOS_LAMBDA(int k,int j,int i) {
          const int q[3]{i,j,k};
          const CellPack cells{P.GetCoords(),P,C,prims};
          J(edge,0,k,j,i)=own_edge_current(cells,d,ndim,q);
        });
    }
    for (int d=0; d<3; ++d) {
      const TE edge=d==0 ? E1 : d==1 ? E2 : E3;
      const auto b=KDomain::GetRange(rc,IndexDomain::interior,edge);
      block->par_for("agn_ohm_edge_emf",b.ks,b.ke,b.js,b.je,b.is,b.ie,
        KOKKOS_LAMBDA(int k,int j,int i) {
          const int q[3]{i,j,k};
          const CellPack cells{P.GetCoords(),P,C,prims};
          E(edge,0,k,j,i)=collocated_ohmic_emf(sample_at_edge(cells,d,ndim,q),
              EdgePack{J},d,ndim,q);
        });
    }
  }
  return TaskStatus::complete;
}

TaskStatus ApplyOhmicFluxes(MeshData<Real>* md) {
  const int ndim=md->GetMeshPointer()->ndim;
  for (int bl=0; bl<md->NumBlocks(); ++bl) {
    auto* rc=md->GetBlockData(bl).get();
    auto block=rc->GetBlockPointer();
    const auto& total=rc->PackVariables(std::vector<std::string>{"B_CT.emf"});
    const auto& E=rc->PackVariables(std::vector<std::string>{emf_name});
    const auto& B=rc->PackVariables(std::vector<std::string>{"prims.B"});
    const auto& U=rc->PackVariablesAndFluxes(std::vector<std::string>{"cons.u"});
    for (int d=0; d<3; ++d) {
      const TE edge=d==0 ? E1 : d==1 ? E2 : E3;
      const auto b=KDomain::GetRange(rc,IndexDomain::interior,edge);
      block->par_for("agn_ohm_add_emf",b.ks,b.ke,b.js,b.je,b.is,b.ie,
        KOKKOS_LAMBDA(int k,int j,int i) {
          const auto perturb=E(edge,0,k,j,i);
          if (perturb!=0.) total(edge,0,k,j,i)+=perturb;
        });
    }
    for (int d=0; d<ndim; ++d) {
      const TE face=d==0 ? F1 : d==1 ? F2 : F3;
      const Loci locus=d==0 ? Loci::face1 : d==1 ? Loci::face2 : Loci::face3;
      const auto b=KDomain::GetRange(rc,IndexDomain::interior,face);
      block->par_for("agn_ohm_energy_flux",b.ks,b.ke,b.js,b.je,b.is,b.ie,
        KOKKOS_LAMBDA(int k,int j,int i) {
          const auto& G=B.GetCoords();
          const int q[3]{i,j,k};
          const int il=i-(d==0), jl=j-(d==1), kl=k-(d==2);
          const Vector bface{.5*(B(0,k,j,i)+B(0,kl,jl,il)),
                             .5*(B(1,k,j,i)+B(1,kl,jl,il)),
                             .5*(B(2,k,j,i)+B(2,kl,jl,il))};
          const SpatialMetric g{G.gcov(locus,j,i,1,1),G.gcov(locus,j,i,1,2),
              G.gcov(locus,j,i,1,3),G.gcov(locus,j,i,2,2),G.gcov(locus,j,i,2,3),
              G.gcov(locus,j,i,3,3)};
          const double lapse=1./::sqrt(-G.gcon(locus,j,i,0,0));
          const double flux=g0_matched_energy_flux(EdgePack{E},g,bface,lapse,d,ndim,q);
          if (flux!=0.) U.flux(d+1,0,k,j,i)+=flux;
        });
    }
  }
  return TaskStatus::complete;
}

} // namespace agn_pilot
