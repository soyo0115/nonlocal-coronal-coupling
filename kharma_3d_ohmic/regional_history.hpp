#pragma once

#include "boundary_types.hpp"
#include "domain.hpp"
#include "native_geometry_drive.hpp"
#include "native_ohmic_readout.hpp"
#include "ohmic_transport.hpp"

#include <stdexcept>

namespace agn_pilot {

// Each row has two blocks (receiver sheath, source shell). Keep the
// orientation numerator and denominator separate through the MPI sum.
enum RegionColumn {
  qp, q4, current_sq, orientation_num, orientation_den, mass,
  q_log_beta, q_gate_margin, volume, region_columns
};

struct SourceMode {
  bool enabled;
  GeometryDrive shape;
};

inline void AddSourceMode(parthenon::ParameterInput* pin, parthenon::StateDescriptor& pkg) {
  const bool enabled=pin->GetOrAddBoolean("agn_mode","enabled",false);
  SourceMode mode{enabled,{}};
  if (enabled) {
    auto& s=mode.shape;
    s={6.,8.,pin->GetReal("agn_mode","theta_lo"),pin->GetReal("agn_mode","theta_hi"),
          pin->GetReal("agn_mode","phi_center"),pin->GetReal("agn_mode","phi_half_width"),
          0.,.5,1.};
    constexpr double pi=3.14159265358979323846;
    if (!(0.<s.th_lo && s.th_lo<s.th_hi && s.th_hi<pi && std::isfinite(s.phi_center)
          && 0.<s.phi_half_width && s.phi_half_width<pi)) {
      throw std::invalid_argument("Invalid projected source-mode support");
    }
  }
  pkg.AllParams().Add("agn_source_mode",mode);
}

struct RegionalReduction {
  using value_type=Real[];
  static constexpr int legacy_columns=2*region_columns;
  static constexpr int columns=legacy_columns+3;
  int value_count=legacy_columns;
  const VariablePack<Real> prims;
  const VarMap map;
  const IndexRange3 box;
  const Kokkos::Array<bool,BOUNDARY_NFACES> physical;
  const OhmicTransport opt;
  const SourceMode mode;
  const double gam, pulse;
  const double phi_period;
  const int ndim;

  KOKKOS_INLINE_FUNCTION void operator()(int n, value_type result) const {
    const int ni=box.ie-box.is+1, nj=box.je-box.js+1;
    const int i=box.is+n%ni, j=box.js+(n/ni)%nj, k=box.ks+n/(ni*nj);
    constexpr auto c=Loci::center;
    const auto& g=prims.GetCoords();
    GReal xe[GR_DIM];
    g.coord_embed(k,j,i,c,xe);
    const auto r=xe[1];
    constexpr double pi_half=1.57079632679489661923;
    const auto lat=::fabs(xe[2]-pi_half);
    const bool receiver=r>=3. && r<5. && lat>=.35 && lat<.8;
    const bool source=r>=opt.r_lo && r<opt.r_hi;
    if (!receiver && !source) return;

    const int index[3]{i,j,k}, lo[3]{box.is,box.js,box.ks}, hi[3]{box.ie,box.je,box.ke};
    int toward[3]{};
    for (int d=0; d<ndim; ++d) {
      if (physical[2*d] && index[d]==lo[d]) toward[d]=1;
      if (physical[2*d+1] && index[d]==hi[d]) toward[d]=-1;
    }
    auto closure=opt.closure;
    if (source && pulse>0. && r>opt.r_lo) {
      const double x=(2.*r-opt.r_lo-opt.r_hi)/(opt.r_hi-opt.r_lo);
      closure.eta_anom+=pulse*::exp(1.-1./(1.-x*x));
    }
    const auto rd=native_readout(g,prims,map,k,j,i,ndim,toward,closure,gam);
    const auto s=read_cell(g,prims,map,k,j,i);
    const double dV=s.sqrt_gamma*g.CellVolume(k,j,i);
    const Vector B{ s.lapse*s.B.x, s.lapse*s.B.y, s.lapse*s.B.z };
    const double B2=dot(B,s.g.lower(B));

    GReal xn[GR_DIM], bn[GR_DIM]{0.,B.x,B.y,B.z}, be[GR_DIM];
    g.coord(k,j,i,c,xn);
    g.coords.con_vec_to_embed(xn,bn,be);
    GReal metric[GR_DIM][GR_DIM];
    g.coords.gcov_embed(xe,metric);
    const double rr=metric[1][1], rp=metric[1][3], pp=metric[3][3];
    // The same radial-first Kerr-Schild orthonormal triad as in the 2D fit.
    const double br=(rr*be[1]+rp*be[3])/::sqrt(rr);
    const double bp=::sqrt(::fmax(0.,pp-rp*rp/rr))*be[3];
    const double rho=prims(map.RHO,k,j,i), u=prims(map.UU,k,j,i);
    FourVectors f;
    GRMHD::calc_4vecs(g,prims,map,k,j,i,c,f);
    double comoving_B2=0.;
    for (int mu=0; mu<GR_DIM; ++mu) comoving_B2+=f.bcon[mu]*f.bcov[mu];
    const double inertia=rho+gam*u+comoving_B2;
    const double alpha_j=::sqrt(rd.point.conduction_sq)/::fmax(1.e-20,::sqrt(inertia));
    const double pressure=(gam-1.)*u;
    const double beta=2.*pressure/::fmax(1.e-300,comoving_B2);
    const double gate=(alpha_j-closure.current_cut)/closure.current_width;
    const auto add=[&](int region) {
      auto row=result+region*region_columns;
      row[qp]+=rd.heat*dV;
      row[q4]+=rd.heat*dV*s.lapse;
      row[current_sq]+=rd.point.conduction_sq*dV;
      row[orientation_num]+=br*bp*dV;
      row[orientation_den]+=B2*dV;
      row[mass]+=rho*rd.point.lorentz*dV;
      row[q_log_beta]+=rd.heat*::log10(::fmax(1.e-300,beta))*dV;
      row[q_gate_margin]+=rd.heat*gate*dV;
      row[volume]+=dV;
    };
    if (receiver) add(0);
    if (source) add(1);
    if (source && mode.enabled) {
      // E2 = -dot(A_theta). This is the same discrete curl used by the
      // forced geometry branch, for a unit rate of its vector potential.
      const auto line=[&](int kk,int jj,int ii) {
        return -native_unit_edge_potential(g,mode.shape,kk,jj,ii,false,phi_period);
      };
      const auto native_basis=geometry_B_rate(g,line,k,j,i,false);
      const Vector basis{s.lapse*native_basis.x,s.lapse*native_basis.y,s.lapse*native_basis.z};
      const auto basis_cov=s.g.lower(basis);
      result[legacy_columns]+=dot(B,basis_cov)*dV;
      result[legacy_columns+1]+=dot(basis,basis_cov)*dV;
      if (r>opt.r_lo) {
        const double x=(2.*r-opt.r_lo-opt.r_hi)/(opt.r_hi-opt.r_lo);
        const double density_gate=closure.density_cut>0. ?
          agn_pilot::gate((rho-closure.density_cut)/closure.density_width) : 1.;
        result[legacy_columns+2]+=rd.point.conduction_sq*density_gate*agn_pilot::gate(gate)
                                    *::exp(1.-1./(1.-x*x))*dV;
      }
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type result) const {
    for (int n=0; n<value_count; ++n) result[n]=0.;
  }
  KOKKOS_INLINE_FUNCTION void join(value_type result, const value_type update) const {
    for (int n=0; n<value_count; ++n) result[n]+=update[n];
  }
};

inline std::vector<Real> RegionalHistory(parthenon::MeshData<Real>* md) {
  using namespace parthenon;
  auto* pm=md->GetMeshPointer();
  const auto opt=pm->packages.Get("B_CT")->Param<OhmicTransport>("agn_ohm");
  const auto mode=pm->packages.Get("B_CT")->Param<SourceMode>("agn_source_mode");
  const double period=pm->mesh_size.xmax(X3DIR)-pm->mesh_size.xmin(X3DIR);
  if (mode.enabled && (pm->ndim!=3 || !(period>2.*mode.shape.phi_half_width)
                       || opt.r_lo!=mode.shape.r_lo || opt.r_hi!=mode.shape.r_hi)) {
    throw std::invalid_argument("Source projection needs the fixed 3D probe shell and valid azimuth period");
  }
  const auto gam=1.+pm->packages.Get("eos")->Param<Real>("gm1");
  const auto& clock=pm->packages.Get("Globals")->AllParams();
  const double t=clock.Get<double>("time_substep_end");
  // Initial/restart history is a left-limit common initial state. Do not
  // borrow the final RK stage's scratch Q for any output row.
  const double pulse=clock.Get<bool>("in_loop") && t>=opt.t_on && t<opt.t_off
                         ? opt.pulse_amplitude : 0.;
  const int count=mode.enabled ? RegionalReduction::columns : RegionalReduction::legacy_columns;
  std::vector<Real> result(count,0.);
  for (int b=0; b<md->NumBlocks(); ++b) {
    auto* rc=md->GetBlockData(b).get();
    auto block=rc->GetBlockPointer();
    PackIndexMap map;
    const auto& prims=rc->PackVariables({"prims.rho","prims.u","prims.uvec","prims.B"},map);
    const auto box=KDomain::GetRange(rc,IndexDomain::interior);
    Kokkos::Array<bool,BOUNDARY_NFACES> physical{};
    for (int f=0; f<BOUNDARY_NFACES; ++f)
      physical[f]=KBoundaries::IsPhysicalBoundary(block,static_cast<BoundaryFace>(f));
    const int n=(box.ie-box.is+1)*(box.je-box.js+1)*(box.ke-box.ks+1);
    const RegionalReduction reduce{count,prims,VarMap(map,false),box,
                                  physical,opt,mode,gam,pulse,period,pm->ndim};
    Real local[RegionalReduction::columns]{};
    Kokkos::parallel_reduce("agn_ohm_regional_history",n,reduce,local);
    for (int c=0; c<count; ++c) result[c]+=local[c];
  }
  return result;
}

} // namespace agn_pilot
