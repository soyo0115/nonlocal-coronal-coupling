#include "geometry_transport.hpp"

#include "domain.hpp"
#include "grmhd_functions.hpp"
#include "native_geometry_drive.hpp"

#include <stdexcept>

namespace agn_pilot {
using namespace parthenon;

void AddGeometryTransport(ParameterInput* pin, StateDescriptor& pkg) {
  auto& p=pkg.AllParams();
  const bool enabled=pin->GetOrAddBoolean("agn_geometry","enabled",false);
  p.Add("agn_geometry_enabled",enabled);
  if (!enabled) return;
  GeometryDrive shape{
    pin->GetReal("agn_geometry","r_lo"),pin->GetReal("agn_geometry","r_hi"),
    pin->GetReal("agn_geometry","theta_lo"),pin->GetReal("agn_geometry","theta_hi"),
    pin->GetReal("agn_geometry","phi_center"),pin->GetReal("agn_geometry","phi_half_width"),
    pin->GetReal("agn_geometry","t_on"),pin->GetReal("agn_geometry","duration"),
    pin->GetReal("agn_geometry","amplitude")};
  constexpr double pi=3.14159265358979323846;
  if (!(shape.r_lo>0. && shape.r_hi>shape.r_lo && std::isfinite(shape.r_hi)
        && shape.th_lo>0. && shape.th_hi>shape.th_lo && shape.th_hi<pi
        && std::isfinite(shape.phi_center) && shape.phi_half_width>=0.
        && shape.phi_half_width<pi && shape.duration>0. && std::isfinite(shape.duration)
        && std::isfinite(shape.t_on) && std::isfinite(shape.amplitude))) {
    throw std::invalid_argument("Invalid compact AGN geometry-drive parameters");
  }
  p.Add("agn_geometry",shape);
  pkg.AddField(geometry_emf_name,Metadata({Metadata::Real,Metadata::Derived,
      Metadata::Edge,Metadata::OneCopy,Metadata::FillGhost}));
}

TaskStatus CalculateGeometryEMF(MeshData<Real>* md, double t) {
  auto* pm=md->GetMeshPointer();
  const bool axisymmetric=pm->ndim==2;
  const double period=pm->mesh_size.xmax(X3DIR)-pm->mesh_size.xmin(X3DIR);
  const auto drive=pm->packages.Get("B_CT")->Param<GeometryDrive>("agn_geometry");
  const double rate=drive.emf_rate(t);
  if ((axisymmetric && drive.phi_half_width!=0.) ||
      (!axisymmetric && !(period>2.*drive.phi_half_width))) {
    throw std::invalid_argument("Geometry azimuthal support is incompatible with this mesh");
  }
  for (int b=0; b<md->NumBlocks(); ++b) {
    auto* rc=md->GetBlockData(b).get();
    auto block=rc->GetBlockPointer();
    if (!block->coords.coords.is_spherical() || !block->coords.coords.is_ks()) {
      throw std::invalid_argument("Geometry drive requires Kerr-Schild spherical embedding");
    }
    const auto& e=rc->PackVariables(std::vector<std::string>{geometry_emf_name});
    for (auto edge:{E1,E2,E3}) {
      const auto q=KDomain::GetRange(rc,IndexDomain::interior,edge);
      block->par_for("agn_geometry_edge",q.ks,q.ke,q.js,q.je,q.is,q.ie,
        KOKKOS_LAMBDA(int k,int j,int i) {
          e(edge,0,k,j,i)=0.;
          if (edge!=E2 || rate==0.) return;
          const auto& G=e.GetCoords();
          e(edge,0,k,j,i)=rate*native_unit_edge_potential(G,drive,k,j,i,axisymmetric,period)
                                  /G.Volume<E2>(k,j,i);
        });
    }
  }
  return TaskStatus::complete;
}

TaskStatus AddGeometryEMF(MeshData<Real>* md) {
  for (int b=0; b<md->NumBlocks(); ++b) {
    auto* rc=md->GetBlockData(b).get();
    auto block=rc->GetBlockPointer();
    const auto& e=rc->PackVariables(std::vector<std::string>{geometry_emf_name});
    const auto& total=rc->PackVariables(std::vector<std::string>{"B_CT.emf"});
    const auto q=KDomain::GetRange(rc,IndexDomain::interior,E2);
    block->par_for("agn_geometry_add_edge",q.ks,q.ke,q.js,q.je,q.is,q.ie,
      KOKKOS_LAMBDA(int k,int j,int i) {
        const Real v=e(E2,0,k,j,i);
        if (v!=0.) total(E2,0,k,j,i)+=v;
      });
  }
  return TaskStatus::complete;
}

TaskStatus AddGeometryWork(MeshData<Real>* md, MeshData<Real>* mdudt) {
  const bool axisymmetric=md->GetMeshPointer()->ndim==2;
  for (int b=0; b<md->NumBlocks(); ++b) {
    auto* rc=md->GetBlockData(b).get();
    auto block=rc->GetBlockPointer();
    const auto& e=rc->PackVariables(std::vector<std::string>{geometry_emf_name});
    PackIndexMap primitive_map;
    const auto& p=rc->PackVariables(std::vector<std::string>{"prims.uvec","prims.B"},primitive_map);
    const VarMap mp(primitive_map,false);
    const auto& du=mdudt->GetBlockData(b)->PackVariables(std::vector<std::string>{"cons.u"});
    const auto& ds=mdudt->GetBlockData(b)->PackVariables(std::vector<std::string>{"cons.uvec"});
    const auto q=KDomain::GetRange(rc,IndexDomain::interior);
    block->par_for("agn_geometry_work",q.ks,q.ke,q.js,q.je,q.is,q.ie,
      KOKKOS_LAMBDA(int k,int j,int i) {
        constexpr auto ctr=Loci::center;
        const auto& G=e.GetCoords();
        const auto line=[&](int kk,int jj,int ii) {
          return G.Volume<E2>(kk,jj,ii)*e(E2,0,kk,jj,ii);
        };
        const auto dB=geometry_B_rate(G,line,k,j,i,axisymmetric);
        if (dB.x==0. && dB.y==0. && dB.z==0.) return;
        FourVectors fv;
        GRMHD::calc_4vecs(G,p,mp,k,j,i,ctr,fv);
        double metric[4][4];
        G.gcov(ctr,j,i,metric);
        const auto src=magnetic_stress_rate(dB,metric,G.gdet(ctr,j,i),
                                           fv.ucon,fv.ucov,fv.bcon,fv.bcov);
        du(0,k,j,i)+=src.mixed[0];
        for (int d=0; d<3; ++d) ds(d,k,j,i)+=src.mixed[d+1];
      });
  }
  return TaskStatus::complete;
}

} // namespace agn_pilot
