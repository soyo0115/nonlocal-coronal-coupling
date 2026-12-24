// Experiment-only generator: copied to pgen in node scratch, never into production.
#include <cmath>
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

namespace {
Real normal_grid(Real z, RegionSize rs) {
  const Real stretch = -rs.x1rat;
  return rs.x1max*std::sinh(stretch*(2*z-1))/std::sinh(stretch);
}
Real log_cosh(Real x) {
  return std::abs(x)+std::log1p(std::exp(-2*std::abs(x)))-std::log(2.);
}
}

void Mesh::InitUserMeshData(ParameterInput *pin) {
  EnrollUserMeshGenerator(X1DIR,normal_grid);
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  const Real a = pin->GetReal("problem","half_width");
  const Real ref = pin->GetReal("problem","length_unit");
  const Real b0 = pin->GetReal("problem","b0");
  const Real rho = pin->GetReal("problem","rho0");
  const Real pg = pin->GetReal("problem","p_bg");
  const Real gm = pin->GetReal("hydro","gamma");
  const Real seed = pin->GetReal("problem","local_seed");
  const Real wave = pin->GetReal("problem","remote_packet");
  const Real x0 = pin->GetReal("problem","packet_center");
  const Real span = pin->GetReal("problem","packet_half_width");
  const Real h = rho+gm*pg/(gm-1);
  const Real fast = std::sqrt((b0*b0+gm*pg)/(h+b0*b0));
  const auto &rs = pmy_mesh->mesh_size;
  const Real ky = 2.*PI/(rs.x2max-rs.x2min);
  auto mode = [=](Real x, Real y) {
    const Real l = std::exp(-x*x/(a*a))*seed;
    const Real z = (x-x0)/span;
    const Real f = std::abs(z)<1 ? std::pow(std::cos(.5*PI*z),4) : 0.;
    return ref*b0*(l+wave*f)*std::cos(ky*y);
  };
  auto &b = pfield->b;
  auto *co = pcoord;
  for (int k=ks;k<=ke;++k) {
    for (int j=js;j<=je;++j) {
      for (int i=is;i<=ie+1;++i) {
        const Real x = co->x1f(i);
        b.x1f(k,j,i) = (mode(x,co->x2f(j+1))-mode(x,co->x2f(j)))/co->dx2f(j);
      }
    }
    for (int i=is;i<=ie;++i) {
      const Real xl = co->x1f(i), xr = co->x1f(i+1);
      const Real by = b0*a*(log_cosh(xr/a)-log_cosh(xl/a))/co->dx1f(i);
      for (int j=js;j<=je+1;++j) {
        const Real y = co->x2f(j);
        b.x2f(k,j,i) = by-(mode(xr,y)-mode(xl,y))/co->dx1f(i);
      }
      for (int j=js;j<=je;++j) {
        b.x3f(k,j,i)=b.x3f(k+1,j,i)=0;
        // Linear right-going perpendicular fast-wave polarization on the -B side.
        // The y modulation makes this an oblique packet, not a pure eigenmode.
        const Real compression = wave==0 ? 0 :
            -(.5*(b.x2f(k,j,i)+b.x2f(k,j+1,i))-by)/b0;
        const Real vx = fast*compression;
        auto &w=phydro->w;
        w(IDN,k,j,i)=rho*(1+compression);
        w(IVX,k,j,i)=vx/std::sqrt(1-vx*vx);
        w(IVY,k,j,i)=w(IVZ,k,j,i)=0;
        w(IPR,k,j,i)=pg+.5*(b0*b0-by*by)+gm*pg*compression;
        for (int n=0;n<NHYDRO;++n) phydro->w1(n,k,j,i)=w(n,k,j,i);
      }
    }
  }
  pfield->CalculateCellCenteredField(b,pfield->bcc,co,is,ie,js,je,ks,ke);
  peos->PrimitiveToConserved(phydro->w,pfield->bcc,phydro->u,co,is,ie,js,je,ks,ke);
}
