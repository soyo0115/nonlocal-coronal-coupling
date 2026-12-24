#pragma once

#include "grmhd_functions.hpp"
#include "ideal_ohmic_stencil.hpp"

namespace agn_pilot {

KOKKOS_INLINE_FUNCTION CellState read_cell(const GRCoordinates& G,
    const VariablePack<Real>& P, const VarMap& m, int k, int j, int i) {
  constexpr auto c = Loci::center;
  const SpatialMetric g{G.gcov(c,j,i,1,1),G.gcov(c,j,i,1,2),G.gcov(c,j,i,1,3),
                        G.gcov(c,j,i,2,2),G.gcov(c,j,i,2,3),G.gcov(c,j,i,3,3)};
  const double lapse=1./::sqrt(-G.gcon(c,j,i,0,0));
  return {g,lapse,G.gdet(c,j,i)/lapse,
          {P(m.U1,k,j,i),P(m.U1+1,k,j,i),P(m.U1+2,k,j,i)},
          {P(m.B1,k,j,i),P(m.B1+1,k,j,i),P(m.B1+2,k,j,i)}};
}

struct Readout {
  EulerianSources sources;
  OhmicPoint point;
  double eta, heat;
};

// Assumes already synchronized primitives and one ghost cell in every
// active direction around (k,j,i). The caller owns physical-face flags and
// must not use this readout on exterior physical ghosts.
KOKKOS_INLINE_FUNCTION Readout native_readout(const GRCoordinates& G,
    const VariablePack<Real>& P, const VarMap& m, int k, int j, int i,
    int ndim, const int into[3], GatedOhm closure, double adiabatic_index) {
  const CellState center=read_cell(G,P,m,k,j,i);
  AxisStencil lines[3]{};
  for (int d=0; d<ndim; ++d) {
    const int di=d==0, dj=d==1, dk=d==2;
    const int delta=2*into[d];
    auto& line=lines[d];
    line.minus=read_cell(G,P,m,k-dk,j-dj,i-di);
    line.plus=read_cell(G,P,m,k+dk,j+dj,i+di);
    line.into_domain=into[d];
    if (delta) line.second_interior=read_cell(G,P,m,k+delta*dk,j+delta*dj,i+delta*di);
    GReal x_minus[GR_DIM], x0[GR_DIM], x_plus[GR_DIM], x2[GR_DIM];
    G.coord(k-dk,j-dj,i-di,Loci::center,x_minus);
    G.coord(k,j,i,Loci::center,x0);
    G.coord(k+dk,j+dj,i+di,Loci::center,x_plus);
    G.coord(k+delta*dk,j+delta*dj,i+delta*di,Loci::center,x2);
    Loci face=d==0 ? Loci::face1 : d==1 ? Loci::face2 : Loci::face3;
    GReal xf_lo[GR_DIM], xf_hi[GR_DIM];
    G.coord(k,j,i,face,xf_lo);
    G.coord(k+dk,j+dj,i+di,face,xf_hi);
    line.xm=x_minus[d+1]; line.x0=x0[d+1]; line.xp=x_plus[d+1];
    line.lower_face=xf_lo[d+1]; line.upper_face=xf_hi[d+1]; line.second_interior_x=x2[d+1];
  }
  const auto sources=spatial_sources(center,lines,ndim);
  const auto point=project(center.g,center.wv,sources.current,sources.charge);
  FourVectors f;
  GRMHD::calc_4vecs(G,P,m,k,j,i,Loci::center,f);
  double b_sq=0.;
  for (int mu=0; mu<GR_DIM; ++mu) b_sq+=f.bcon[mu]*f.bcov[mu];
  const double rho=P(m.RHO,k,j,i);
  const double inertia=rho+adiabatic_index*P(m.UU,k,j,i)+b_sq;
  const double eta=closure.coefficient(point,rho,inertia);
  return {sources,point,eta,comoving_heat(point,eta)};
}

} // namespace agn_pilot
