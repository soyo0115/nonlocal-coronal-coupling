#pragma once

#include "gr_coordinates.hpp"
#include "geometry_edge_drive.hpp"
#include "geometry_work.hpp"

namespace agn_pilot {

// For spherical KHARMA transforms r and phi are fixed along a native x2
// edge. Integrating A_theta dtheta uses the actual embedded endpoints,
// including the radial dependence of FMKS polar stretching.
KOKKOS_INLINE_FUNCTION double native_unit_edge_potential(const GRCoordinates& G,
    const GeometryDrive& drive, int k, int j, int i, bool axisymmetric,
    double phi_period) {
  if (axisymmetric && drive.phi_half_width>0.) return 0.;
  GReal x0[GR_DIM], x1[GR_DIM];
  G.coord_embed(k,j,i,Loci::corner,x0);
  G.coord_embed(k,j+1,i,Loci::corner,x1);
  return drive.unit_potential_edge(x0[1],x0[2],x1[2],x0[3],phi_period);
}

KOKKOS_INLINE_FUNCTION double native_geometry_e2(const GRCoordinates& G,
    const GeometryDrive& drive, int k, int j, int i, bool axisymmetric,
    double phi_period, double t0, double t1) {
  // In 2D KHARMA uses a unit length in the suppressed periodic direction;
  // the x2 edge itself has its actual native x2 length in either case.
  const auto a=native_unit_edge_potential(G,drive,k,j,i,axisymmetric,phi_period);
  return drive.emf_integral(t0,t1,a)/G.Volume<parthenon::TopologicalElement::E2>(k,j,i);
}

// Compute the cell primitive-B rate due to the E2-only external drive. Use
// the same face circulation and face-to-center weights as KHARMA face CT.
// The edge callback returns the line integral, not a value per edge length.
template <class EdgeLine>
KOKKOS_INLINE_FUNCTION Vector geometry_B_rate(const GRCoordinates& G, const EdgeLine& emf,
                                              int k,int j,int i,bool axisymmetric) {
  using TE=parthenon::TopologicalElement;
  const auto radial=[&](int ii) {
    return (emf(k+1,j,ii)-emf(k,j,ii))
      /(G.Volume<TE::F1>(k,j,ii)*G.gdet(Loci::face1,j,ii));
  };
  const auto azimuth=[&](int kk) {
    return (emf(kk,j,i)-emf(kk,j,i+1))
      /(G.Volume<TE::F3>(kk,j,i)*G.gdet(Loci::face3,j,i));
  };
  if (axisymmetric) return {0.,0.,azimuth(k)};
  return {.5*(radial(i)+radial(i+1)),0.,.5*(azimuth(k)+azimuth(k+1))};
}

} // namespace agn_pilot
