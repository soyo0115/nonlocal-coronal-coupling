#pragma once

#include "ideal_ohmic_point.hpp"

#ifdef KOKKOS_INLINE_FUNCTION
#define AGN_PILOT_INLINE KOKKOS_INLINE_FUNCTION
#else
#define AGN_PILOT_INLINE inline
#endif

namespace agn_pilot {

struct GeometryDrive {
  double r_lo, r_hi, th_lo, th_hi, phi_center, phi_half_width;
  double t_on, duration, amplitude;

  AGN_PILOT_INLINE static double bump(double x, double lo, double hi) {
    if (!(lo<x && x<hi)) return 0.;
    const double p=(x-lo)*(hi-x)/((hi-lo)*(hi-lo));
    return 16.*p*p;
  }

  // Covariant potential A_theta in the embedded spherical chart. The
  // radial variation twists B_phi, and a finite azimuth window also changes
  // the poloidal field. A periodic phi wedge uses its actual period here.
  AGN_PILOT_INLINE double potential_theta(double r, double th, double phi,
                                           double phi_period) const {
    if (phi_half_width<=0.) return bump(r,r_lo,r_hi)*bump(th,th_lo,th_hi);
    const double dphi=::remainder(phi-phi_center,phi_period);
    return bump(r,r_lo,r_hi)*bump(th,th_lo,th_hi)
        *bump(dphi,-phi_half_width,phi_half_width);
  }

  // Since this is a one-form integral, no sqrt(gamma) or arc-length factor
  // is added. The caller supplies the embedded endpoints of a native edge.
  AGN_PILOT_INLINE double unit_potential_edge(double r, double th0, double th1,
                                             double phi, double phi_period) const {
    const double mid=0.5*(th0+th1), half=0.5*(th1-th0);
    constexpr double node=0.7745966692414834;
    return half*((5./9.)*(potential_theta(r,mid-node*half,phi,phi_period)
                        +potential_theta(r,mid+node*half,phi,phi_period))
                 +(8./9.)*potential_theta(r,mid,phi,phi_period));
  }

  AGN_PILOT_INLINE double progress(double t) const {
    constexpr double pi=3.14159265358979323846;
    const double s=(t-t_on)/duration;
    if (s<=0.) return 0.;
    if (s>=1.) return 1.;
    return s-::sin(2.*pi*s)/(2.*pi);
  }

  AGN_PILOT_INLINE double emf_rate(double t) const {
    constexpr double pi=3.14159265358979323846;
    const double s=(t-t_on)/duration;
    if (!(0.<s && s<1.)) return 0.;
    const double v=::sin(pi*s);
    return -2.*amplitude*v*v/duration;
  }

  // Integrated EMF on the edge over a time interval. Its discrete curl
  // advances CT face fluxes. Amplitude is deliberately supplied by the
  // independent matched-state work/energy calibration, not by this shape.
  AGN_PILOT_INLINE double emf_integral(double t0, double t1,
                                      double unit_edge_potential) const {
    return -amplitude*(progress(t1)-progress(t0))*unit_edge_potential;
  }
};

} // namespace agn_pilot

#undef AGN_PILOT_INLINE
