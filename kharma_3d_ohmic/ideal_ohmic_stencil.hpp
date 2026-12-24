#pragma once

#include "ideal_ohmic_point.hpp"

#ifdef KOKKOS_INLINE_FUNCTION
#define AGN_PILOT_INLINE KOKKOS_INLINE_FUNCTION
#else
#define AGN_PILOT_INLINE inline
#endif

namespace agn_pilot {

struct CellState {
  SpatialMetric g;
  double lapse, sqrt_gamma;
  Vector wv, B;
};

AGN_PILOT_INLINE double component(Vector v, int dir) {
  return dir==0 ? v.x : dir==1 ? v.y : v.z;
}

AGN_PILOT_INLINE Vector raise(SpatialMetric g, double sqrt_gamma, Vector a) {
  const double d = sqrt_gamma*sqrt_gamma;
  return {((g.yy*g.zz-g.yz*g.yz)*a.x+(g.xz*g.yz-g.xy*g.zz)*a.y+(g.xy*g.yz-g.xz*g.yy)*a.z)/d,
          ((g.xz*g.yz-g.xy*g.zz)*a.x+(g.xx*g.zz-g.xz*g.xz)*a.y+(g.xy*g.xz-g.xx*g.yz)*a.z)/d,
          ((g.xy*g.yz-g.xz*g.yy)*a.x+(g.xy*g.xz-g.xx*g.yz)*a.y+(g.xx*g.yy-g.xy*g.xy)*a.z)/d};
}

// B is the native CT magnetic component in the same coordinate basis as
// gamma_ij. G0' takes curl(gamma_ij B^j), not curl(alpha gamma_ij B^j).
// The ideal electric component passed to Gauss is E_normal^i / lapse.
AGN_PILOT_INLINE Vector ideal_densitized_e(CellState s) {
  const double scale = s.sqrt_gamma/::sqrt(1.+::fmax(0.,dot(s.wv,s.g.lower(s.wv))));
  const Vector e = raise(s.g,s.sqrt_gamma,{scale*(s.B.y*s.wv.z-s.B.z*s.wv.y),
      scale*(s.B.z*s.wv.x-s.B.x*s.wv.z),scale*(s.B.x*s.wv.y-s.B.y*s.wv.x)});
  const double volume = s.lapse*s.sqrt_gamma;
  return {volume*e.x,volume*e.y,volume*e.z};
}

struct AxisStencil {
  CellState minus, plus, second_interior;
  double xm, x0, xp, lower_face, upper_face, second_interior_x;
  // 0: centered; +1: inner physical face, -1: outer physical face.
  int into_domain;
};

AGN_PILOT_INLINE double quadratic_edge(double x0, double x1, double x2,
                                       double f0, double f1, double f2) {
  return f0*(2.*x0-x1-x2)/((x0-x1)*(x0-x2))
       + f1*(x0-x2)/((x1-x0)*(x1-x2)) + f2*(x0-x1)/((x2-x0)*(x2-x1));
}

AGN_PILOT_INLINE double field_derivative(const AxisStencil& s, double center, int dir) {
  const double fm = component(s.minus.g.lower(s.minus.B),dir);
  const double fp = component(s.plus.g.lower(s.plus.B),dir);
  if (s.into_domain==0) return (fp-fm)/(s.xp-s.xm);
  const bool forward = s.into_domain>0;
  return quadratic_edge(s.x0,forward ? s.xp : s.xm,s.second_interior_x,
      center,forward ? fp : fm,component(s.second_interior.g.lower(s.second_interior.B),dir));
}

AGN_PILOT_INLINE double lerp_face(double x1, double x2, double xf, double f1, double f2) {
  const double w = (xf-x1)/(x2-x1);
  return (1.-w)*f1+w*f2;
}

struct EulerianSources {
  Vector current;
  double charge;
};

// The caller supplies native synchronized ghosts for Gauss. At a physical
// boundary use a one-sided quadratic derivative for the tangential curl.
// Axes omitted in 2D carry no spatial derivative, not a zero field component.
AGN_PILOT_INLINE EulerianSources spatial_sources(CellState center, const AxisStencil* lines,
                                                 int ndim) {
  const Vector bc = center.g.lower(center.B), d0 = ideal_densitized_e(center);
  double dB[3][3]{}, div=0.;
  for (int i=0; i<ndim; ++i) {
    const AxisStencil& s=lines[i];
    for (int j=0; j<3; ++j) if (i!=j) dB[i][j]=field_derivative(s,component(bc,j),j);
    const double fm=component(ideal_densitized_e(s.minus),i);
    const double f0=component(d0,i), fp=component(ideal_densitized_e(s.plus),i);
    div+=(lerp_face(s.x0,s.xp,s.upper_face,f0,fp)-lerp_face(s.xm,s.x0,s.lower_face,fm,f0))
         /(s.upper_face-s.lower_face);
  }
  const double inv=1./center.sqrt_gamma;
  return {{inv*(dB[1][2]-dB[2][1]),inv*(dB[2][0]-dB[0][2]),inv*(dB[0][1]-dB[1][0])},inv*div};
}

} // namespace agn_pilot

#undef AGN_PILOT_INLINE
