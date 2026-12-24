#pragma once

#include <cmath>

// Pointwise Athena++ G0' closure algebra for the isolated KHARMA pilot.
// This does not discretize the Eulerian current or couple to the CT update.
#ifdef KOKKOS_INLINE_FUNCTION
#define AGN_PILOT_INLINE KOKKOS_INLINE_FUNCTION
#else
#define AGN_PILOT_INLINE inline
#endif

namespace agn_pilot {

struct Vector {
  double x, y, z;
};

struct SpatialMetric {
  double xx, xy, xz, yy, yz, zz;

  AGN_PILOT_INLINE Vector lower(Vector a) const {
    return {xx*a.x + xy*a.y + xz*a.z, xy*a.x + yy*a.y + yz*a.z,
            xz*a.x + yz*a.y + zz*a.z};
  }
};

AGN_PILOT_INLINE double dot(Vector a, Vector b) {
  return a.x*b.x+a.y*b.y+a.z*b.z;
}

AGN_PILOT_INLINE double gate(double x) {
  const double z = ::exp(-2.*::fabs(x));
  return x >= 0. ? 1./(1.+z) : z/(1.+z);
}

struct OhmicPoint {
  double lorentz, conduction_sq;
  Vector conduction_cov;
};

// wv=Gamma*v^i; j and charge are the Eulerian current and Gauss charge,
// not spatial components of coordinate j^mu and not a comoving charge.
AGN_PILOT_INLINE OhmicPoint project(SpatialMetric g, Vector wv, Vector j, double charge) {
  const double w = ::sqrt(1. + ::fmax(0.,dot(wv,g.lower(wv))));
  const Vector v{wv.x/w,wv.y/w,wv.z/w};
  const Vector c{j.x-charge*v.x,j.y-charge*v.y,j.z-charge*v.z};
  const double cv = dot(c,g.lower(v));
  const double jq = w*w*cv;
  return {w, ::fmax(0.,dot(c,g.lower(c))+w*w*cv*cv),
          g.lower({c.x+jq*v.x,c.y+jq*v.y,c.z+jq*v.z})};
}

struct GatedOhm {
  double eta_bg, eta_anom, current_cut, current_width, density_cut, density_width;

  // The caller supplies the common persistent anomaly and any localized ON
  // increment. This is the uncapped, density-gated total-inertia law.
  AGN_PILOT_INLINE double coefficient(OhmicPoint p, double rho, double inertia) const {
    const double alpha = ::sqrt(p.conduction_sq)/::fmax(::sqrt(inertia),1.e-20);
    const double density_gate = density_cut > 0. ? gate((rho-density_cut)/density_width) : 1.;
    return eta_bg + eta_anom*gate((alpha-current_cut)/current_width)*density_gate;
  }
};

AGN_PILOT_INLINE Vector covariant_emf(OhmicPoint p, double eta) {
  const double scale = eta/p.lorentz;
  return {scale*p.conduction_cov.x,scale*p.conduction_cov.y,scale*p.conduction_cov.z};
}

AGN_PILOT_INLINE double comoving_heat(OhmicPoint p, double eta) {
  return eta*p.conduction_sq;
}

} // namespace agn_pilot

#undef AGN_PILOT_INLINE
