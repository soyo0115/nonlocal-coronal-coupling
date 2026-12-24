#pragma once

#include "ideal_ohmic_point.hpp"

#ifdef KOKKOS_INLINE_FUNCTION
#define AGN_PILOT_INLINE KOKKOS_INLINE_FUNCTION
#else
#define AGN_PILOT_INLINE inline
#endif

namespace agn_pilot {

struct StressTimeRow {
  double mixed[4];
};

// Change of sqrt(-g) T^t_mu for a prescribed field twist, holding the gas
// primitives fixed at the forcing stage. B_rate uses the native KHARMA
// field ^*F^{it}, not the lapse-rescaled normal-frame field.
AGN_PILOT_INLINE StressTimeRow magnetic_stress_rate(Vector B_rate,
    const double gcov[4][4], double gdet, const double ucon[4], const double ucov[4],
    const double bcon[4], const double bcov[4]) {
  const double db0=B_rate.x*ucov[1]+B_rate.y*ucov[2]+B_rate.z*ucov[3];
  const double db[4]{db0,(B_rate.x+db0*ucon[1])/ucon[0],
    (B_rate.y+db0*ucon[2])/ucon[0],(B_rate.z+db0*ucon[3])/ucon[0]};
  double bdot_db=0.;
  for (int mu=0; mu<4; ++mu) bdot_db+=bcov[mu]*db[mu];
  StressTimeRow out{};
  for (int mu=0; mu<4; ++mu) {
    double db_cov=0.;
    for (int nu=0; nu<4; ++nu) db_cov+=gcov[mu][nu]*db[nu];
    out.mixed[mu]=gdet*(2.*bdot_db*ucon[0]*ucov[mu]+(mu==0 ? bdot_db : 0.)
                         -db0*bcov[mu]-bcon[0]*db_cov);
  }
  return out;
}

} // namespace agn_pilot

#undef AGN_PILOT_INLINE
