#ifndef HYDRO_EM_EXCHANGE_GEOMETRY_HPP_
#define HYDRO_EM_EXCHANGE_GEOMETRY_HPP_

#include <array>
#include <cmath>
#include "../athena.hpp"

namespace em_exchange_geometry {

// -T^0_t and its exact quadratic polarization at fixed metric. All vectors
// are normal-observer fields in the coordinate spatial basis.
inline Real KillingIncrement(
    const Real g[3][3], Real alpha, const Real beta[3], const Real e[3],
    const Real b[3], const Real de[3], const Real db[3]) {
  const Real det = g[0][0]*(g[1][1]*g[2][2]-g[1][2]*g[2][1])
      - g[0][1]*(g[1][0]*g[2][2]-g[1][2]*g[2][0])
      + g[0][2]*(g[1][0]*g[2][1]-g[1][1]*g[2][0]);
  Real value = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) value += g[i][j]*(e[i]*de[j]+b[i]*db[j]);
    const int j = (i+1)%3, k = (i+2)%3;
    value -= std::sqrt(det)/alpha*beta[i]
        *(de[j]*b[k]-de[k]*b[j]+e[j]*db[k]-e[k]*db[j]);
  }
  return value;
}

inline Real KillingEnergy(
    const Real g[3][3], Real alpha, const Real beta[3], const Real e[3],
    const Real b[3]) {
  return 0.5*KillingIncrement(g, alpha, beta, e, b, e, b);
}

// Normal-observer spatial vectors in a coordinate basis. Return -G_t split
// between C=J-qv and charge advection, for integration with sqrt(-g) d^3x dt.
inline std::array<Real, 2> KillingWork(
    const Real g[3][3], Real alpha, const Real beta[3], const Real e[3],
    const Real b[3], const Real v[3], const Real c[3], Real charge) {
  const Real det = g[0][0]*(g[1][1]*g[2][2]-g[1][2]*g[2][1])
      - g[0][1]*(g[1][0]*g[2][2]-g[1][2]*g[2][0])
      + g[0][2]*(g[1][0]*g[2][1]-g[1][1]*g[2][0]);
  Real ecov[3] = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) ecov[i] += g[i][j]*e[j];
  }
  std::array<Real, 2> result{};
  for (int part = 0; part < 2; ++part) {
    Real current[3];
    for (int i = 0; i < 3; ++i) current[i] = part == 0 ? c[i] : charge*v[i];
    for (int i = 0; i < 3; ++i) {
      const int j = (i+1)%3, k = (i+2)%3;
      const Real force_cov = std::sqrt(det)*(current[j]*b[k]-current[k]*b[j])
          + (part == 1 ? charge*ecov[i] : 0.0);
      result[part] += alpha*ecov[i]*current[i]-beta[i]*force_cov;
    }
  }
  return result;
}
}  // namespace em_exchange_geometry
#endif  // HYDRO_EM_EXCHANGE_GEOMETRY_HPP_
