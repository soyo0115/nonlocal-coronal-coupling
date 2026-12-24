//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file electric_geometry.hpp
//! \brief 3+1 conversions shared by the full resistive electric-field paths

#ifndef FIELD_FIELD_DIFFUSION_ELECTRIC_GEOMETRY_HPP_
#define FIELD_FIELD_DIFFUSION_ELECTRIC_GEOMETRY_HPP_

#include <algorithm>
#include <cmath>

#include "../../athena.hpp"

namespace electric_geometry {

// Shift contribution to the conservative Ampere flux for E^i through an
// x^k face. Athena++ uses g^{0i}=beta^i/alpha^2, so the 3+1 Maxwell flux is
// -beta^k E^i + beta^i E^k.
inline Real AmpereShiftFlux(const Real beta_k, const Real beta_i,
                            const Real electric_k, const Real electric_i) {
  return -beta_k * electric_i + beta_i * electric_k;
}

// Recover the spatial projection of the fluid-orthogonal conduction
// four-current from the Eulerian Ohm residual C^i=J^i-q v^i. Orthogonality
// gives q_j=W^2 C.v and j_perp^i=C^i+q_j v^i. The second expression for the
// invariant avoids subtracting nearly equal timelike and spacelike terms.
inline Real RecoverOrthogonalConductionCurrent(
    const Real g11, const Real g12, const Real g13, const Real g22,
    const Real g23, const Real g33, const Real gamma, const Real v1,
    const Real v2, const Real v3, const Real c1, const Real c2,
    const Real c3, Real out[3]) {
  const Real v1_cov = g11 * v1 + g12 * v2 + g13 * v3;
  const Real v2_cov = g12 * v1 + g22 * v2 + g23 * v3;
  const Real v3_cov = g13 * v1 + g23 * v2 + g33 * v3;
  const Real c1_cov = g11 * c1 + g12 * c2 + g13 * c3;
  const Real c2_cov = g12 * c1 + g22 * c2 + g23 * c3;
  const Real c3_cov = g13 * c1 + g23 * c2 + g33 * c3;
  const Real c_dot_v = c1 * v1_cov + c2 * v2_cov + c3 * v3_cov;
  const Real conduction_charge = SQR(gamma) * c_dot_v;
  out[0] = c1 + conduction_charge * v1;
  out[1] = c2 + conduction_charge * v2;
  out[2] = c3 + conduction_charge * v3;
  const Real c_sq = c1 * c1_cov + c2 * c2_cov + c3 * c3_cov;
  return std::max(c_sq + SQR(gamma) * SQR(c_dot_v),
                  static_cast<Real>(0.0));
}

// Numerically stable form of 0.5 * (1 + tanh(x)).  The direct expression
// loses the small positive branch through cancellation for moderately
// negative x, which can spuriously turn a finite anomalous resistivity into
// the exact eta=0 DAE branch.
inline Real SmoothUnitTanh(const Real x) {
  if (x >= static_cast<Real>(0.0)) {
    const Real z = std::exp(static_cast<Real>(-2.0) * x);
    return static_cast<Real>(1.0) / (static_cast<Real>(1.0) + z);
  }
  const Real z = std::exp(static_cast<Real>(2.0) * x);
  return z / (static_cast<Real>(1.0) + z);
}

// Compact C2 threshold transition. It is exactly zero for x <= 0 and exactly
// one for x >= 1, with continuous first and second derivatives at both ends.
inline Real CompactC2UnitStep(const Real x) {
  if (x <= static_cast<Real>(0.0)) return static_cast<Real>(0.0);
  if (x >= static_cast<Real>(1.0)) return static_cast<Real>(1.0);
  return x * x * x
      * (static_cast<Real>(10.0)
         + x * (static_cast<Real>(-15.0) + static_cast<Real>(6.0) * x));
}

inline Real CovariantAnomalousScalarGate(const Real scalar,
                                         const Real scalar_crit,
                                         const Real scalar_width,
                                         const bool compact_support) {
  if (!(scalar_crit > static_cast<Real>(0.0))) {
    return static_cast<Real>(1.0);
  }
  const Real x = (scalar - scalar_crit) / scalar_width;
  return compact_support ? CompactC2UnitStep(x) : SmoothUnitTanh(x);
}

// Optional scalar constitutive window for anomalous resistivity. Gas pressure
// is a fluid-frame scalar, so this changes eta(alpha,p) without introducing a
// coordinate mask or modifying the Maxwell/Ohm evolution outside the model.
inline Real CovariantAnomalousPressureGate(const Real gas_pressure,
                                           const Real pressure_crit,
                                           const Real pressure_width,
                                           const bool compact_support = false) {
  return CovariantAnomalousScalarGate(
      gas_pressure, pressure_crit, pressure_width, compact_support);
}

// Optional rest-mass-density window for the same scalar constitutive law.
// rho is the comoving baryon density, so this excludes unresolved atmosphere
// without introducing a coordinate- or foliation-dependent support mask.
inline Real CovariantAnomalousDensityGate(const Real rest_mass_density,
                                          const Real density_crit,
                                          const Real density_width,
                                          const bool compact_support = false) {
  return CovariantAnomalousScalarGate(
      rest_mass_density, density_crit, density_width, compact_support);
}

// Covariant inverse-length trigger used by the anomalous scalar Ohmic law.
// total_inertia=false is the historical magnetic normalization. With
// total_inertia=true the denominator is the relativistic MHD inertia density,
// rho*h+b^mu*b_mu, which removes the magnetic-null singular selection without
// introducing a floor, cap, or coordinate-frame quantity.
inline Real CovariantAnomalousTriggerAlpha(
    const Real conduction_current_sq, const Real comoving_magnetic_sq,
    const Real fluid_enthalpy_density, const bool use_total_inertia) {
  const Real normalization_sq = comoving_magnetic_sq
      + (use_total_inertia ? fluid_enthalpy_density : static_cast<Real>(0.0));
  return std::sqrt(std::max(conduction_current_sq, static_cast<Real>(0.0)))
      / std::max(std::sqrt(std::max(normalization_sq, static_cast<Real>(0.0))),
                 static_cast<Real>(TINY_NUMBER));
}

inline Real SpatialMetricDeterminant(const Real g11, const Real g12, const Real g13,
                                     const Real g22, const Real g23, const Real g33) {
  return g11 * (g22 * g33 - g23 * g23)
       - g12 * (g12 * g33 - g13 * g23)
       + g13 * (g12 * g23 - g13 * g22);
}

// Ideal target in the evolved representation ecc=E_normal^i/alpha. Athena++
// GR primitives store the Eulerian spatial four-velocity W v^i, while b1..b3
// are *F^{i0}=B_normal^i/alpha.
inline void ComputeIdealEvolvedElectric(
    const Real g11, const Real g12, const Real g13, const Real g22,
    const Real g23, const Real g33, const Real u1, const Real u2,
    const Real u3, const Real b1, const Real b2, const Real b3,
    Real out[3]) {
  const Real det = SpatialMetricDeterminant(g11, g12, g13, g22, g23, g33);
  const Real inv_det = 1.0 / std::max(std::abs(det),
                                      static_cast<Real>(TINY_NUMBER));
  const Real gi11 = (g22 * g33 - g23 * g23) * inv_det;
  const Real gi12 = (g13 * g23 - g12 * g33) * inv_det;
  const Real gi13 = (g12 * g23 - g13 * g22) * inv_det;
  const Real gi22 = (g11 * g33 - g13 * g13) * inv_det;
  const Real gi23 = (g12 * g13 - g11 * g23) * inv_det;
  const Real gi33 = (g11 * g22 - g12 * g12) * inv_det;
  const Real two = static_cast<Real>(2.0);
  const Real usq = g11 * u1 * u1 + two * g12 * u1 * u2
      + two * g13 * u1 * u3 + g22 * u2 * u2
      + two * g23 * u2 * u3 + g33 * u3 * u3;
  const Real gamma = std::sqrt(
      static_cast<Real>(1.0) + std::max(usq, static_cast<Real>(0.0)));
  const Real v1 = u1 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real v2 = u2 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real v3 = u3 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real sqrtg = std::sqrt(std::max(det, static_cast<Real>(TINY_NUMBER)));
  const Real ecov1 = sqrtg * (b2 * v3 - b3 * v2);
  const Real ecov2 = sqrtg * (b3 * v1 - b1 * v3);
  const Real ecov3 = sqrtg * (b1 * v2 - b2 * v1);
  out[0] = gi11 * ecov1 + gi12 * ecov2 + gi13 * ecov3;
  out[1] = gi12 * ecov1 + gi22 * ecov2 + gi23 * ecov3;
  out[2] = gi13 * ecov1 + gi23 * ecov2 + gi33 * ecov3;
}

// Fluid-frame magnetic invariant b^mu b_mu for an arbitrary electromagnetic
// state. The stored fields are E_normal^i/alpha and B_normal^i/alpha, and v^i
// is the Eulerian three-velocity. In the normal frame,
// b^0=W B.v and b^i=W(B-v x E)^i.
inline Real ComputeComovingMagneticInvariant(
    const Real g11, const Real g12, const Real g13, const Real g22,
    const Real g23, const Real g33, const Real alpha, const Real gamma,
    const Real v1, const Real v2, const Real v3, const Real e1,
    const Real e2, const Real e3, const Real b1, const Real b2,
    const Real b3) {
  const Real v1_cov = g11 * v1 + g12 * v2 + g13 * v3;
  const Real v2_cov = g12 * v1 + g22 * v2 + g23 * v3;
  const Real v3_cov = g13 * v1 + g23 * v2 + g33 * v3;
  const Real e1_cov = g11 * e1 + g12 * e2 + g13 * e3;
  const Real e2_cov = g12 * e1 + g22 * e2 + g23 * e3;
  const Real e3_cov = g13 * e1 + g23 * e2 + g33 * e3;
  const Real sqrtg = std::sqrt(std::max(
      SpatialMetricDeterminant(g11, g12, g13, g22, g23, g33),
      static_cast<Real>(TINY_NUMBER)));
  const Real vx_e1 = (v2_cov * e3_cov - v3_cov * e2_cov) / sqrtg;
  const Real vx_e2 = (v3_cov * e1_cov - v1_cov * e3_cov) / sqrtg;
  const Real vx_e3 = (v1_cov * e2_cov - v2_cov * e1_cov) / sqrtg;
  const Real m1 = b1 - vx_e1;
  const Real m2 = b2 - vx_e2;
  const Real m3 = b3 - vx_e3;
  const Real m1_cov = g11 * m1 + g12 * m2 + g13 * m3;
  const Real m2_cov = g12 * m1 + g22 * m2 + g23 * m3;
  const Real m3_cov = g13 * m1 + g23 * m2 + g33 * m3;
  const Real b1_cov = g11 * b1 + g12 * b2 + g13 * b3;
  const Real b2_cov = g12 * b1 + g22 * b2 + g23 * b3;
  const Real b3_cov = g13 * b1 + g23 * b2 + g33 * b3;
  const Real m_sq = m1 * m1_cov + m2 * m2_cov + m3 * m3_cov;
  const Real b_dot_v = b1_cov * v1 + b2_cov * v2 + b3_cov * v3;
  return std::max(SQR(alpha * gamma) * (m_sq - SQR(b_dot_v)),
                  static_cast<Real>(0.0));
}

// ecc stores F^{i0}=E_normal^i/alpha, while Athena++ CT consumes the cyclic
// coordinate EMFs *F^{jk}. This conversion includes both lapse and shift.
inline void EvolvedElectricToCoordinateEmf(
    const Real g11, const Real g12, const Real g13, const Real g22,
    const Real g23, const Real g33, const Real gi00, const Real gi01,
    const Real gi02, const Real gi03, const Real e1, const Real e2,
    const Real e3, const Real b1, const Real b2, const Real b3,
    Real out[3]) {
  const Real alpha = std::sqrt(-1.0 / gi00);
  const Real beta1 = alpha * alpha * gi01;
  const Real beta2 = alpha * alpha * gi02;
  const Real beta3 = alpha * alpha * gi03;
  const Real sqrtg = std::sqrt(std::max(
      SpatialMetricDeterminant(g11, g12, g13, g22, g23, g33),
      static_cast<Real>(TINY_NUMBER)));
  const Real ecov1 = g11 * e1 + g12 * e2 + g13 * e3;
  const Real ecov2 = g12 * e1 + g22 * e2 + g23 * e3;
  const Real ecov3 = g13 * e1 + g23 * e2 + g33 * e3;
  out[0] = alpha * ecov1 / sqrtg + beta2 * b3 - beta3 * b2;
  out[1] = alpha * ecov2 / sqrtg + beta3 * b1 - beta1 * b3;
  out[2] = alpha * ecov3 / sqrtg + beta1 * b2 - beta2 * b1;
}

// Contravariant Maxwell stress-energy from Athena++ electric and magnetic
// variables F^{i0} and *F^{i0}. The corresponding normal-frame fields are
// alpha times these variables.
inline void ComputeEMStressEnergyContravariant(
    const Real gc11, const Real gc12, const Real gc13, const Real gc22,
    const Real gc23, const Real gc33, const Real gi00, const Real gi01,
    const Real gi02, const Real gi03, const Real gi11, const Real gi12,
    const Real gi13, const Real gi22, const Real gi23, const Real gi33,
    const Real ex, const Real ey, const Real ez, const Real bx,
    const Real by, const Real bz, Real tuu[4][4]) {
  const Real alpha = std::sqrt(-1.0 / gi00);
  const Real beta1 = alpha * alpha * gi01;
  const Real beta2 = alpha * alpha * gi02;
  const Real beta3 = alpha * alpha * gi03;
  const Real gam11 = gi11 + SQR(beta1) / SQR(alpha);
  const Real gam12 = gi12 + beta1 * beta2 / SQR(alpha);
  const Real gam13 = gi13 + beta1 * beta3 / SQR(alpha);
  const Real gam22 = gi22 + SQR(beta2) / SQR(alpha);
  const Real gam23 = gi23 + beta2 * beta3 / SQR(alpha);
  const Real gam33 = gi33 + SQR(beta3) / SQR(alpha);

  const Real en1 = alpha * ex;
  const Real en2 = alpha * ey;
  const Real en3 = alpha * ez;
  const Real bn1 = alpha * bx;
  const Real bn2 = alpha * by;
  const Real bn3 = alpha * bz;
  const Real e1 = gc11 * en1 + gc12 * en2 + gc13 * en3;
  const Real e2 = gc12 * en1 + gc22 * en2 + gc23 * en3;
  const Real e3 = gc13 * en1 + gc23 * en2 + gc33 * en3;
  const Real b1 = gc11 * bn1 + gc12 * bn2 + gc13 * bn3;
  const Real b2 = gc12 * bn1 + gc22 * bn2 + gc23 * bn3;
  const Real b3 = gc13 * bn1 + gc23 * bn2 + gc33 * bn3;
  const Real uu = 0.5 * (en1 * e1 + en2 * e2 + en3 * e3
                       + bn1 * b1 + bn2 * b2 + bn3 * b3);
  const Real sqrtg = std::sqrt(std::max(
      SpatialMetricDeterminant(gc11, gc12, gc13, gc22, gc23, gc33),
      static_cast<Real>(TINY_NUMBER)));
  const Real s1 = (e2 * b3 - e3 * b2) / sqrtg;
  const Real s2 = (e3 * b1 - e1 * b3) / sqrtg;
  const Real s3 = (e1 * b2 - e2 * b1) / sqrtg;
  const Real w11 = uu * gam11 - en1 * en1 - bn1 * bn1;
  const Real w12 = uu * gam12 - en1 * en2 - bn1 * bn2;
  const Real w13 = uu * gam13 - en1 * en3 - bn1 * bn3;
  const Real w22 = uu * gam22 - en2 * en2 - bn2 * bn2;
  const Real w23 = uu * gam23 - en2 * en3 - bn2 * bn3;
  const Real w33 = uu * gam33 - en3 * en3 - bn3 * bn3;

  tuu[0][0] = uu / SQR(alpha);
  tuu[0][1] = -uu * beta1 / SQR(alpha) + s1 / alpha;
  tuu[0][2] = -uu * beta2 / SQR(alpha) + s2 / alpha;
  tuu[0][3] = -uu * beta3 / SQR(alpha) + s3 / alpha;
  tuu[1][0] = tuu[0][1];
  tuu[2][0] = tuu[0][2];
  tuu[3][0] = tuu[0][3];
  tuu[1][1] = uu * SQR(beta1) / SQR(alpha) - 2.0 * beta1 * s1 / alpha + w11;
  tuu[1][2] = uu * beta1 * beta2 / SQR(alpha)
            - (beta1 * s2 + s1 * beta2) / alpha + w12;
  tuu[1][3] = uu * beta1 * beta3 / SQR(alpha)
            - (beta1 * s3 + s1 * beta3) / alpha + w13;
  tuu[2][1] = tuu[1][2];
  tuu[2][2] = uu * SQR(beta2) / SQR(alpha) - 2.0 * beta2 * s2 / alpha + w22;
  tuu[2][3] = uu * beta2 * beta3 / SQR(alpha)
            - (beta2 * s3 + s2 * beta3) / alpha + w23;
  tuu[3][1] = tuu[1][3];
  tuu[3][2] = tuu[2][3];
  tuu[3][3] = uu * SQR(beta3) / SQR(alpha) - 2.0 * beta3 * s3 / alpha + w33;
}

}  // namespace electric_geometry

#endif  // FIELD_FIELD_DIFFUSION_ELECTRIC_GEOMETRY_HPP_
