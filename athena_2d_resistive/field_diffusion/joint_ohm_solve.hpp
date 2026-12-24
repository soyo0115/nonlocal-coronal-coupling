//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file joint_ohm_solve.hpp
//! \brief Local fluid/electric candidates for coupled DIRK stages

#ifndef FIELD_FIELD_DIFFUSION_JOINT_OHM_SOLVE_HPP_
#define FIELD_FIELD_DIFFUSION_JOINT_OHM_SOLVE_HPP_

#include <algorithm>
#include <cmath>
#include <limits>

#include "../../athena.hpp"
#include "electric_geometry.hpp"

namespace joint_ohm {

// All vectors and conserved quantities are in the normal orthonormal frame.
struct Problem {
  Real density, energy, momentum[3], magnetic[3], base[3];
  Real lapse, implicit_dt, gamma_ad;
  Real eta_base, eta_anom, alpha_crit, alpha_width;
  Real rho_crit, rho_width, pressure_crit, pressure_width;
  bool total_inertia, compact_gate;
};

struct State {
  Real u[3], pressure, electric[3];
};

struct PressureFloor {
  Real absolute, beta_min;
};

inline Real Dot(const Real a[3], const Real b[3]) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

inline void Cross(const Real a[3], const Real b[3], Real out[3]) {
  out[0] = a[1]*b[2] - a[2]*b[1];
  out[1] = a[2]*b[0] - a[0]*b[2];
  out[2] = a[0]*b[1] - a[1]*b[0];
}

inline bool Residual(const Problem &p, const Real x[7], Real field_scale,
                     Real energy_scale, Real f[7],
                     const PressureFloor *floor = nullptr) {
  const Real pressure = std::exp(x[3]);
  const Real lorentz = std::sqrt(1.0 + Dot(x, x));
  const Real rho = p.density / lorentz;
  const Real inertia = rho + p.gamma_ad * pressure / (p.gamma_ad - 1.0);
  Real v[3], e[3], current[3], poynting[3], vx_e[3], target[3], bfluid[3];
  for (int n = 0; n < 3; ++n) {
    v[n] = x[n] / lorentz;
    e[n] = field_scale * x[n + 4];
    current[n] = (p.base[n] - e[n]) / (p.lapse * p.implicit_dt);
  }
  Cross(e, p.magnetic, poynting);
  Cross(v, e, vx_e);
  Cross(p.magnetic, v, target);
  for (int n = 0; n < 3; ++n) {
    f[n] = (inertia * lorentz * lorentz * v[n] + poynting[n]
            - p.momentum[n]) / energy_scale;
    bfluid[n] = p.magnetic[n] - vx_e[n];
  }
  f[3] = (inertia * lorentz * lorentz - pressure
          + 0.5 * (Dot(e, e) + Dot(p.magnetic, p.magnetic))
          - p.energy) / energy_scale;
  const Real cv = Dot(current, v);
  const Real bv = Dot(p.magnetic, v);
  const Real jsq = Dot(current, current) + lorentz * lorentz * cv * cv;
  const Real bsq = std::max(lorentz * lorentz
                           * (Dot(bfluid, bfluid) - bv * bv), Real(0.0));
  if (floor != nullptr) {
    f[3] = std::log(pressure / std::max(floor->absolute, 0.5*floor->beta_min*bsq));
  }
  const Real trigger = electric_geometry::CovariantAnomalousTriggerAlpha(
      jsq, bsq, inertia, p.total_inertia);
  const Real gate = electric_geometry::SmoothUnitTanh(
      (trigger - p.alpha_crit) / p.alpha_width)
      * electric_geometry::CovariantAnomalousDensityGate(
          rho, p.rho_crit, p.rho_width, p.compact_gate)
      * electric_geometry::CovariantAnomalousPressureGate(
          pressure, p.pressure_crit, p.pressure_width, p.compact_gate);
  const Real eta = p.eta_base + p.eta_anom * gate;
  const Real inverse_lambda = eta / (p.implicit_dt * p.lapse * lorentz);
  const Real diagonal = 1.0 + inverse_lambda;
  Real rhs[3];
  for (int n = 0; n < 3; ++n) rhs[n] = inverse_lambda * p.base[n] + target[n];
  // 1/W^2 avoids cancellation in 1-v^2 near the relativistic limit.
  const Real parallel = Dot(v, rhs) / (inverse_lambda + 1.0/(lorentz*lorentz));
  for (int n = 0; n < 3; ++n) {
    f[n + 4] = ((rhs[n] + v[n] * parallel) / diagonal - e[n]) / field_scale;
  }
  for (int n = 0; n < 7; ++n) {
    if (!std::isfinite(f[n])) return false;
  }
  return true;
}

inline Real NormSquared(const Real f[7]) {
  Real result = 0.0;
  for (int n = 0; n < 7; ++n) result += f[n]*f[n];
  return result;
}

template<int N>
inline bool NewtonDirection(Real (&a)[N][N], Real (&rhs)[N], Real (&step)[N]) {
  Real scale = 0.0;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) scale = std::max(scale, std::abs(a[i][j]));
  }
  for (int k = 0; k < N; ++k) {
    int pivot = k;
    for (int i = k + 1; i < N; ++i) {
      if (std::abs(a[i][k]) > std::abs(a[pivot][k])) pivot = i;
    }
    if (std::abs(a[pivot][k]) <= std::numeric_limits<Real>::epsilon()*scale) {
      return false;
    }
    for (int j = k; j < N; ++j) std::swap(a[k][j], a[pivot][j]);
    std::swap(rhs[k], rhs[pivot]);
    for (int i = k + 1; i < N; ++i) {
      const Real multiplier = a[i][k] / a[k][k];
      for (int j = k + 1; j < N; ++j) a[i][j] -= multiplier * a[k][j];
      rhs[i] -= multiplier * rhs[k];
    }
  }
  for (int i = N - 1; i >= 0; --i) {
    Real value = rhs[i];
    for (int j = i + 1; j < N; ++j) value -= a[i][j] * step[j];
    step[i] = value / a[i][i];
  }
  return true;
}

// This is a candidate generator. The caller must re-run native recovery,
// floor checks, and the original DIRK acceptance test before accepting a step.
inline bool SolveFromGuess(const Problem &p, const State &initial, Real tolerance,
                          State *result, int *iterations = nullptr,
                          const PressureFloor *floor = nullptr) {
  if (!(p.density > 0.0 && p.lapse > 0.0 && p.implicit_dt > 0.0
        && p.gamma_ad > 1.0 && initial.pressure > 0.0)) return false;
  const Real field_scale = std::max(
      std::max(std::sqrt(Dot(p.magnetic, p.magnetic)), std::sqrt(Dot(p.base, p.base))),
      Real(TINY_NUMBER));
  const Real energy_scale = std::max(
      std::max(std::abs(p.energy), std::sqrt(Dot(p.momentum, p.momentum))), p.density);
  Real x[7], f[7];
  for (int n = 0; n < 3; ++n) {
    x[n] = initial.u[n];
    x[n + 4] = initial.electric[n] / field_scale;
  }
  x[3] = std::log(initial.pressure);
  const Real difference_scale = std::cbrt(std::numeric_limits<Real>::epsilon());
  for (int iteration = 0; iteration < 32; ++iteration) {
    if (iterations != nullptr) *iterations = iteration + 1;
    if (!Residual(p, x, field_scale, energy_scale, f, floor)) return false;
    Real maximum = 0.0;
    for (int n = 0; n < 7; ++n) maximum = std::max(maximum, std::abs(f[n]));
    if (maximum <= tolerance) {
      for (int n = 0; n < 3; ++n) {
        result->u[n] = x[n];
        result->electric[n] = x[n + 4] * field_scale;
      }
      result->pressure = std::exp(x[3]);
      return true;
    }
    Real jacobian[7][7], rhs[7], step[7] = {};
    for (int col = 0; col < 7; ++col) {
      const Real h = difference_scale * std::max(Real(1.0), std::abs(x[col]));
      Real plus[7], minus[7], trial[7];
      for (int n = 0; n < 7; ++n) trial[n] = x[n];
      trial[col] += h;
      if (!Residual(p, trial, field_scale, energy_scale, plus, floor)) return false;
      trial[col] = x[col] - h;
      if (!Residual(p, trial, field_scale, energy_scale, minus, floor)) return false;
      for (int row = 0; row < 7; ++row) {
        jacobian[row][col] = (plus[row] - minus[row]) / (2.0 * h);
      }
    }
    for (int n = 0; n < 7; ++n) rhs[n] = -f[n];
    if (!NewtonDirection(jacobian, rhs, step)) return false;
    const Real merit = NormSquared(f);
    bool accepted = false;
    for (Real scale = 1.0; scale >= 1.0/1024.0; scale *= 0.5) {
      Real trial[7], trial_f[7];
      for (int n = 0; n < 7; ++n) trial[n] = x[n] + scale * step[n];
      if (Residual(p, trial, field_scale, energy_scale, trial_f, floor)
          && NormSquared(trial_f) < (1.0 - 1.e-4 * scale) * merit) {
        for (int n = 0; n < 7; ++n) x[n] = trial[n];
        accepted = true;
        break;
      }
    }
    if (!accepted) return false;
  }
  return false;
}

inline bool Solve(const Problem &p, const State &initial, Real tolerance,
                  State *result, int *iterations = nullptr) {
  if (SolveFromGuess(p, initial, tolerance, result, iterations)) return true;
  // A floor-pressure seed can make the log-pressure Jacobian nearly singular.
  // Retry from the available nonmagnetic energy. This is a starting guess, not
  // an energy correction or a pressure floor; the same seven equations apply.
  const Real pressure_guess = (p.gamma_ad - 1.0)
      * (p.energy - p.density - 0.5 * Dot(p.magnetic, p.magnetic));
  if (!(pressure_guess > initial.pressure)) return false;
  State retry = initial;
  retry.pressure = pressure_guess;
  return SolveFromGuess(p, retry, tolerance, result, iterations);
}

inline Real ColdEnergy(const Problem &p, const Real electric[3], Real fluid[3]) {
  Real poynting[3];
  Cross(electric, p.magnetic, poynting);
  for (int n = 0; n < 3; ++n) fluid[n] = p.momentum[n] - poynting[n];
  return std::sqrt(p.density*p.density + Dot(fluid, fluid))
      + 0.5*(Dot(electric, electric) + Dot(p.magnetic, p.magnetic));
}

// Necessary energy bound at fixed D, S and B, for 1 < Gamma <= 2. The cold
// fluid minimizes its energy at fixed momentum. Minimizing over independent E
// gives a strictly convex three-variable problem, without assuming an Ohm law.
inline bool MinimumEnergy(const Problem &p, Real *minimum, State *cold) {
  if (!(p.density > 0.0 && p.gamma_ad > 1.0 && p.gamma_ad <= 2.0)) return false;
  Real electric[3] = {};
  const Real bsq = Dot(p.magnetic, p.magnetic);
  const Real tolerance = 128.0*std::numeric_limits<Real>::epsilon()
      * std::max(std::sqrt(bsq), Real(TINY_NUMBER));
  for (int iteration = 0; iteration < 32; ++iteration) {
    Real fluid[3], velocity[3], bxv[3], gradient[3];
    const Real energy = ColdEnergy(p, electric, fluid);
    const Real fluid_energy = std::sqrt(p.density*p.density + Dot(fluid, fluid));
    for (int n = 0; n < 3; ++n) velocity[n] = fluid[n]/fluid_energy;
    Cross(p.magnetic, velocity, bxv);
    for (int n = 0; n < 3; ++n) gradient[n] = electric[n] - bxv[n];
    if (std::sqrt(Dot(gradient, gradient)) <= tolerance) {
      *minimum = energy;
      cold->pressure = 0.0;
      for (int n = 0; n < 3; ++n) {
        cold->u[n] = fluid[n]/p.density;
        cold->electric[n] = electric[n];
      }
      return true;
    }
    Real hessian[3][3], rhs[3], step[3] = {};
    for (int i = 0; i < 3; ++i) {
      rhs[i] = -gradient[i];
      for (int j = 0; j < 3; ++j) {
        const Real identity = i == j ? 1.0 : 0.0;
        hessian[i][j] = identity + (bsq*identity - p.magnetic[i]*p.magnetic[j]
                                    - bxv[i]*bxv[j])/fluid_energy;
      }
    }
    if (!NewtonDirection(hessian, rhs, step)) return false;
    bool accepted = false;
    for (Real scale = 1.0; scale >= 1.0/1024.0; scale *= 0.5) {
      Real trial[3], trial_fluid[3];
      for (int n = 0; n < 3; ++n) trial[n] = electric[n] + scale*step[n];
      ColdEnergy(p, trial, trial_fluid);
      const Real trial_fluid_energy = std::sqrt(
          p.density*p.density + Dot(trial_fluid, trial_fluid));
      Real trial_velocity[3], trial_bxv[3], trial_gradient[3];
      for (int n = 0; n < 3; ++n) {
        trial_velocity[n] = trial_fluid[n]/trial_fluid_energy;
      }
      Cross(p.magnetic, trial_velocity, trial_bxv);
      for (int n = 0; n < 3; ++n) trial_gradient[n] = trial[n] - trial_bxv[n];
      // Near the minimum, objective changes are quadratic and round away
      // before its gradient converges. The Newton direction is a descent
      // direction for the squared gradient, whose root is the same minimum.
      if (Dot(trial_gradient, trial_gradient)
          <= (1.0 - 1.e-4*scale)*Dot(gradient, gradient)) {
        for (int n = 0; n < 3; ++n) electric[n] = trial[n];
        accepted = true;
        break;
      }
    }
    if (!accepted) return false;
  }
  return false;
}

// Pressure-floor branch of the atmosphere complementarity conditions:
// energy_lift >= 0, pressure >= floor, energy_lift*(pressure-floor) = 0.
// Retain mass, momentum and the DIRK Ohm equations. A cold bound minimizes over
// arbitrary E and is not a sufficient admissibility test with an Ohm constraint.
// The caller tries conservative recovery first, accounts for any accepted lift,
// and rechecks the projected state through native C2P and DIRK acceptance.
inline bool ProjectPressureFloor(const Problem &p, const PressureFloor &floor,
                                 Real tolerance, State *result, Real *energy_lift) {
  Real minimum;
  State seed;
  if (!MinimumEnergy(p, &minimum, &seed)) return false;
  seed.pressure = std::max(floor.absolute,
                          0.5*floor.beta_min*Dot(p.magnetic, p.magnetic));
  if (!SolveFromGuess(p, seed, tolerance, result, nullptr, &floor)) return false;
  const Real lorentz_sq = 1.0 + Dot(result->u, result->u);
  const Real inertia = p.density/std::sqrt(lorentz_sq)
      + p.gamma_ad*result->pressure/(p.gamma_ad - 1.0);
  const Real energy = inertia*lorentz_sq - result->pressure
      + 0.5*(Dot(result->electric, result->electric) + Dot(p.magnetic, p.magnetic));
  *energy_lift = energy - p.energy;
  const Real roundoff = 128.0*std::numeric_limits<Real>::epsilon()
      * std::max(std::abs(energy), std::abs(p.energy));
  return std::isfinite(*energy_lift) && *energy_lift > roundoff;
}

}  // namespace joint_ohm
#endif  // FIELD_FIELD_DIFFUSION_JOINT_OHM_SOLVE_HPP_
