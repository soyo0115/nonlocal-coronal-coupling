//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file electric_field.cpp
//! \brief evolve the cell-centered electric field with a conservative Ampere step plus
//! covariant stiff relaxation to the Ohm-law target

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <vector>

#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../coordinates/coordinates.hpp"
#include "../../eos/eos.hpp"
#include "../../field/field.hpp"
#include "../../hydro/hydro.hpp"
#include "../../hydro/em_exchange_geometry.hpp"
#include "../../mesh/mesh.hpp"
#include "electric_geometry.hpp"
#include "field_diffusion.hpp"
#include "joint_ohm_solve.hpp"

namespace {
inline Real SpatialGamma(const AthenaArray<Real> &g, int i,
                         Real uu1, Real uu2, Real uu3) {
  const Real usq = g(I11, i) * SQR(uu1) + 2.0 * g(I12, i) * uu1 * uu2
                 + 2.0 * g(I13, i) * uu1 * uu3 + g(I22, i) * SQR(uu2)
                 + 2.0 * g(I23, i) * uu2 * uu3 + g(I33, i) * SQR(uu3);
  return std::sqrt(1.0 + std::max(usq, static_cast<Real>(0.0)));
}

inline Real SpatialMetricDet(const AthenaArray<Real> &g, int i) {
  return g(I11, i) * (g(I22, i) * g(I33, i) - g(I23, i) * g(I23, i))
       - g(I12, i) * (g(I12, i) * g(I33, i) - g(I13, i) * g(I23, i))
       + g(I13, i) * (g(I12, i) * g(I23, i) - g(I13, i) * g(I22, i));
}

inline int LeviCivita3(const int a, const int b, const int c) {
  if (a == b || b == c || a == c) return 0;
  if ((a == 0 && b == 1 && c == 2) || (a == 1 && b == 2 && c == 0)
      || (a == 2 && b == 0 && c == 1)) {
    return 1;
  }
  return -1;
}

inline bool UseFlatMetricShortcut() {
  return (std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
}

inline void LoadFlatMetric(const int il, const int iu, AthenaArray<Real> &g,
                           AthenaArray<Real> &gi) {
  for (int i = il; i <= iu; ++i) {
    for (int n = 0; n < NMETRIC; ++n) {
      g(n, i) = 0.0;
      gi(n, i) = 0.0;
    }
    g(I00, i) = -1.0;
    g(I11, i) = 1.0;
    g(I22, i) = 1.0;
    g(I33, i) = 1.0;
    gi(I00, i) = -1.0;
    gi(I11, i) = 1.0;
    gi(I22, i) = 1.0;
    gi(I33, i) = 1.0;
  }
}

inline void LoadFlatCellVolume(Coordinates *pco, const int k, const int j,
                               const int il, const int iu, AthenaArray<Real> &vol) {
  const Real dy = pco->dx2f(j);
  const Real dz = pco->dx3f(k);
  for (int i = il; i <= iu; ++i) vol(i) = pco->dx1f(i) * dy * dz;
}

inline void LoadFlatFaceArea(Coordinates *pco, const int dir, const int k, const int j,
                             const int il, const int iu, AthenaArray<Real> &area) {
  if (dir == X1DIR) {
    const Real dy = pco->dx2f(j);
    const Real dz = pco->dx3f(k);
    for (int i = il; i <= iu; ++i) area(i) = dy * dz;
  } else if (dir == X2DIR) {
    const Real dz = pco->dx3f(k);
    for (int i = il; i <= iu; ++i) area(i) = pco->dx1f(i) * dz;
  } else {
    const Real dy = pco->dx2f(j);
    for (int i = il; i <= iu; ++i) area(i) = pco->dx1f(i) * dy;
  }
}

inline void GetFaceElectricMagneticState(const AthenaArray<Real> &ecc_state,
                                         Field *pf, const AthenaArray<Real> &bcc,
                                         int dir, int k, int j, int i,
                                         Real e[3], Real bcon[3]) {
  if (dir == X1DIR) {
    e[0] = 0.5 * (ecc_state(IB1, k, j, i - 1) + ecc_state(IB1, k, j, i));
    e[1] = 0.5 * (ecc_state(IB2, k, j, i - 1) + ecc_state(IB2, k, j, i));
    e[2] = 0.5 * (ecc_state(IB3, k, j, i - 1) + ecc_state(IB3, k, j, i));
    bcon[0] = pf->b.x1f(k, j, i);
    bcon[1] = 0.5 * (bcc(IB2, k, j, i - 1) + bcc(IB2, k, j, i));
    bcon[2] = 0.5 * (bcc(IB3, k, j, i - 1) + bcc(IB3, k, j, i));
  } else if (dir == X2DIR) {
    e[0] = 0.5 * (ecc_state(IB1, k, j - 1, i) + ecc_state(IB1, k, j, i));
    e[1] = 0.5 * (ecc_state(IB2, k, j - 1, i) + ecc_state(IB2, k, j, i));
    e[2] = 0.5 * (ecc_state(IB3, k, j - 1, i) + ecc_state(IB3, k, j, i));
    bcon[0] = 0.5 * (bcc(IB1, k, j - 1, i) + bcc(IB1, k, j, i));
    bcon[1] = pf->b.x2f(k, j, i);
    bcon[2] = 0.5 * (bcc(IB3, k, j - 1, i) + bcc(IB3, k, j, i));
  } else {
    e[0] = 0.5 * (ecc_state(IB1, k - 1, j, i) + ecc_state(IB1, k, j, i));
    e[1] = 0.5 * (ecc_state(IB2, k - 1, j, i) + ecc_state(IB2, k, j, i));
    e[2] = 0.5 * (ecc_state(IB3, k - 1, j, i) + ecc_state(IB3, k, j, i));
    bcon[0] = 0.5 * (bcc(IB1, k - 1, j, i) + bcc(IB1, k, j, i));
    bcon[1] = 0.5 * (bcc(IB2, k - 1, j, i) + bcc(IB2, k, j, i));
    bcon[2] = pf->b.x3f(k, j, i);
  }
}

inline Real Minmod(const Real a, const Real b, const Real c) {
  if ((a <= 0.0 && b <= 0.0 && c <= 0.0)
      || (a >= 0.0 && b >= 0.0 && c >= 0.0)) {
    const Real sign = (a < 0.0 ? static_cast<Real>(-1.0) : static_cast<Real>(1.0));
    return sign * std::min(std::abs(a), std::min(std::abs(b), std::abs(c)));
  }
  return 0.0;
}

inline void ReconstructInterface(const Real qll, const Real ql, const Real qr,
                                 const Real qrr, const bool reconstruct,
                                 Real *left, Real *right) {
  if (!reconstruct) {
    *left = ql;
    *right = qr;
    return;
  }
  const Real dl = ql - qll;
  const Real dc = qr - ql;
  const Real dr = qrr - qr;
  const Real slope_l = Minmod(2.0 * dl, 0.5 * (dl + dc), 2.0 * dc);
  const Real slope_r = Minmod(2.0 * dc, 0.5 * (dc + dr), 2.0 * dr);
  *left = ql + 0.5 * slope_l;
  *right = qr - 0.5 * slope_r;
}

inline void GetFaceElectricMagneticStates(const AthenaArray<Real> &ecc_state,
                                          Field *pf, const AthenaArray<Real> &bcc,
                                          int dir, int k, int j, int i,
                                          bool reconstruct,
                                          Real e_left[3], Real e_right[3],
                                          Real b_left[3], Real b_right[3]) {
  for (int comp = 0; comp < 3; ++comp) {
    const int n = comp + IB1;
    if (dir == X1DIR) {
      ReconstructInterface(ecc_state(n, k, j, i - 2), ecc_state(n, k, j, i - 1),
                           ecc_state(n, k, j, i), ecc_state(n, k, j, i + 1),
                           reconstruct, &e_left[comp], &e_right[comp]);
      ReconstructInterface(bcc(n, k, j, i - 2), bcc(n, k, j, i - 1),
                           bcc(n, k, j, i), bcc(n, k, j, i + 1),
                           reconstruct, &b_left[comp], &b_right[comp]);
    } else if (dir == X2DIR) {
      ReconstructInterface(ecc_state(n, k, j - 2, i), ecc_state(n, k, j - 1, i),
                           ecc_state(n, k, j, i), ecc_state(n, k, j + 1, i),
                           reconstruct, &e_left[comp], &e_right[comp]);
      ReconstructInterface(bcc(n, k, j - 2, i), bcc(n, k, j - 1, i),
                           bcc(n, k, j, i), bcc(n, k, j + 1, i),
                           reconstruct, &b_left[comp], &b_right[comp]);
    } else {
      ReconstructInterface(ecc_state(n, k - 2, j, i), ecc_state(n, k - 1, j, i),
                           ecc_state(n, k, j, i), ecc_state(n, k + 1, j, i),
                           reconstruct, &e_left[comp], &e_right[comp]);
      ReconstructInterface(bcc(n, k - 2, j, i), bcc(n, k - 1, j, i),
                           bcc(n, k, j, i), bcc(n, k + 1, j, i),
                           reconstruct, &b_left[comp], &b_right[comp]);
    }
  }

  // CT stores a single normal magnetic field on each face.
  if (dir == X1DIR) {
    b_left[0] = b_right[0] = pf->b.x1f(k, j, i);
  } else if (dir == X2DIR) {
    b_left[1] = b_right[1] = pf->b.x2f(k, j, i);
  } else {
    b_left[2] = b_right[2] = pf->b.x3f(k, j, i);
  }
}

inline void ComputeAmpereFluxDensity(const AthenaArray<Real> &g,
                                     const AthenaArray<Real> &gi, int i, int dir,
                                     const Real e[3], const Real bcon[3],
                                     Real flux[3]) {
  const Real alpha = std::sqrt(-1.0 / gi(I00, i));
  const Real beta[3] = {alpha * alpha * gi(I01, i),
                        alpha * alpha * gi(I02, i),
                        alpha * alpha * gi(I03, i)};
  const Real bcov[3] = {
      g(I11, i) * bcon[0] + g(I12, i) * bcon[1] + g(I13, i) * bcon[2],
      g(I12, i) * bcon[0] + g(I22, i) * bcon[1] + g(I23, i) * bcon[2],
      g(I13, i) * bcon[0] + g(I23, i) * bcon[1] + g(I33, i) * bcon[2]};
  const Real inv_sqrtg = 1.0 / std::sqrt(std::max(SpatialMetricDet(g, i),
                                                  static_cast<Real>(TINY_NUMBER)));
  for (int comp = 0; comp < 3; ++comp) {
    Real val = electric_geometry::AmpereShiftFlux(
        beta[dir], beta[comp], e[dir], e[comp]);
    for (int m = 0; m < 3; ++m) {
      const int eps = LeviCivita3(dir, comp, m);
      if (eps != 0) val += alpha * inv_sqrtg * static_cast<Real>(eps) * bcov[m];
    }
    flux[comp] = val;
  }
}

inline void LightConeBounds(const AthenaArray<Real> &g, int i, int dir,
                            Real *lambda_minus, Real *lambda_plus) {
  const int i0n[3] = {I01, I02, I03};
  const int inn[3] = {I11, I22, I33};
  const Real g0n = g(i0n[dir], i);
  const Real gnn = g(inn[dir], i);
  const Real disc = std::max(g0n * g0n - g(I00, i) * gnn,
                             static_cast<Real>(0.0));
  const Real root = std::sqrt(disc);
  const Real denom = std::copysign(
      std::max(std::abs(gnn), static_cast<Real>(TINY_NUMBER)), gnn);
  const Real l1 = (-g0n - root) / denom;
  const Real l2 = (-g0n + root) / denom;
  *lambda_minus = std::min(l1, l2);
  *lambda_plus = std::max(l1, l2);
}

inline void ComputeAmpereNumericalFlux(const AthenaArray<Real> &ecc_state,
                                       Field *pf, const AthenaArray<Real> &bcc,
                                       const AthenaArray<Real> &g,
                                       const AthenaArray<Real> &gi,
                                       int dir, int k, int j, int i,
                                       bool upwind, bool reconstruct,
                                       Real flux[3]) {
  if (!upwind) {
    Real e_face[3], b_face[3];
    GetFaceElectricMagneticState(ecc_state, pf, bcc, dir, k, j, i, e_face, b_face);
    ComputeAmpereFluxDensity(g, gi, i, dir, e_face, b_face, flux);
    return;
  }

  Real e_left[3], e_right[3], b_left[3], b_right[3];
  Real flux_left[3], flux_right[3];
  GetFaceElectricMagneticStates(ecc_state, pf, bcc, dir, k, j, i, reconstruct,
                                e_left, e_right, b_left, b_right);
  ComputeAmpereFluxDensity(g, gi, i, dir, e_left, b_left, flux_left);
  ComputeAmpereFluxDensity(g, gi, i, dir, e_right, b_right, flux_right);

  Real lambda_minus = 0.0;
  Real lambda_plus = 0.0;
  LightConeBounds(g, i, dir, &lambda_minus, &lambda_plus);
  const Real denom = lambda_plus - lambda_minus;
  int il = i, ir = i, jl = j, jr = j, kl = k, kr = k;
  if (dir == X1DIR) {
    il = i - 1;
  } else if (dir == X2DIR) {
    jl = j - 1;
  } else {
    kl = k - 1;
  }
  const Real stiff_relaxation_weight = std::min(
      pf->fdif.ElectricRelaxationWeight(kl, jl, il),
      pf->fdif.ElectricRelaxationWeight(kr, jr, ir));
  const Real jump_weight = static_cast<Real>(1.0)
                         - stiff_relaxation_weight;
  for (int comp = 0; comp < 3; ++comp) {
    // E^n is the zero-speed Gauss mode; psi handles its constraint propagation.
    if (comp == dir) {
      flux[comp] = 0.5 * (flux_left[comp] + flux_right[comp]);
    } else if (lambda_minus >= 0.0) {
      flux[comp] = flux_left[comp];
    } else if (lambda_plus <= 0.0) {
      flux[comp] = flux_right[comp];
    } else if (denom > static_cast<Real>(TINY_NUMBER)) {
      // Keep the physical Maxwell flux unchanged. Only its light-wave HLL jump
      // viscosity vanishes in the equilibrium limit, making the finite-eta
      // discretization asymptotic-preserving instead of generating an O(1/dx)
      // artificial current that the exact Ohm solve would faithfully amplify.
      flux[comp] = (lambda_plus * flux_left[comp]
                  - lambda_minus * flux_right[comp]
                  + jump_weight * lambda_plus * lambda_minus
                      * (e_right[comp] - e_left[comp]))
                 / denom;
    } else {
      flux[comp] = 0.5 * (flux_left[comp] + flux_right[comp]);
    }
  }
}

inline Real SpatialVecSq(const AthenaArray<Real> &g, int i, Real x1, Real x2, Real x3) {
  const Real x1_cov = g(I11, i) * x1 + g(I12, i) * x2 + g(I13, i) * x3;
  const Real x2_cov = g(I12, i) * x1 + g(I22, i) * x2 + g(I23, i) * x3;
  const Real x3_cov = g(I13, i) * x1 + g(I23, i) * x2 + g(I33, i) * x3;
  return x1 * x1_cov + x2 * x2_cov + x3 * x3_cov;
}

inline Real SpatialVecDot(const AthenaArray<Real> &g, int i,
                          Real x1, Real x2, Real x3,
                          Real y1, Real y2, Real y3) {
  const Real y1_cov = g(I11, i) * y1 + g(I12, i) * y2 + g(I13, i) * y3;
  const Real y2_cov = g(I12, i) * y1 + g(I22, i) * y2 + g(I23, i) * y3;
  const Real y3_cov = g(I13, i) * y1 + g(I23, i) * y2 + g(I33, i) * y3;
  return x1 * y1_cov + x2 * y2_cov + x3 * y3_cov;
}

// Keep the cell globalization/latch and MeshBlock acceptance bitwise consistent.
// An equivalent Cholesky-basis norm can differ by a few ULP at the tolerance boundary.
inline Real StrictElectricFixedPointResidual(
    const AthenaArray<Real> &g, int i, const Real input[3],
    const Real mapped[3], Real *state_scale = nullptr) {
  const Real input_norm = std::sqrt(std::max(
      SpatialVecSq(g, i, input[0], input[1], input[2]),
      static_cast<Real>(0.0)));
  const Real mapped_norm = std::sqrt(std::max(
      SpatialVecSq(g, i, mapped[0], mapped[1], mapped[2]),
      static_cast<Real>(0.0)));
  const Real scale = std::max(
      static_cast<Real>(1.0), std::max(input_norm, mapped_norm));
  const Real delta_norm = std::sqrt(std::max(
      SpatialVecSq(g, i, mapped[0] - input[0], mapped[1] - input[1],
                   mapped[2] - input[2]),
      static_cast<Real>(0.0)));
  if (state_scale != nullptr) *state_scale = scale;
  return delta_norm / scale;
}

struct CouplingOrthonormalMap {
  Real u11, u12, u13, u22, u23, u33;
};

inline bool BuildCouplingOrthonormalMap(const AthenaArray<Real> &g, int i,
                                        CouplingOrthonormalMap *map) {
  // Cholesky factor g=U^T U maps a contravariant coordinate vector to an
  // orthonormal vector. Solving in this basis removes the coordinate
  // singularity of E^phi near a polar axis without changing the local root.
  const Real d11 = g(I11, i);
  if (!std::isfinite(d11) || d11 <= static_cast<Real>(0.0)) return false;
  map->u11 = std::sqrt(d11);
  map->u12 = g(I12, i) / map->u11;
  map->u13 = g(I13, i) / map->u11;
  const Real d22 = g(I22, i) - SQR(map->u12);
  if (!std::isfinite(d22) || d22 <= static_cast<Real>(0.0)) return false;
  map->u22 = std::sqrt(d22);
  map->u23 = (g(I23, i) - map->u12 * map->u13) / map->u22;
  const Real d33 = g(I33, i) - SQR(map->u13) - SQR(map->u23);
  if (!std::isfinite(d33) || d33 <= static_cast<Real>(0.0)) return false;
  map->u33 = std::sqrt(d33);
  return std::isfinite(map->u12) && std::isfinite(map->u13)
      && std::isfinite(map->u23) && std::isfinite(map->u33);
}

inline void ContravariantToCouplingOrthonormal(
    const CouplingOrthonormalMap &map, const Real coordinate[3], Real local[3]) {
  local[0] = map.u11 * coordinate[0] + map.u12 * coordinate[1]
           + map.u13 * coordinate[2];
  local[1] = map.u22 * coordinate[1] + map.u23 * coordinate[2];
  local[2] = map.u33 * coordinate[2];
}

inline void CouplingOrthonormalToContravariant(
    const CouplingOrthonormalMap &map, const Real local[3], Real coordinate[3]) {
  coordinate[2] = local[2] / map.u33;
  coordinate[1] = (local[1] - map.u23 * coordinate[2]) / map.u22;
  coordinate[0] = (local[0] - map.u12 * coordinate[1]
                  - map.u13 * coordinate[2]) / map.u11;
}

inline void StoreCouplingTrial(AthenaArray<Real> &ecc_state, int k, int j, int i,
                               const CouplingOrthonormalMap &map,
                               bool use_orthonormal, const Real trial[4],
                               const Real solver_scale[4],
                               const Real solver_offset[4],
                               int variable_count, Real eta_base, Real eta_range,
                               AthenaArray<Real> &eta_trial) {
  const Real physical_trial[3] = {
      solver_offset[0] + trial[0] * solver_scale[0],
      solver_offset[1] + trial[1] * solver_scale[1],
      solver_offset[2] + trial[2] * solver_scale[2]};
  Real coordinate[3] = {
      physical_trial[0], physical_trial[1], physical_trial[2]};
  if (use_orthonormal) {
    CouplingOrthonormalToContravariant(map, physical_trial, coordinate);
  }
  for (int n = 0; n < 3; ++n) {
    ecc_state(IB1 + n, k, j, i) = coordinate[n];
  }
  if (variable_count == 4) {
    // Projection only enforces the constitutive domain. The accepted residual
    // remains eta_model-eta_trial, so this does not alter or cap Ohm's law.
    const Real normalized_eta = std::min(
        std::max(trial[3], static_cast<Real>(0.0)), static_cast<Real>(1.0));
    eta_trial(k, j, i) = eta_base + eta_range * normalized_eta;
  }
}

inline Real CouplingVectorNormSq(const AthenaArray<Real> &g, int i,
                                 bool use_orthonormal, const Real vector[4],
                                 int variable_count = 3) {
  Real norm_sq = 0.0;
  if (use_orthonormal) {
    norm_sq = SQR(vector[0]) + SQR(vector[1]) + SQR(vector[2]);
  } else {
    norm_sq = std::max(
        SpatialVecDot(g, i, vector[0], vector[1], vector[2],
                      vector[0], vector[1], vector[2]),
        static_cast<Real>(0.0));
  }
  if (variable_count == 4) norm_sq += SQR(vector[3]);
  return norm_sq;
}

inline bool InvertCouplingMatrix(const Real matrix[4][4], Real inverse[4][4],
                                 int variable_count) {
  Real augmented[4][8] = {};
  Real matrix_scale = 0.0;
  for (int row = 0; row < variable_count; ++row) {
    for (int col = 0; col < variable_count; ++col) {
      augmented[row][col] = matrix[row][col];
      augmented[row][variable_count + col] = (row == col ? 1.0 : 0.0);
      matrix_scale = std::max(matrix_scale, std::abs(matrix[row][col]));
    }
  }
  if (!std::isfinite(matrix_scale)) return false;
  const Real pivot_floor = 128.0 * std::numeric_limits<Real>::epsilon()
      * std::max(static_cast<Real>(1.0), matrix_scale);
  for (int col = 0; col < variable_count; ++col) {
    int pivot_row = col;
    Real pivot_abs = std::abs(augmented[col][col]);
    for (int row = col + 1; row < variable_count; ++row) {
      const Real candidate = std::abs(augmented[row][col]);
      if (candidate > pivot_abs) {
        pivot_abs = candidate;
        pivot_row = row;
      }
    }
    if (!std::isfinite(pivot_abs) || pivot_abs <= pivot_floor) return false;
    if (pivot_row != col) {
      for (int n = 0; n < 2 * variable_count; ++n) {
        std::swap(augmented[col][n], augmented[pivot_row][n]);
      }
    }
    const Real inverse_pivot = 1.0 / augmented[col][col];
    for (int n = 0; n < 2 * variable_count; ++n) {
      augmented[col][n] *= inverse_pivot;
    }
    for (int row = 0; row < variable_count; ++row) {
      if (row == col) continue;
      const Real factor = augmented[row][col];
      for (int n = 0; n < 2 * variable_count; ++n) {
        augmented[row][n] -= factor * augmented[col][n];
      }
    }
  }
  bool finite = true;
  for (int row = 0; row < variable_count; ++row) {
    for (int col = 0; col < variable_count; ++col) {
      inverse[row][col] = augmented[row][variable_count + col];
      finite = finite && std::isfinite(inverse[row][col]);
    }
  }
  return finite;
}

inline bool ComputeCouplingTrustRegionDirection(
    const Real jacobian[4][4], const Real residual[4], int variable_count,
    Real trust_radius, Real step[4], Real inverse_model[4][4]) {
  if (!(trust_radius > static_cast<Real>(0.0)) || !std::isfinite(trust_radius)) {
    return false;
  }

  Real inverse_jacobian[4][4] = {};
  bool direct_newton = InvertCouplingMatrix(
      jacobian, inverse_jacobian, variable_count);
  Real direct_step[4] = {};
  Real direct_norm_sq = 0.0;
  if (direct_newton) {
    for (int row = 0; row < variable_count; ++row) {
      for (int col = 0; col < variable_count; ++col) {
        direct_step[row] -= inverse_jacobian[row][col] * residual[col];
      }
      direct_newton = direct_newton && std::isfinite(direct_step[row]);
      direct_norm_sq += SQR(direct_step[row]);
    }
  }
  if (direct_newton && std::isfinite(direct_norm_sq)
      && direct_norm_sq <= SQR(trust_radius)) {
    for (int row = 0; row < variable_count; ++row) {
      step[row] = direct_step[row];
      for (int col = 0; col < variable_count; ++col) {
        inverse_model[row][col] = inverse_jacobian[row][col];
      }
    }
    return true;
  }

  // Near a constitutive/floor kink J can be invertible but nearly singular.
  // Merely truncating -J^-1 F preserves its unreliable direction. Instead solve
  // the Levenberg-Marquardt model
  //   (J^T J + lambda I) p = -J^T F
  // and increase lambda until p lies in the trust region. This changes only the
  // nonlinear search path; every accepted state is still checked against F=0.
  Real normal[4][4] = {};
  Real gradient[4] = {};
  Real normal_scale = 0.0;
  Real gradient_norm_sq = 0.0;
  for (int row = 0; row < variable_count; ++row) {
    for (int col = 0; col < variable_count; ++col) {
      gradient[col] += jacobian[row][col] * residual[row];
      for (int other = 0; other < variable_count; ++other) {
        normal[col][other] += jacobian[row][col] * jacobian[row][other];
      }
    }
  }
  for (int row = 0; row < variable_count; ++row) {
    gradient_norm_sq += SQR(gradient[row]);
    for (int col = 0; col < variable_count; ++col) {
      normal_scale = std::max(normal_scale, std::abs(normal[row][col]));
    }
  }
  if (!std::isfinite(normal_scale) || !std::isfinite(gradient_norm_sq)
      || gradient_norm_sq <= std::numeric_limits<Real>::min()) {
    return false;
  }

  const Real epsilon = std::numeric_limits<Real>::epsilon();
  Real lambda = 128.0 * epsilon
      * std::max(static_cast<Real>(1.0), normal_scale);
  for (int attempt = 0; attempt < 80; ++attempt) {
    Real damped[4][4] = {};
    Real inverse_damped[4][4] = {};
    for (int row = 0; row < variable_count; ++row) {
      for (int col = 0; col < variable_count; ++col) {
        damped[row][col] = normal[row][col];
      }
      damped[row][row] += lambda;
    }
    if (InvertCouplingMatrix(damped, inverse_damped, variable_count)) {
      Real candidate[4] = {};
      Real candidate_norm_sq = 0.0;
      Real directional_derivative = 0.0;
      bool finite = true;
      for (int row = 0; row < variable_count; ++row) {
        for (int col = 0; col < variable_count; ++col) {
          candidate[row] -= inverse_damped[row][col] * gradient[col];
        }
        finite = finite && std::isfinite(candidate[row]);
        candidate_norm_sq += SQR(candidate[row]);
        directional_derivative += candidate[row] * gradient[row];
      }
      if (finite && std::isfinite(candidate_norm_sq)
          && candidate_norm_sq <= SQR(trust_radius)
          && directional_derivative < static_cast<Real>(0.0)) {
        for (int row = 0; row < variable_count; ++row) {
          step[row] = candidate[row];
          for (int col = 0; col < variable_count; ++col) {
            inverse_model[row][col] = 0.0;
            for (int n = 0; n < variable_count; ++n) {
              inverse_model[row][col] +=
                  inverse_damped[row][n] * jacobian[col][n];
            }
          }
        }
        return true;
      }
    }
    lambda *= static_cast<Real>(2.0);
    if (!std::isfinite(lambda)) break;
  }
  return false;
}

inline Real CouplingJacobianProbeStep(const Real state,
                                      const Real physical_scale,
                                      const Real nested_tolerance) {
  // The residual map contains an iterative primitive/Ohm recovery. For a
  // central difference, balancing its O(h^2) truncation error against the
  // nested recovery error gives h=O(error^(1/3)). The probe driver detects a
  // C2P admissibility boundary and halves h there, so this smooth-domain scale
  // does not differentiate across a projected state.
  const Real relative_step = std::cbrt(std::max(
      std::numeric_limits<Real>::epsilon(), std::abs(nested_tolerance)));
  // Electric components in GR atmospheres can be many orders of magnitude
  // below unity. A unit absolute scale would move a finite-difference probe
  // across the entire anomalous-current trigger and differentiate another
  // branch. Use the local orthonormal field scale instead. The floor keeps a
  // nonzero, representable probe in an exact vacuum state.
  const Real scale = std::max(
      std::max(std::abs(state), std::abs(physical_scale)),
      std::sqrt(std::numeric_limits<Real>::epsilon()));
  return relative_step * scale;
}

inline Real CouplingBoundedScalarProbeStep(const Real state) {
  // Eta probes do not change E and therefore do not invoke a different C2P
  // state. Machine-precision scaling resolves roots close to either bound
  // without the larger recovery-noise allowance needed by electric probes.
  return std::sqrt(std::numeric_limits<Real>::epsilon())
      * std::max(static_cast<Real>(1.0), std::abs(state));
}

inline bool CouplingConstitutiveHomotopyActive(const Real mode) {
  return std::isfinite(mode) && mode <= static_cast<Real>(-1.0);
}

inline Real CouplingConstitutiveHomotopyFraction(const Real mode) {
  return std::min(
      std::max(-mode - static_cast<Real>(1.0), static_cast<Real>(0.0)),
      static_cast<Real>(1.0));
}

inline Real EncodeCouplingConstitutiveHomotopy(const Real fraction) {
  return -static_cast<Real>(1.0) - std::min(
      std::max(fraction, static_cast<Real>(0.0)), static_cast<Real>(1.0));
}

inline void ApplyElectricMagnitudeLimit(const AthenaArray<Real> &g, int i, Real limit,
                                        Real b1, Real b2, Real b3,
                                        Real *e1, Real *e2, Real *e3) {
  if (limit <= 0.0) return;
  const Real b_sq = SpatialVecSq(g, i, b1, b2, b3);
  if (b_sq <= static_cast<Real>(TINY_NUMBER)) return;
  const Real e_sq = SpatialVecSq(g, i, *e1, *e2, *e3);
  const Real e_sq_max = limit * b_sq;
  if (e_sq > e_sq_max) {
    const Real scale = std::sqrt(
        e_sq_max / std::max(e_sq, static_cast<Real>(TINY_NUMBER)));
    *e1 *= scale;
    *e2 *= scale;
    *e3 *= scale;
  }
}

inline void ComputeProjectedElectric(const AthenaArray<Real> &g, int i,
                                     Real v1, Real v2, Real v3,
                                     Real e1, Real e2, Real e3,
                                     Real *p1, Real *p2, Real *p3) {
  const Real v1_cov = g(I11, i) * v1 + g(I12, i) * v2 + g(I13, i) * v3;
  const Real v2_cov = g(I12, i) * v1 + g(I22, i) * v2 + g(I23, i) * v3;
  const Real v3_cov = g(I13, i) * v1 + g(I23, i) * v2 + g(I33, i) * v3;
  const Real vdot = e1 * v1_cov + e2 * v2_cov + e3 * v3_cov;
  *p1 = e1 - v1 * vdot;
  *p2 = e2 - v2 * vdot;
  *p3 = e3 - v3 * vdot;
}

inline void SolveImplicitElectricProjector(const AthenaArray<Real> &g, int i,
                                          Real v1, Real v2, Real v3,
                                          Real mu,
                                          Real rhs1, Real rhs2, Real rhs3,
                                          Real *e1, Real *e2, Real *e3) {
  if (mu <= 0.0) {
    *e1 = rhs1;
    *e2 = rhs2;
    *e3 = rhs3;
    return;
  }
  const Real a = 1.0 + mu;
  const Real v1_cov = g(I11, i) * v1 + g(I12, i) * v2 + g(I13, i) * v3;
  const Real v2_cov = g(I12, i) * v1 + g(I22, i) * v2 + g(I23, i) * v3;
  const Real v3_cov = g(I13, i) * v1 + g(I23, i) * v2 + g(I33, i) * v3;
  const Real v2sq = v1 * v1_cov + v2 * v2_cov + v3 * v3_cov;
  const Real vdot_rhs = rhs1 * v1_cov + rhs2 * v2_cov + rhs3 * v3_cov;
  const Real denom = std::max(a - mu * v2sq, static_cast<Real>(TINY_NUMBER));
  const Real coeff = mu / (a * denom);
  *e1 = rhs1 / a + coeff * v1 * vdot_rhs;
  *e2 = rhs2 / a + coeff * v2 * vdot_rhs;
  *e3 = rhs3 / a + coeff * v3 * vdot_rhs;
}

inline void SolveScaledElectricProjector(const AthenaArray<Real> &g, int i,
                                         Real v1, Real v2, Real v3,
                                         Real diagonal, Real projector_weight,
                                         Real rhs1, Real rhs2, Real rhs3,
                                         Real *e1, Real *e2, Real *e3) {
  const Real v1_cov = g(I11, i) * v1 + g(I12, i) * v2 + g(I13, i) * v3;
  const Real v2_cov = g(I12, i) * v1 + g(I22, i) * v2 + g(I23, i) * v3;
  const Real v3_cov = g(I13, i) * v1 + g(I23, i) * v2 + g(I33, i) * v3;
  const Real v_sq = v1 * v1_cov + v2 * v2_cov + v3 * v3_cov;
  const Real denom = diagonal - projector_weight * v_sq;
  const Real vdot_rhs = rhs1 * v1_cov + rhs2 * v2_cov + rhs3 * v3_cov;
  const Real correction = projector_weight * vdot_rhs / denom;
  *e1 = (rhs1 + correction * v1) / diagonal;
  *e2 = (rhs2 + correction * v2) / diagonal;
  *e3 = (rhs3 + correction * v3) / diagonal;
}

inline void AdvanceElectricLocalThetaIMEXStage(const AthenaArray<Real> &g, int i,
                                          Real v1, Real v2, Real v3,
                                          Real alpha, Real gamma, Real eta,
                                          Real explicit_dt, Real implicit_dt,
                                          Real implicit_theta,
                                          Real rhs1, Real rhs2, Real rhs3,
                                          Real target1, Real target2, Real target3,
                                          Real b1, Real b2, Real b3,
                                          Real limit,
                                          Real prev1, Real prev2, Real prev3,
                                          Real *e1, Real *e2, Real *e3) {
  if (explicit_dt <= 0.0 && implicit_dt <= 0.0) return;
  const Real b_sq = SpatialVecSq(g, i, b1, b2, b3);
  if (eta <= static_cast<Real>(0.0)) {
    // Strict IMEX treats eta=0 as the constrained ideal limit, not vacuum Ampere.
    *e1 = target1;
    *e2 = target2;
    *e3 = target3;
    return;
  }

  const Real theta = std::min(std::max(implicit_theta, static_cast<Real>(0.5)),
                              static_cast<Real>(1.0));
  const Real relaxation_time = implicit_dt * alpha * gamma;
  const Real v1_cov = g(I11, i) * v1 + g(I12, i) * v2 + g(I13, i) * v3;
  const Real v2_cov = g(I12, i) * v1 + g(I22, i) * v2 + g(I23, i) * v3;
  const Real v3_cov = g(I13, i) * v1 + g(I23, i) * v2 + g(I33, i) * v3;
  const Real vdot_prev = prev1 * v1_cov + prev2 * v2_cov + prev3 * v3_cov;
  const Real pold1 = prev1 - v1 * vdot_prev;
  const Real pold2 = prev2 - v2 * vdot_prev;
  const Real pold3 = prev3 - v3 * vdot_prev;
  const Real explicit1 = (*e1) + explicit_dt * rhs1;
  const Real explicit2 = (*e2) + explicit_dt * rhs2;
  const Real explicit3 = (*e3) + explicit_dt * rhs3;
  if (relaxation_time <= eta) {
    const Real lambda = relaxation_time / eta;
    const Real rhs_impl1 = explicit1 + lambda * target1
                         - (1.0 - theta) * lambda * pold1;
    const Real rhs_impl2 = explicit2 + lambda * target2
                         - (1.0 - theta) * lambda * pold2;
    const Real rhs_impl3 = explicit3 + lambda * target3
                         - (1.0 - theta) * lambda * pold3;
    SolveImplicitElectricProjector(g, i, v1, v2, v3, theta * lambda,
                                   rhs_impl1, rhs_impl2, rhs_impl3, e1, e2, e3);
  } else {
    // Divide the stage equation by lambda. This is algebraically identical
    // and remains finite for every positive representable eta.
    const Real inv_lambda = eta / relaxation_time;
    const Real rhs_impl1 = inv_lambda * explicit1 + target1
                         - (1.0 - theta) * pold1;
    const Real rhs_impl2 = inv_lambda * explicit2 + target2
                         - (1.0 - theta) * pold2;
    const Real rhs_impl3 = inv_lambda * explicit3 + target3
                         - (1.0 - theta) * pold3;
    SolveScaledElectricProjector(g, i, v1, v2, v3,
                                 inv_lambda + theta, theta,
                                 rhs_impl1, rhs_impl2, rhs_impl3, e1, e2, e3);
  }

  if (limit > 0.0) {
    if (b_sq > static_cast<Real>(TINY_NUMBER)) {
      ApplyElectricMagnitudeLimit(g, i, limit, b1, b2, b3, e1, e2, e3);
    } else {
      // Preserve the historical limiter's vacuum regularization only when
      // that empirical limiter was explicitly enabled.
      *e1 = target1;
      *e2 = target2;
      *e3 = target3;
    }
  }
}

inline Real ConductionCurrentInvariant(const AthenaArray<Real> &g, int i,
                                       Real gamma, Real v1, Real v2, Real v3,
                                       Real c1, Real c2, Real c3,
                                       Real *jp1 = nullptr, Real *jp2 = nullptr,
                                       Real *jp3 = nullptr) {
  Real projected[3];
  const Real invariant = electric_geometry::RecoverOrthogonalConductionCurrent(
      g(I11, i), g(I12, i), g(I13, i), g(I22, i), g(I23, i), g(I33, i),
      gamma, v1, v2, v3, c1, c2, c3, projected);
  if (jp1 != nullptr) *jp1 = projected[0];
  if (jp2 != nullptr) *jp2 = projected[1];
  if (jp3 != nullptr) *jp3 = projected[2];
  return invariant;
}

struct AnomalousOhmEvaluation {
  Real e1, e2, e3;
  Real eta_model;
  Real trigger_alpha;
  Real trigger_smooth;
};

struct AnomalousEtaEvaluation {
  Real eta_model;
  Real trigger_alpha;
  Real trigger_smooth;
};

struct AnomalousRootDiagnostics {
  Real residual_lo;
  Real residual_hi;
  Real eta_solution;
  Real final_residual;
  int failure_reason;
};

inline AnomalousEtaEvaluation EvaluateAnomalousEtaClosure(
    Real conduction_current_sq, Real comoving_magnetic_sq,
    Real fluid_enthalpy_density, Real rest_mass_density, Real gas_pressure,
    bool use_total_inertia,
    Real eta_base, Real eta_anom, Real trigger_crit, Real trigger_width,
    Real density_crit, Real density_width,
    Real pressure_crit, Real pressure_width,
    bool compact_environment_gate) {
  AnomalousEtaEvaluation result;
  // Both supported denominators are fluid-frame scalars with energy-density
  // units. The total-inertia form remains finite through magnetic nulls while
  // retaining the high-magnetization limit of the historical j_perp/sqrt(b^2)
  // trigger.
  result.trigger_alpha = electric_geometry::CovariantAnomalousTriggerAlpha(
      conduction_current_sq, comoving_magnetic_sq, fluid_enthalpy_density,
      use_total_inertia);
  const Real current_gate = electric_geometry::SmoothUnitTanh(
      (result.trigger_alpha - trigger_crit) / trigger_width);
  const Real density_gate = electric_geometry::CovariantAnomalousDensityGate(
      rest_mass_density, density_crit, density_width, compact_environment_gate);
  const Real pressure_gate = electric_geometry::CovariantAnomalousPressureGate(
      gas_pressure, pressure_crit, pressure_width, compact_environment_gate);
  result.trigger_smooth = current_gate * density_gate * pressure_gate;
  result.eta_model = eta_base + eta_anom * result.trigger_smooth;
  return result;
}

inline AnomalousOhmEvaluation EvaluateAnomalousOhmStage(
    const AthenaArray<Real> &g, int i, Real v1, Real v2, Real v3,
    Real lapse, Real gamma, Real fluid_enthalpy_density,
    Real rest_mass_density, Real gas_pressure, bool use_total_inertia,
    Real eta_trial, Real eta_base, Real eta_anom,
    Real trigger_crit, Real trigger_width,
    Real density_crit, Real density_width,
    Real pressure_crit, Real pressure_width, bool compact_environment_gate,
    Real implicit_dt, Real target1, Real target2, Real target3,
    Real b1, Real b2, Real b3, Real base1, Real base2, Real base3) {
  AnomalousOhmEvaluation result;
  result.e1 = base1;
  result.e2 = base2;
  result.e3 = base3;
  AdvanceElectricLocalThetaIMEXStage(
      g, i, v1, v2, v3, lapse, gamma, eta_trial,
      0.0, implicit_dt, 1.0, 0.0, 0.0, 0.0,
      target1, target2, target3, b1, b2, b3, 0.0,
      base1, base2, base3, &result.e1, &result.e2, &result.e3);
  const Real inv_dt = 1.0 / implicit_dt;
  const Real j1 = -(result.e1 - base1) * inv_dt;
  const Real j2 = -(result.e2 - base2) * inv_dt;
  const Real j3 = -(result.e3 - base3) * inv_dt;
  const Real jsq = ConductionCurrentInvariant(
      g, i, gamma, v1, v2, v3, j1, j2, j3);
  const Real bsq = electric_geometry::ComputeComovingMagneticInvariant(
      g(I11, i), g(I12, i), g(I13, i), g(I22, i), g(I23, i), g(I33, i),
      lapse, gamma, v1, v2, v3, result.e1, result.e2, result.e3,
      b1, b2, b3);
  const AnomalousEtaEvaluation closure = EvaluateAnomalousEtaClosure(
      jsq, bsq, fluid_enthalpy_density, rest_mass_density, gas_pressure,
      use_total_inertia,
      eta_base, eta_anom, trigger_crit, trigger_width,
      density_crit, density_width, pressure_crit, pressure_width,
      compact_environment_gate);
  result.trigger_alpha = closure.trigger_alpha;
  result.trigger_smooth = closure.trigger_smooth;
  result.eta_model = closure.eta_model;
  return result;
}

// Exact fixed-primitive eta/E subsolve. The outer coupling iteration recovers
// u(E) from the conserved stage state, and this scalar solve then enforces both
// the DIRK Ohm update and eta=eta_model at that same primitive state.
inline Real SolveStableAnomalousOhmState(
    const AthenaArray<Real> &g, int i, Real v1, Real v2, Real v3,
    Real lapse, Real gamma, Real fluid_enthalpy_density,
    Real rest_mass_density, Real gas_pressure, bool use_total_inertia,
    Real eta_base, Real eta_anom, Real eta_reference,
    Real trigger_crit, Real trigger_width,
    Real density_crit, Real density_width,
    Real pressure_crit, Real pressure_width, bool compact_environment_gate,
    Real eta_tolerance,
    Real implicit_dt, Real target1, Real target2, Real target3,
    Real b1, Real b2, Real b3, Real base1, Real base2, Real base3,
    Real *e1, Real *e2, Real *e3, Real *trigger_alpha,
    Real *trigger_smooth, Real *normalized_root_residual,
    AnomalousRootDiagnostics *diagnostics = nullptr) {
  const Real eta_lo = eta_base;
  const Real eta_hi = eta_base + eta_anom;
  const Real eta_range = eta_hi - eta_lo;
  auto evaluate = [&](Real eta_trial) {
    return EvaluateAnomalousOhmStage(
        g, i, v1, v2, v3, lapse, gamma, fluid_enthalpy_density,
        rest_mass_density, gas_pressure, use_total_inertia,
        eta_trial, eta_base, eta_anom, trigger_crit, trigger_width,
        density_crit, density_width, pressure_crit, pressure_width,
        compact_environment_gate, implicit_dt,
        target1, target2, target3, b1, b2, b3, base1, base2, base3);
  };
  const AnomalousOhmEvaluation lo = evaluate(eta_lo);
  const AnomalousOhmEvaluation hi = evaluate(eta_hi);
  const Real residual_lo = eta_lo - lo.eta_model;
  const Real residual_hi = eta_hi - hi.eta_model;
  if (diagnostics != nullptr) {
    diagnostics->residual_lo = residual_lo;
    diagnostics->residual_hi = residual_hi;
    diagnostics->eta_solution = std::numeric_limits<Real>::quiet_NaN();
    diagnostics->final_residual = std::numeric_limits<Real>::quiet_NaN();
    diagnostics->failure_reason = 0;
  }
  const bool valid_bracket = std::isfinite(residual_lo)
      && std::isfinite(residual_hi) && residual_lo <= static_cast<Real>(0.0)
      && residual_hi >= static_cast<Real>(0.0) && eta_range > static_cast<Real>(0.0);
  if (!valid_bracket) {
    if (diagnostics != nullptr) diagnostics->failure_reason = 1;
    const Real invalid = std::numeric_limits<Real>::quiet_NaN();
    *e1 = invalid;
    *e2 = invalid;
    *e3 = invalid;
    *trigger_alpha = invalid;
    *trigger_smooth = invalid;
    *normalized_root_residual = invalid;
    return invalid;
  }

  auto model_slope = [&](Real eta_root) {
    const Real probe = std::max(
        static_cast<Real>(32.0) * eta_tolerance,
        std::sqrt(std::numeric_limits<Real>::epsilon()) * eta_range);
    const Real probe_lo = std::max(eta_lo, eta_root - probe);
    const Real probe_hi = std::min(eta_hi, eta_root + probe);
    if (!(probe_hi > probe_lo)) {
      return std::numeric_limits<Real>::infinity();
    }
    return (evaluate(probe_hi).eta_model - evaluate(probe_lo).eta_model)
         / (probe_hi - probe_lo);
  };
  auto is_stable_root = [&](Real eta_root) {
    const Real slope = model_slope(eta_root);
    return std::isfinite(slope) && std::abs(slope) < static_cast<Real>(1.0);
  };
  auto bisect_root = [&](Real left, Real right, Real left_residual,
                         Real right_residual, Real *root,
                         AnomalousOhmEvaluation *root_evaluation) {
    if (!std::isfinite(left_residual) || !std::isfinite(right_residual)
        || left_residual * right_residual > static_cast<Real>(0.0)) {
      return false;
    }
    Real trial = left;
    AnomalousOhmEvaluation trial_evaluation = evaluate(trial);
    Real trial_residual = left_residual;
    for (int iter = 0; iter < 64; ++iter) {
      trial = static_cast<Real>(0.5) * (left + right);
      trial_evaluation = evaluate(trial);
      trial_residual = trial - trial_evaluation.eta_model;
      if (!std::isfinite(trial_residual)) return false;
      if (std::abs(trial_residual) <= eta_tolerance) break;
      if ((left_residual <= static_cast<Real>(0.0)
           && trial_residual >= static_cast<Real>(0.0))
          || (left_residual >= static_cast<Real>(0.0)
              && trial_residual <= static_cast<Real>(0.0))) {
        right = trial;
        right_residual = trial_residual;
      } else {
        left = trial;
        left_residual = trial_residual;
      }
    }
    *root = trial;
    *root_evaluation = trial_evaluation;
    return std::abs(trial_residual) <= eta_tolerance;
  };

  // The smooth current trigger can make eta=eta_model(E(eta)) multivalued.
  // Continue the stable branch selected by the synchronized incoming stage;
  // using a global endpoint bracket here would switch branches as the outer
  // electric/primitive trial changes, making that outer map discontinuous.
  const Real continuation_reference = std::min(
      std::max(eta_reference, eta_lo), eta_hi);
  Real eta_solution = continuation_reference;
  AnomalousOhmEvaluation solution = evaluate(eta_solution);
  bool root_found = false;
  for (int iter = 0; iter < 64; ++iter) {
    const Real residual = eta_solution - solution.eta_model;
    if (!std::isfinite(residual)) break;
    if (std::abs(residual) <= eta_tolerance) {
      root_found = is_stable_root(eta_solution);
      break;
    }
    const Real eta_next = std::min(std::max(solution.eta_model, eta_lo), eta_hi);
    const AnomalousOhmEvaluation next_solution = evaluate(eta_next);
    const Real next_residual = eta_next - next_solution.eta_model;
    if (!std::isfinite(next_residual)) break;
    if (residual * next_residual <= static_cast<Real>(0.0)) {
      Real bracket_root = eta_solution;
      AnomalousOhmEvaluation bracket_solution = solution;
      if (bisect_root(eta_solution, eta_next, residual, next_residual,
                      &bracket_root, &bracket_solution)
          && is_stable_root(bracket_root)) {
        eta_solution = bracket_root;
        solution = bracket_solution;
        root_found = true;
      }
      break;
    }
    if (eta_next == eta_solution) break;
    eta_solution = eta_next;
    solution = next_solution;
  }

  if (!root_found) {
    // Rare fallback: enumerate every sign-changing root and retain the stable
    // one nearest the immutable continuation anchor. This still solves the
    // original constitutive equation; it is branch selection, not clipping or
    // a lagged approximation. Marginal/unstable roots are considered only if
    // no stable solution exists.
    constexpr int root_scan_intervals = 256;
    bool stable_found = false;
    bool any_found = false;
    Real stable_distance = std::numeric_limits<Real>::infinity();
    Real any_distance = std::numeric_limits<Real>::infinity();
    Real stable_eta = eta_lo;
    Real any_eta = eta_lo;
    AnomalousOhmEvaluation stable_solution = lo;
    AnomalousOhmEvaluation any_solution = lo;
    auto consider_root = [&](Real root, const AnomalousOhmEvaluation &evaluation) {
      const Real residual = root - evaluation.eta_model;
      if (!std::isfinite(residual) || std::abs(residual) > eta_tolerance) return;
      const Real distance = std::abs(root - continuation_reference);
      if (distance < any_distance) {
        any_found = true;
        any_distance = distance;
        any_eta = root;
        any_solution = evaluation;
      }
      if (is_stable_root(root) && distance < stable_distance) {
        stable_found = true;
        stable_distance = distance;
        stable_eta = root;
        stable_solution = evaluation;
      }
    };
    consider_root(eta_lo, lo);
    Real scan_left = eta_lo;
    AnomalousOhmEvaluation scan_left_solution = lo;
    Real scan_left_residual = residual_lo;
    for (int scan = 1; scan <= root_scan_intervals; ++scan) {
      const Real scan_right = eta_lo + eta_range
          * static_cast<Real>(scan) / static_cast<Real>(root_scan_intervals);
      const AnomalousOhmEvaluation scan_right_solution = evaluate(scan_right);
      const Real scan_right_residual = scan_right - scan_right_solution.eta_model;
      if (std::isfinite(scan_left_residual) && std::isfinite(scan_right_residual)
          && scan_left_residual * scan_right_residual <= static_cast<Real>(0.0)) {
        Real root = scan_left;
        AnomalousOhmEvaluation root_solution = scan_left_solution;
        if (bisect_root(scan_left, scan_right, scan_left_residual,
                        scan_right_residual, &root, &root_solution)) {
          consider_root(root, root_solution);
        }
      }
      scan_left = scan_right;
      scan_left_solution = scan_right_solution;
      scan_left_residual = scan_right_residual;
    }
    consider_root(eta_hi, hi);
    if (stable_found) {
      eta_solution = stable_eta;
      solution = stable_solution;
      root_found = true;
    } else if (any_found) {
      eta_solution = any_eta;
      solution = any_solution;
      root_found = true;
    }
  }

  const Real final_residual = eta_solution - solution.eta_model;
  if (diagnostics != nullptr) {
    diagnostics->eta_solution = eta_solution;
    diagnostics->final_residual = final_residual;
  }
  const Real eta_scale = std::max(
      std::abs(eta_base) + std::abs(eta_anom),
      static_cast<Real>(TINY_NUMBER));
  *normalized_root_residual = std::abs(final_residual) / eta_scale;
  const bool valid_solution = root_found && std::isfinite(eta_solution)
      && std::isfinite(final_residual) && std::isfinite(solution.e1)
      && std::isfinite(solution.e2) && std::isfinite(solution.e3)
      && std::isfinite(solution.trigger_alpha)
      && std::isfinite(solution.trigger_smooth)
      && std::abs(final_residual) <= eta_tolerance;
  if (!valid_solution) {
    if (diagnostics != nullptr) diagnostics->failure_reason = root_found ? 3 : 2;
    const Real invalid = std::numeric_limits<Real>::quiet_NaN();
    *e1 = invalid;
    *e2 = invalid;
    *e3 = invalid;
    *trigger_alpha = invalid;
    *trigger_smooth = invalid;
    *normalized_root_residual = invalid;
    return invalid;
  }

  *e1 = solution.e1;
  *e2 = solution.e2;
  *e3 = solution.e3;
  *trigger_alpha = solution.trigger_alpha;
  *trigger_smooth = solution.trigger_smooth;
  return eta_solution;
}


}  // namespace

void FieldDiffusion::ComputeElectricExplicitRHS(const AthenaArray<Real> &ecc_state,
                                                AthenaArray<Real> &rhs_out) {
  if (!field_diffusion_defined) return;
  MeshBlock *pmb = pmy_block;
  Field *pf = pmb->pfield;
  Coordinates *pco = pmb->pcoord;
  const AthenaArray<Real> &bcc = pf->bcc;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;
  AthenaArray<Real> &x1area = face_area_;
  AthenaArray<Real> &x2area = face_area_;
  AthenaArray<Real> &x2area_p1 = face_area_p1_;
  AthenaArray<Real> &x3area = face_area_;
  AthenaArray<Real> &x3area_p1 = face_area_p1_;
  AthenaArray<Real> &vol = cell_volume_;
  rhs_out.ZeroClear();

  const bool flat_metric = UseFlatMetricShortcut();
  const bool use_maxwell_upwind = FullResistiveGRMHDEnabled()
      && electric_maxwell_upwind;
  const int nface1 = iu - il + 2;
  const int ncell1 = iu - il + 1;
  // Store face-integrated fluxes immediately. The coordinate area arrays are
  // shared scratch storage, so retaining flux densities and applying all three
  // areas after the directional loops would use the last-loaded area for every
  // direction. In particular, a nonzero x3 area would then multiply the
  // coordinate-singular x2 flux on a polar axis.
  std::vector<Real> f1(3 * nface1, 0.0);
  std::vector<Real> f2_lo(3 * ncell1, 0.0);
  std::vector<Real> f2_hi(3 * ncell1, 0.0);
  std::vector<Real> f3_lo(3 * ncell1, 0.0);
  std::vector<Real> f3_hi(3 * ncell1, 0.0);
  const int stride_face = nface1;
  const int stride_cell = ncell1;

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      if (flat_metric) {
        LoadFlatCellVolume(pco, k, j, il, iu, vol);
      } else {
        pco->CellVolume(k, j, il, iu, vol);
      }

      if (flat_metric) {
        LoadFlatFaceArea(pco, X1DIR, k, j, il, iu + 1, x1area);
#if GENERAL_RELATIVITY
        LoadFlatMetric(il, iu + 1, g_, gi_);
#endif
      } else {
        pco->Face1Area(k, j, il, iu + 1, x1area);
#if GENERAL_RELATIVITY
        pco->Face1Metric(k, j, il, iu + 1, g_, gi_);
#endif
      }
      for (int iface = il; iface <= iu + 1; ++iface) {
        Real flux_face[3];
        ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, X1DIR,
                                   k, j, iface, use_maxwell_upwind,
                                   electric_maxwell_reconstruct, flux_face);
        for (int comp = 0; comp < 3; ++comp) {
          f1[comp * stride_face + (iface - il)] =
              x1area(iface) * flux_face[comp];
        }
      }

      if (pmb->block_size.nx2 > 1) {
        if (flat_metric) {
          LoadFlatFaceArea(pco, X2DIR, k, j, il, iu, x2area);
          LoadFlatFaceArea(pco, X2DIR, k, j + 1, il, iu, x2area_p1);
#if GENERAL_RELATIVITY
          LoadFlatMetric(il, iu, g_, gi_);
#endif
        } else {
          pco->Face2Area(k, j, il, iu, x2area);
          pco->Face2Area(k, j + 1, il, iu, x2area_p1);
#if GENERAL_RELATIVITY
          pco->Face2Metric(k, j, il, iu, g_, gi_);
#endif
        }
        for (int i = il; i <= iu; ++i) {
          Real flux_face[3];
          ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, X2DIR,
                                     k, j, i, use_maxwell_upwind,
                                     electric_maxwell_reconstruct, flux_face);
          for (int comp = 0; comp < 3; ++comp) {
            f2_lo[comp * stride_cell + (i - il)] =
                x2area(i) * flux_face[comp];
          }
        }
#if GENERAL_RELATIVITY
        if (flat_metric) {
          LoadFlatMetric(il, iu, g_, gi_);
        } else {
          pco->Face2Metric(k, j + 1, il, iu, g_, gi_);
        }
#endif
        for (int i = il; i <= iu; ++i) {
          Real flux_face[3];
          ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, X2DIR,
                                     k, j + 1, i, use_maxwell_upwind,
                                     electric_maxwell_reconstruct, flux_face);
          for (int comp = 0; comp < 3; ++comp) {
            f2_hi[comp * stride_cell + (i - il)] =
                x2area_p1(i) * flux_face[comp];
          }
        }
      }

      if (pmb->block_size.nx3 > 1) {
        if (flat_metric) {
          LoadFlatFaceArea(pco, X3DIR, k, j, il, iu, x3area);
          LoadFlatFaceArea(pco, X3DIR, k + 1, j, il, iu, x3area_p1);
#if GENERAL_RELATIVITY
          LoadFlatMetric(il, iu, g_, gi_);
#endif
        } else {
          pco->Face3Area(k, j, il, iu, x3area);
          pco->Face3Area(k + 1, j, il, iu, x3area_p1);
#if GENERAL_RELATIVITY
          pco->Face3Metric(k, j, il, iu, g_, gi_);
#endif
        }
        for (int i = il; i <= iu; ++i) {
          Real flux_face[3];
          ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, X3DIR,
                                     k, j, i, use_maxwell_upwind,
                                     electric_maxwell_reconstruct, flux_face);
          for (int comp = 0; comp < 3; ++comp) {
            f3_lo[comp * stride_cell + (i - il)] =
                x3area(i) * flux_face[comp];
          }
        }
#if GENERAL_RELATIVITY
        if (flat_metric) {
          LoadFlatMetric(il, iu, g_, gi_);
        } else {
          pco->Face3Metric(k + 1, j, il, iu, g_, gi_);
        }
#endif
        for (int i = il; i <= iu; ++i) {
          Real flux_face[3];
          ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, X3DIR,
                                     k + 1, j, i, use_maxwell_upwind,
                                     electric_maxwell_reconstruct, flux_face);
          for (int comp = 0; comp < 3; ++comp) {
            f3_hi[comp * stride_cell + (i - il)] =
                x3area_p1(i) * flux_face[comp];
          }
        }
      }

      for (int i = il; i <= iu; ++i) {
        for (int comp = 0; comp < 3; ++comp) {
          Real dflx = f1[comp * stride_face + (i + 1 - il)]
                    - f1[comp * stride_face + (i - il)];
          if (pmb->block_size.nx2 > 1) {
            dflx += f2_hi[comp * stride_cell + (i - il)]
                  - f2_lo[comp * stride_cell + (i - il)];
          }
          if (pmb->block_size.nx3 > 1) {
            dflx += f3_hi[comp * stride_cell + (i - il)]
                  - f3_lo[comp * stride_cell + (i - il)];
          }
          rhs_out(comp + IB1, k, j, i) = -dflx / vol(i);
        }
      }
    }
  }

  if (!FullResistiveGRMHDEnabled()) return;

  // Charge conservation uses the homogeneous Ampere RHS as a conservative
  // divergence-of-curl correction.  At a face normal to x^i it needs R_E^i
  // in the adjacent first ghost cell.  F_E^{ii}=0 identically, so that ghost
  // value contains only transverse derivatives and can be evaluated from the
  // existing two-layer E/B ghost stencil without enlarging the Ohm closure.
  auto face_flux_component = [&](const int comp, const int dir,
                                 const int k, const int j, const int i) {
#if GENERAL_RELATIVITY
    if (flat_metric) {
      LoadFlatMetric(i, i, g_, gi_);
    } else if (dir == X1DIR) {
      pco->Face1Metric(k, j, i, i, g_, gi_);
    } else if (dir == X2DIR) {
      pco->Face2Metric(k, j, i, i, g_, gi_);
    } else {
      pco->Face3Metric(k, j, i, i, g_, gi_);
    }
#endif
    Real flux[3];
    ComputeAmpereNumericalFlux(ecc_state, pf, bcc, g_, gi_, dir, k, j, i,
                               use_maxwell_upwind, electric_maxwell_reconstruct,
                               flux);
    return flux[comp];
  };
  auto face_area = [&](const int dir, const int k, const int j, const int i) {
    if (!flat_metric) {
      if (dir == X1DIR) return pco->GetFace1Area(k, j, i);
      if (dir == X2DIR) return pco->GetFace2Area(k, j, i);
      return pco->GetFace3Area(k, j, i);
    }
    if (dir == X1DIR) return pco->dx2f(j) * pco->dx3f(k);
    if (dir == X2DIR) return pco->dx1f(i) * pco->dx3f(k);
    return pco->dx1f(i) * pco->dx2f(j);
  };
  auto cell_volume = [&](const int k, const int j, const int i) {
    if (!flat_metric) return pco->GetCellVolume(k, j, i);
    return pco->dx1f(i) * pco->dx2f(j) * pco->dx3f(k);
  };
  auto transverse_rhs = [&](const int comp, const int k, const int j,
                            const int i) {
    Real dflx = 0.0;
    if (comp != X1DIR) {
      dflx += face_area(X1DIR, k, j, i + 1)
            * face_flux_component(comp, X1DIR, k, j, i + 1)
            - face_area(X1DIR, k, j, i)
            * face_flux_component(comp, X1DIR, k, j, i);
    }
    if (pmb->block_size.nx2 > 1 && comp != X2DIR) {
      dflx += face_area(X2DIR, k, j + 1, i)
            * face_flux_component(comp, X2DIR, k, j + 1, i)
            - face_area(X2DIR, k, j, i)
            * face_flux_component(comp, X2DIR, k, j, i);
    }
    if (pmb->block_size.nx3 > 1 && comp != X3DIR) {
      dflx += face_area(X3DIR, k + 1, j, i)
            * face_flux_component(comp, X3DIR, k + 1, j, i)
            - face_area(X3DIR, k, j, i)
            * face_flux_component(comp, X3DIR, k, j, i);
    }
    return -dflx / std::max(cell_volume(k, j, i),
                             static_cast<Real>(TINY_NUMBER));
  };

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      rhs_out(IB1, k, j, il - 1) = transverse_rhs(X1DIR, k, j, il - 1);
      rhs_out(IB1, k, j, iu + 1) = transverse_rhs(X1DIR, k, j, iu + 1);
    }
  }
  if (pmb->block_size.nx2 > 1) {
    for (int k = kl; k <= ku; ++k) {
      for (int i = il; i <= iu; ++i) {
        rhs_out(IB2, k, jl - 1, i) = transverse_rhs(X2DIR, k, jl - 1, i);
        rhs_out(IB2, k, ju + 1, i) = transverse_rhs(X2DIR, k, ju + 1, i);
      }
    }
  }
  if (pmb->block_size.nx3 > 1) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        rhs_out(IB3, kl - 1, j, i) = transverse_rhs(X3DIR, kl - 1, j, i);
        rhs_out(IB3, ku + 1, j, i) = transverse_rhs(X3DIR, ku + 1, j, i);
      }
    }
  }
}

void FieldDiffusion::CacheIMEXCouplingInput(
    const AthenaArray<Real> &stage_cons, const AthenaArray<Real> &ecc_state) {
  if (!FullResistiveGRMHDEnabled()) return;
  const Real effective_eta_anom = AnomalousCoefficient();
  MeshBlock *pmb = pmy_block;
  const bool solve_eta = strict_resistive_grmhd
      && electric_stage_index_ <= 3
      && electric_stage_implicit_weight_ * pmb->pmy_mesh->dt
          > static_cast<Real>(TINY_NUMBER)
      && effective_eta_anom > static_cast<Real>(0.0)
      && eta_anom_use_stage_conduction_current;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
#pragma omp simd
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        for (int n = 0; n < NHYDRO; ++n) {
          electric_coupling_cons_before_(n, k, j, i) = stage_cons(n, k, j, i);
        }
        for (int n = 0; n < 3; ++n) {
          electric_coupling_input_(n, k, j, i) = ecc_state(IB1 + n, k, j, i);
        }
        if (solve_eta) {
          const Real local_eta_anom = AnomalousCoefficient(i);
          electric_coupling_input_(3, k, j, i) = std::min(
              std::max((electric_coupling_eta_trial_(k, j, i) - eta_ohm)
                           / local_eta_anom,
                       static_cast<Real>(0.0)),
              static_cast<Real>(1.0));
        }
      }
    }
  }
}

int FieldDiffusion::InvalidateIMEXCouplingAfterConservedRepair(
    const AthenaArray<Real> &stage_cons,
    const AthenaArray<Real> &mapped_prim) {
  if (!FullResistiveGRMHDEnabled()) return 0;
  MeshBlock *pmb = pmy_block;
  const Real epsilon = std::numeric_limits<Real>::epsilon();
  // C2P itself resolves the nested algebraic state only to
  // electric_recovery_tol. Treating smaller roundoff-level CONS adjustments as
  // a different nonlinear system discards every Jacobian secant in atmosphere
  // cells and prevents convergence. Physical floor/admissibility projections
  // are much larger and still invalidate all cached states.
  const Real repair_tolerance = std::max(
      static_cast<Real>(64.0) * epsilon, electric_recovery_tol);
  int repaired_cells = 0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        if (!UseElectricHydroClosureCell(
                pmb->pfield->bcc, k, j, i,
                mapped_prim(IDN, k, j, i), mapped_prim(IPR, k, j, i))) {
          continue;
        }
        bool repaired = false;
        for (int n = 0; n < NHYDRO; ++n) {
          const Real before = electric_coupling_cons_before_(n, k, j, i);
          const Real after = stage_cons(n, k, j, i);
          if (!std::isfinite(before) || !std::isfinite(after)) {
            repaired = true;
            continue;
          }
          const Real scale = std::max(
              static_cast<Real>(1.0), std::max(std::abs(before), std::abs(after)));
          const Real relative_repair = std::abs(after - before) / scale;
          repaired = repaired || relative_repair > repair_tolerance;
        }
        if (!repaired) continue;
        if (!strict_resistive_grmhd) {
          // Historical paths retain the projected scratch state, so their
          // nonlinear equation really changed and all secants are obsolete.
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_best_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          electric_coupling_trust_radius_(k, j, i) = 0.0;
        }
        // Strict tableau solves restore the immutable stage conserved state on
        // the next evaluation. Their current trial is inadmissible, but a best
        // point and Jacobian built from earlier admissibility-preserving trials
        // remain properties of the same unchanged equation.
        ++repaired_cells;
      }
    }
  }
  return repaired_cells;
}

void FieldDiffusion::AcceptIMEXCouplingInputState(
    AthenaArray<Real> &ecc_state, AthenaArray<Real> &ecc_fl_div) {
  if (!FullResistiveGRMHDEnabled()) return;
  const Real effective_eta_anom = AnomalousCoefficient();
  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  const Real implicit_dt = electric_stage_implicit_weight_ * pmb->pmy_mesh->dt;
  const bool solve_eta = strict_resistive_grmhd
      && electric_stage_index_ <= 3
      && implicit_dt > static_cast<Real>(TINY_NUMBER)
      && effective_eta_anom > static_cast<Real>(0.0)
      && eta_anom_use_stage_conduction_current;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
      } else {
        pco->CellMetric(k, j, pmb->is, pmb->ie, g_, gi_);
      }
#else
      LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
#endif
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real effective_eta_anom = AnomalousCoefficient(i);
        const Real accepted1 = electric_coupling_input_(IB1, k, j, i);
        const Real accepted2 = electric_coupling_input_(IB2, k, j, i);
        const Real accepted3 = electric_coupling_input_(IB3, k, j, i);
        ecc_state(IB1, k, j, i) = accepted1;
        ecc_state(IB2, k, j, i) = accepted2;
        ecc_state(IB3, k, j, i) = accepted3;
        if (solve_eta) {
          // UpdateElectricField stores eta_model evaluated from this accepted
          // E and primitive trial.
          const Real accepted_eta = electric_coupling_eta_trial_(k, j, i);
          electric_coupling_eta_trial_(k, j, i) = accepted_eta;
          etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = accepted_eta;
        }
        // The full tableau updates charge from the actual stage E increment;
        // this scratch derivative is only used by the legacy low-storage path.
        ecc_fl_div(IB1, k, j, i) = 0.0;
        ecc_fl_div(IB2, k, j, i) = 0.0;
        ecc_fl_div(IB3, k, j, i) = 0.0;

        if (electric_stage_index_ > 3
            || implicit_dt <= static_cast<Real>(TINY_NUMBER)) continue;
        const Real gs1 = (accepted1 - electric_ssp2_base_(IB1, k, j, i))
            / implicit_dt;
        const Real gs2 = (accepted2 - electric_ssp2_base_(IB2, k, j, i))
            / implicit_dt;
        const Real gs3 = (accepted3 - electric_ssp2_base_(IB3, k, j, i))
            / implicit_dt;
        if (electric_stage_index_ == 1) {
          electric_ssp2_stiff_first_(IB1, k, j, i) = gs1;
          electric_ssp2_stiff_first_(IB2, k, j, i) = gs2;
          electric_ssp2_stiff_first_(IB3, k, j, i) = gs3;
        } else if (electric_stage_index_ == 2) {
          electric_ssp2_stiff_second_(IB1, k, j, i) = gs1;
          electric_ssp2_stiff_second_(IB2, k, j, i) = gs2;
          electric_ssp2_stiff_second_(IB3, k, j, i) = gs3;
        }
        const Real uu1 = electric_stage_u_prev_(IB1, k, j, i);
        const Real uu2 = electric_stage_u_prev_(IB2, k, j, i);
        const Real uu3 = electric_stage_u_prev_(IB3, k, j, i);
        const Real gamma = SpatialGamma(g_, i, uu1, uu2, uu3);
        const Real v1 = uu1 / gamma;
        const Real v2 = uu2 / gamma;
        const Real v3 = uu3 / gamma;
        const Real jc1 = -gs1;
        const Real jc2 = -gs2;
        const Real jc3 = -gs3;
        Real jp1 = 0.0;
        Real jp2 = 0.0;
        Real jp3 = 0.0;
        const Real jc_sq = ConductionCurrentInvariant(
            g_, i, gamma, v1, v2, v3, jc1, jc2, jc3,
            &jp1, &jp2, &jp3);
        const bool finite_current = std::isfinite(jp1) && std::isfinite(jp2)
            && std::isfinite(jp3) && std::isfinite(jc_sq);
        if (strict_resistive_grmhd && !finite_current) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FieldDiffusion::AcceptIMEXCouplingInputState"
              << std::endl
              << "Accepted "
              << (ElectricARS222IMEXEnabled() ? "ARS(2,2,2)" : "SSP2(3,3,2)")
              << " state produced a non-finite conduction "
              << "current in MeshBlock gid=" << pmb->gid << " at stage="
              << electric_stage_index_ << ", (k,j,i)=(" << k << "," << j
              << "," << i << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
        jcon_cc(IB1, k, j, i) = finite_current ? jp1 : 0.0;
        jcon_cc(IB2, k, j, i) = finite_current ? jp2 : 0.0;
        jcon_cc(IB3, k, j, i) = finite_current ? jp3 : 0.0;
        jcon_sq_cc(k, j, i) = finite_current
            ? std::max(jc_sq, static_cast<Real>(0.0)) : 0.0;
        if (solve_eta && finite_current) {
#if GENERAL_RELATIVITY
          const Real alpha = std::sqrt(-1.0 / gi_(I00, i));
#else
          const Real alpha = 1.0;
#endif
          const Real bsq = electric_geometry::ComputeComovingMagneticInvariant(
              g_(I11, i), g_(I12, i), g_(I13, i), g_(I22, i), g_(I23, i),
              g_(I33, i), alpha, gamma, v1, v2, v3,
              accepted1, accepted2, accepted3,
              pmb->pfield->bcc(IB1, k, j, i),
              pmb->pfield->bcc(IB2, k, j, i),
              pmb->pfield->bcc(IB3, k, j, i));
          const Real fluid_enthalpy_density = eta_anom_use_total_inertia
              ? electric_stage_wgas_prev_(k, j, i)
              : static_cast<Real>(0.0);
          const Real rest_mass_density = eta_anom_rho_crit > static_cast<Real>(0.0)
              ? electric_stage_rho_prev_(k, j, i) : static_cast<Real>(0.0);
          const Real gas_pressure = eta_anom_pgas_crit > static_cast<Real>(0.0)
              ? electric_stage_pgas_prev_(k, j, i) : static_cast<Real>(0.0);
          const AnomalousEtaEvaluation closure = EvaluateAnomalousEtaClosure(
              jc_sq, bsq, fluid_enthalpy_density, rest_mass_density, gas_pressure,
              eta_anom_use_total_inertia, eta_ohm, effective_eta_anom,
              eta_alpha_crit, eta_alpha_width,
              eta_anom_rho_crit, eta_anom_rho_width,
              eta_anom_pgas_crit, eta_anom_pgas_width,
              eta_anom_use_compact_environment_gate);
          const Real trigger_alpha = closure.trigger_alpha;
          const Real trigger_smooth = closure.trigger_smooth;
          const Real eta_model = closure.eta_model;
          const Real accepted_eta =
              electric_coupling_eta_trial_(k, j, i);
          const Real accepted_eta_residual = std::abs(eta_model - accepted_eta)
              / std::max(eta_ohm + effective_eta_anom,
                         static_cast<Real>(TINY_NUMBER));
          electric_stage_eta_prev_(k, j, i) = accepted_eta_residual;
          if (strict_resistive_grmhd
              && (!std::isfinite(accepted_eta_residual)
                  || accepted_eta_residual > electric_imex_coupling_tol)) {
            std::stringstream msg;
            msg << "### FATAL ERROR in FieldDiffusion::"
                   "AcceptIMEXCouplingInputState" << std::endl
                << "The accepted anomalous resistivity does not satisfy its "
                   "same-state constitutive equation in MeshBlock gid="
                << pmb->gid << " at stage=" << electric_stage_index_
                << ", (k,j,i)=(" << k << "," << j << "," << i << ")."
                << std::endl << std::setprecision(17)
                << "eta=" << accepted_eta << ", eta_model=" << eta_model
                << ", normalized_residual=" << accepted_eta_residual
                << ", tolerance=" << electric_imex_coupling_tol << "."
                << std::endl;
            ATHENA_ERROR(msg);
          }
          eta_trigger_alpha_cc(k, j, i) = trigger_alpha;
          eta_trigger_smooth_cc(k, j, i) = trigger_smooth;
          eta_cap_ratio_cc(k, j, i) = 1.0;
        }
      }
    }
  }
  stage_conduction_current_initialized_ = true;
}

void FieldDiffusion::RecordAcceptedEMExchange(const AthenaArray<Real> &ecc_state) {
  MeshBlock *pmb = pmy_block;
  if (!pmb->phydro->conservation_audit.em_exchange_enabled) return;
  const AthenaArray<Real> &stiff = electric_stage_index_ == 1
      ? electric_ssp2_stiff_first_ : electric_ssp2_stiff_second_;
  const Real gamma_ars = 1.0-1.0/std::sqrt(2.0);
  const Real delta_ars = 1.0-1.0/(2.0*gamma_ars);
  const Real explicit_weight = pmb->pmy_mesh->dt
      *(electric_stage_index_ == 1 ? delta_ars : 1.0-delta_ars);
  const Real stiff_weight = pmb->pmy_mesh->dt
      *(electric_stage_index_ == 1 ? 1.0-gamma_ars : gamma_ars);
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      pmb->pcoord->CellMetric(k, j, pmb->is, pmb->ie, g_, gi_);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real lapse = std::sqrt(-1.0/gi_(I00, i));
        const Real spatial[3][3] = {
            {g_(I11, i), g_(I12, i), g_(I13, i)},
            {g_(I12, i), g_(I22, i), g_(I23, i)},
            {g_(I13, i), g_(I23, i), g_(I33, i)}};
        const Real shift[3] = {lapse*lapse*gi_(I01, i),
                              lapse*lapse*gi_(I02, i), lapse*lapse*gi_(I03, i)};
        const Real gamma = SpatialGamma(g_, i, electric_stage_u_prev_(IB1, k, j, i),
            electric_stage_u_prev_(IB2, k, j, i), electric_stage_u_prev_(IB3, k, j, i));
        Real electric[3], magnetic[3], velocity[3], conduction[3];
        for (int n = 0; n < 3; ++n) {
          electric[n] = lapse*ecc_state(IB1+n, k, j, i);
          magnetic[n] = lapse*pmb->pfield->bcc(IB1+n, k, j, i);
          velocity[n] = electric_stage_u_prev_(IB1+n, k, j, i)/gamma;
          conduction[n] = -stiff(IB1+n, k, j, i);
        }
        const auto work = em_exchange_geometry::KillingWork(
            spatial, lapse, shift, electric, magnetic, velocity, conduction,
            rhoe_cc(k, j, i));
        pmb->phydro->conservation_audit.RecordEMExchange(
            k, j, i, electric_stage_index_, work[0], work[1]);
        Real explicit_delta[3], charge_delta[3], stiff_delta[3], cleaning_delta[3];
        for (int n = 0; n < 3; ++n) {
          const Real rhs = electric_stage_index_ == 1
              ? electric_ssp2_rhs_first_(IB1+n, k, j, i)
              : electric_stage_rhs_curr_(IB1+n, k, j, i)
                  +electric_stage_src_curr_(IB1+n, k, j, i)
                  +electric_clean_fl_div_(IB1+n, k, j, i);
          explicit_delta[n] = explicit_weight*rhs;
          charge_delta[n] = explicit_weight*electric_stage_src_curr_(IB1+n, k, j, i);
          stiff_delta[n] = stiff_weight*stiff(IB1+n, k, j, i);
          cleaning_delta[n] = explicit_weight*electric_clean_fl_div_(IB1+n, k, j, i);
        }
        pmb->phydro->conservation_audit.RecordEMIncrement(
            k, j, i, explicit_delta, charge_delta, stiff_delta, cleaning_delta);
      }
    }
  }
}

int FieldDiffusion::ApplyIMEXCouplingQuasiNewton(
    AthenaArray<Real> &mapped_prim, AthenaArray<Real> &ecc_state,
    Real coupling_tolerance, int coupling_iteration) {
  if (!FullResistiveGRMHDEnabled()) return 0;

  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  const Real tolerance = strict_resistive_grmhd
      ? coupling_tolerance
      : std::max(coupling_tolerance, static_cast<Real>(1.0e-12));
  const Real epsilon = std::numeric_limits<Real>::epsilon();
  const Real line_search_min_scale = static_cast<Real>(1.0 / 4096.0);
  // A slowly contracting Broyden tail can consume the full block-wide update
  // budget even though a fresh local Jacobian gives a Newton direction. Treat
  // less than five percent merit reduction as insufficient progress. This only
  // changes globalization; every candidate still solves and is accepted with
  // the unchanged strict Maxwell-Ohm residual.
  const Real broyden_min_relative_progress = static_cast<Real>(0.05);
  // A contractive iteration can remain on the wrong side of an anomalous-eta
  // fold while reducing its merit at every step. Continue the constitutive law
  // before the block-wide iteration budget is consumed.
  const int constitutive_homotopy_iteration = 32;
  int quasinewton_cells = 0;

  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
      } else {
        pco->CellMetric(k, j, pmb->is, pmb->ie, g_, gi_);
      }
#else
      LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
#endif
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real effective_eta_anom = AnomalousCoefficient(i);
        if (!UseElectricHydroClosureCell(
                pmb->pfield->bcc, k, j, i,
                mapped_prim(IDN, k, j, i), mapped_prim(IPR, k, j, i))) {
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_best_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          electric_coupling_trust_radius_(k, j, i) = 0.0;
          continue;
        }

        const bool use_orthonormal = strict_resistive_grmhd;
        CouplingOrthonormalMap coupling_map;
        if (use_orthonormal
            && !BuildCouplingOrthonormalMap(g_, i, &coupling_map)) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FieldDiffusion::ApplyIMEXCouplingQuasiNewton"
              << std::endl
              << "The spatial metric is not positive definite in MeshBlock gid="
              << pmb->gid << " at (k,j,i)=(" << k << "," << j << "," << i
              << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
        // The compact gate has an exact zero-support branch. Its DIRK equation
        // is the ordinary fixed-eta system; UpdateElectricField still evaluates
        // the full trigger at every trial and re-enters the coupled path if the
        // branch changes.
        const bool exact_inactive_trigger_branch =
            eta_anom_use_compact_environment_gate
            && eta_trigger_smooth_cc(k, j, i) == static_cast<Real>(0.0)
            && etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) == eta_ohm
            && electric_stage_eta_reference_(k, j, i) == eta_ohm;
        const bool coupled_eta_system = strict_resistive_grmhd
            && electric_stage_index_ <= 3
            && electric_stage_implicit_weight_ * pmb->pmy_mesh->dt
                > static_cast<Real>(TINY_NUMBER)
            && effective_eta_anom > static_cast<Real>(0.0)
            && eta_anom_use_stage_conduction_current
            && !exact_inactive_trigger_branch;
        const Real coupling_eta_mode =
            electric_coupling_eta_simultaneous_(k, j, i);
        const bool solve_eta = coupled_eta_system
            && coupling_eta_mode > static_cast<Real>(0.5);
        const bool reduced_eta_system = coupled_eta_system && !solve_eta;
        const bool constitutive_homotopy_active = reduced_eta_system
            && CouplingConstitutiveHomotopyActive(coupling_eta_mode);
        const int variable_count = solve_eta ? 4 : 3;
        const Real eta_range = coupled_eta_system ? effective_eta_anom : 0.0;
        // Historical three-variable paths limit the inverse-Jacobian
        // amplification relative to the residual. The strict reduced system is
        // instead bounded in its dimensionless state space below: enforcing
        // |dx|<=|F| would destroy Newton convergence whenever |J^-1|>1.
        const Real maximum_step_ratio = static_cast<Real>(4.0);
        Real input_coordinate[3], mapped_coordinate[3];
        Real input_e[4] = {}, mapped_e[4] = {}, residual[4] = {};
        Real electric_residual_max = 0.0;
        Real electric_state_scale = 1.0;
        for (int n = 0; n < 3; ++n) {
          input_coordinate[n] = electric_coupling_input_(n, k, j, i);
          mapped_coordinate[n] = ecc_state(IB1 + n, k, j, i);
        }
        if (use_orthonormal) {
          ContravariantToCouplingOrthonormal(
              coupling_map, input_coordinate, input_e);
          ContravariantToCouplingOrthonormal(
              coupling_map, mapped_coordinate, mapped_e);
        } else {
          for (int n = 0; n < 3; ++n) {
            input_e[n] = input_coordinate[n];
            mapped_e[n] = mapped_coordinate[n];
          }
        }
        Real base_coordinate[3] = {}, target_coordinate[3] = {};
        Real magnetic_coordinate[3] = {};
        Real base_scale[4] = {}, target_scale[4] = {}, magnetic_scale[4] = {};
        Real probe_physical_scale[4] = {};
        Real solver_scale[4] = {
            static_cast<Real>(1.0), static_cast<Real>(1.0),
            static_cast<Real>(1.0), static_cast<Real>(1.0)};
        Real solver_offset[4] = {};
        for (int n = 0; n < 3; ++n) {
          base_coordinate[n] = electric_ssp2_base_(IB1 + n, k, j, i);
          target_coordinate[n] = etarget_cc_(IB1 + n, k, j, i);
          magnetic_coordinate[n] = pmb->pfield->bcc(IB1 + n, k, j, i);
        }
        if (use_orthonormal) {
          ContravariantToCouplingOrthonormal(
              coupling_map, base_coordinate, base_scale);
          ContravariantToCouplingOrthonormal(
              coupling_map, target_coordinate, target_scale);
          ContravariantToCouplingOrthonormal(
              coupling_map, magnetic_coordinate, magnetic_scale);
        } else {
          for (int n = 0; n < 3; ++n) {
            base_scale[n] = base_coordinate[n];
            target_scale[n] = target_coordinate[n];
            magnetic_scale[n] = magnetic_coordinate[n];
          }
        }
        Real magnetic_norm_sq = 0.0;
        for (int n = 0; n < 3; ++n) {
          magnetic_norm_sq += SQR(magnetic_scale[n]);
        }
        const Real magnetic_norm = std::sqrt(magnetic_norm_sq);
        for (int n = 0; n < 3; ++n) {
          probe_physical_scale[n] = std::max(
              magnetic_norm,
              std::max(std::abs(base_scale[n]),
                       std::abs(target_scale[n])));
        }
        probe_physical_scale[3] = 1.0;
        if (coupled_eta_system) {
          // J_perp scales with (E-E_base)/dt. Use that affine current coordinate
          // so finite differences resolve the anomalous trigger instead of the
          // much larger absolute electric field. B, E_base, dt, and the density
          // normalization are fixed during this DIRK stage.
          const Real current_normalization = std::max(
              magnetic_norm,
              std::sqrt(std::max(eta_anom_rho_crit,
                                 static_cast<Real>(0.0))));
          const Real electric_solver_scale = std::max(
              electric_stage_implicit_weight_ * pmb->pmy_mesh->dt
                  * current_normalization,
              std::max(tolerance * tolerance,
                       std::numeric_limits<Real>::min()));
          for (int n = 0; n < 3; ++n) {
            solver_scale[n] = electric_solver_scale;
            solver_offset[n] = base_scale[n];
            input_e[n] = (input_e[n] - solver_offset[n]) / electric_solver_scale;
            mapped_e[n] = (mapped_e[n] - solver_offset[n]) / electric_solver_scale;
          }
        }
        if (solve_eta) {
          input_e[3] = electric_coupling_input_(3, k, j, i);
          mapped_e[3] = std::min(
              std::max((etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i)
                            - eta_ohm) / eta_range,
                       static_cast<Real>(0.0)),
              static_cast<Real>(1.0));
        }
        Real probe_solver_scale[4] = {
            probe_physical_scale[0], probe_physical_scale[1],
            probe_physical_scale[2], static_cast<Real>(1.0)};
        if (coupled_eta_system) {
          for (int n = 0; n < 3; ++n) {
            probe_solver_scale[n] = 1.0;
          }
        }
        auto jacobian_probe_step = [&](int component) {
          if (solve_eta && component == 3) {
            return CouplingBoundedScalarProbeStep(
                electric_coupling_best_state_(component, k, j, i));
          }
          return CouplingJacobianProbeStep(
              electric_coupling_best_state_(component, k, j, i),
              probe_solver_scale[component], electric_recovery_tol);
        };
        if (coupled_eta_system) {
          electric_residual_max = StrictElectricFixedPointResidual(
              g_, i, input_coordinate, mapped_coordinate, &electric_state_scale);
          for (int n = 0; n < 3; ++n) {
            // Form the residual in the selected solver coordinates. Its zero
            // is E_map-E=0; stage acceptance uses the physical electric norm.
            residual[n] = mapped_e[n] - input_e[n];
          }
          if (solve_eta) {
            // Row-scale eta by the inverse conversion from the affine current
            // coordinate to the physical electric merit. This leaves the root
            // unchanged and makes the four-dimensional Newton model minimize the
            // same relative E and eta residuals used by stage acceptance.
            residual[3] = (mapped_e[3] - input_e[3])
                * electric_state_scale / solver_scale[0];
          }
        } else {
          for (int n = 0; n < variable_count; ++n) {
            residual[n] = mapped_e[n] - input_e[n];
            const Real e_component_scale = std::max(
                static_cast<Real>(1.0),
                std::max(std::abs(input_e[n]), std::abs(mapped_e[n])));
            electric_residual_max = std::max(
                electric_residual_max,
                std::abs(residual[n]) / e_component_scale);
          }
        }

        const Real residual_norm_sq = CouplingVectorNormSq(
            g_, i, use_orthonormal, residual, variable_count);
        if (use_orthonormal && !coupled_eta_system) {
          electric_residual_max = StrictElectricFixedPointResidual(
              g_, i, input_coordinate, mapped_coordinate);
        }
        // The nonlinear unknown is E. Primitive variables are fully recovered
        // from the fixed conserved stage for each E trial, so line search must
        // minimize the E fixed-point residual rather than an iteration-history
        // difference in the primitive seed. The outer stage accepts the E
        // fixed-point and same-state eta-model residuals. C2P and the local Ohm
        // projector enforce their equations during every map evaluation;
        // velocity and current changes remain conditioning diagnostics.
        // The strict path uses an orthonormal spatial basis and the same
        // scale-free physical norm as the outer Maxwell-Ohm convergence test.
        // This keeps globalization and acceptance identical while avoiding the
        // coordinate singularity of contravariant phi components near the axis.
        // Historical non-strict runs retain their component merit and
        // metric-weighted Broyden algebra for compatibility.
        const Real eta_constitutive_residual = coupled_eta_system
            ? electric_stage_eta_prev_(k, j, i) : static_cast<Real>(0.0);
        const Real residual_merit = solve_eta
            ? std::max(electric_residual_max, eta_constitutive_residual)
            : electric_residual_max;
        const bool best_valid = electric_coupling_best_valid_(k, j, i) > 0.5;
        const Real best_residual_merit = electric_coupling_best_norm_(k, j, i);
        const Real stored_trial_scale =
            electric_coupling_trial_scale_(k, j, i);
        bool current_cons_repaired = false;
        const Real cons_repair_tolerance = std::max(
            static_cast<Real>(64.0) * epsilon, electric_recovery_tol);
        for (int n = 0; n < NHYDRO; ++n) {
          const Real before = electric_coupling_cons_before_(n, k, j, i);
          const Real after = electric_stage_cons_tmp_(n, k, j, i);
          const Real scale = std::max(
              static_cast<Real>(1.0), std::max(std::abs(before), std::abs(after)));
          current_cons_repaired = current_cons_repaired
              || !std::isfinite(before) || !std::isfinite(after)
              || std::abs(after - before) / scale > cons_repair_tolerance;
        }
        // A repaired trial with no admissible best point is allowed to provide
        // only a Picard feasibility direction. It cannot become a best point or
        // satisfy the outer convergence test. Subsequent evaluations restore
        // the same fixed conserved state, so this changes the search path but
        // never changes the Maxwell-Ohm equation being solved.

        // A difficult reduced E solve can be poorly conditioned by primitive
        // elimination. Try the joint fluid/E equations once, then subject the
        // candidate to the same native recovery and DIRK acceptance as any trial.
        if (strict_resistive_grmhd && use_orthonormal && coupling_iteration == 128
            && (current_cons_repaired || constitutive_homotopy_active
                || residual_merit > tolerance
                || eta_constitutive_residual > tolerance)) {
          joint_ohm::Problem problem;
          problem.lapse = std::sqrt(-1.0 / gi_(I00, i));
          problem.implicit_dt = electric_stage_implicit_weight_ * pmb->pmy_mesh->dt;
          problem.gamma_ad = pmb->peos->GetGamma();
          problem.density = problem.lapse * electric_coupling_cons_before_(IDN, k, j, i);
          problem.energy = -electric_coupling_cons_before_(IEN, k, j, i);
          Real momentum_cov[3], primitive_u[3];
          joint_ohm::State initial, candidate;
          for (int n = 0; n < 3; ++n) {
            const Real momentum = electric_coupling_cons_before_(IM1 + n, k, j, i);
            problem.energy += SQR(problem.lapse) * gi_(I01 + n, i) * momentum;
            momentum_cov[n] = problem.lapse * momentum;
            problem.magnetic[n] = problem.lapse * magnetic_scale[n];
            problem.base[n] = problem.lapse * base_scale[n];
            initial.electric[n] = problem.lapse
                * (solver_offset[n] + solver_scale[n] * input_e[n]);
            primitive_u[n] = mapped_prim(IVX + n, k, j, i);
          }
          // Covectors transform with the inverse transpose of the Cholesky map.
          problem.momentum[0] = momentum_cov[0] / coupling_map.u11;
          problem.momentum[1] = (momentum_cov[1]
              - coupling_map.u12 * problem.momentum[0]) / coupling_map.u22;
          problem.momentum[2] = (momentum_cov[2]
              - coupling_map.u13 * problem.momentum[0]
              - coupling_map.u23 * problem.momentum[1]) / coupling_map.u33;
          ContravariantToCouplingOrthonormal(coupling_map, primitive_u, initial.u);
          initial.pressure = mapped_prim(IPR, k, j, i);
          problem.eta_base = coupled_eta_system ? eta_ohm
              : etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i);
          problem.eta_anom = coupled_eta_system ? effective_eta_anom : 0.0;
          problem.alpha_crit = eta_alpha_crit;
          problem.alpha_width = eta_alpha_width;
          problem.rho_crit = eta_anom_rho_crit;
          problem.rho_width = eta_anom_rho_width;
          problem.pressure_crit = eta_anom_pgas_crit;
          problem.pressure_width = eta_anom_pgas_width;
          problem.total_inertia = eta_anom_use_total_inertia;
          problem.compact_gate = eta_anom_use_compact_environment_gate;
          const Real joint_tolerance = std::min(
              electric_recovery_tol, static_cast<Real>(0.01) * tolerance);
          bool solved = joint_ohm::Solve(problem, initial, joint_tolerance, &candidate);
          if (!solved && current_cons_repaired
              && initial.pressure <= PressureFloorLocal(i)) {
            const joint_ohm::PressureFloor floor = {
                PressureFloorLocal(i), pmb->peos->GetMinimumBeta()};
            Real energy_lift = 0.0;
            solved = joint_ohm::ProjectPressureFloor(
                problem, floor, joint_tolerance, &candidate, &energy_lift);
            if (solved) {
              // Apply the pressure-floor complementarity branch only after
              // conservative recovery fails at sub-floor pressure. At fixed
              // momentum, normal energy is -T^0_0 + beta^i T^0_i. The native
              // ledger records the lift; mass, momentum and Ohm stay coupled.
              pmb->phydro->u(IEN, k, j, i) -= energy_lift;
            }
          }
          if (solved) {
            Real electric_local[3], electric_coordinate[3];
            for (int n = 0; n < 3; ++n) {
              electric_local[n] = candidate.electric[n] / problem.lapse;
            }
            CouplingOrthonormalToContravariant(
                coupling_map, electric_local, electric_coordinate);
            CouplingOrthonormalToContravariant(coupling_map, candidate.u, primitive_u);
            mapped_prim(IDN, k, j, i) = problem.density
                / std::sqrt(1.0 + joint_ohm::Dot(candidate.u, candidate.u));
            mapped_prim(IPR, k, j, i) = candidate.pressure;
            for (int n = 0; n < 3; ++n) {
              ecc_state(IB1 + n, k, j, i) = electric_coordinate[n];
              mapped_prim(IVX + n, k, j, i) = primitive_u[n];
            }
            electric_coupling_eta_simultaneous_(k, j, i) = 0.0;
            electric_coupling_history_valid_(k, j, i) = 0.0;
            electric_coupling_best_valid_(k, j, i) = 0.0;
            electric_coupling_trial_scale_(k, j, i) = 0.0;
            electric_coupling_trust_radius_(k, j, i) = 0.0;
            for (int n = 0; n < 4; ++n) electric_coupling_best_step_(n, k, j, i) = 0.0;
            ++quasinewton_cells;
            continue;
          }
        }

        auto start_nested_continuation_candidate = [&](bool require_state_change) {
          // Query the live register: the current residual can have been promoted
          // to the first best point below, after the immutable best_valid value
          // for this function call was read.
          if (!coupled_eta_system || constitutive_homotopy_active
              || electric_coupling_best_valid_(k, j, i)
                     <= static_cast<Real>(0.5)) {
            return false;
          }
          // Solve the scalar eta/E subproblem once as a branch-continuation
          // predictor. Every candidate is subsequently checked against the full
          // coupled residual with freshly recovered primitives.
          const Real uu1 = mapped_prim(IVX, k, j, i);
          const Real uu2 = mapped_prim(IVY, k, j, i);
          const Real uu3 = mapped_prim(IVZ, k, j, i);
          const Real gamma = SpatialGamma(g_, i, uu1, uu2, uu3);
          const Real inv_gamma = static_cast<Real>(1.0)
              / std::max(gamma, static_cast<Real>(TINY_NUMBER));
          const Real v1 = uu1 * inv_gamma;
          const Real v2 = uu2 * inv_gamma;
          const Real v3 = uu3 * inv_gamma;
#if GENERAL_RELATIVITY
          const Real lapse = std::sqrt(-static_cast<Real>(1.0) / gi_(I00, i));
#else
          const Real lapse = 1.0;
#endif
          const Real implicit_dt = electric_stage_implicit_weight_
              * pmb->pmy_mesh->dt;
          const Real eta_scale = std::max(
              std::abs(eta_ohm) + std::abs(effective_eta_anom),
              static_cast<Real>(TINY_NUMBER));
          const Real eta_root_tolerance = std::max(
              static_cast<Real>(256.0) * std::numeric_limits<Real>::epsilon()
                  * eta_scale,
              static_cast<Real>(0.1) * tolerance * eta_scale);
          Real fluid_enthalpy_density = 0.0;
          if (eta_anom_use_total_inertia) {
            const Real adiabatic_index = pmb->peos->GetGamma();
            fluid_enthalpy_density = mapped_prim(IDN, k, j, i)
                + adiabatic_index
                    / (adiabatic_index - static_cast<Real>(1.0))
                    * mapped_prim(IPR, k, j, i);
          }
          const Real gas_pressure = mapped_prim(IPR, k, j, i);
          const Real rest_mass_density = mapped_prim(IDN, k, j, i);
          Real nested_coordinate[3] = {};
          Real nested_trigger_alpha = 0.0;
          Real nested_trigger_smooth = 0.0;
          Real nested_root_residual = std::numeric_limits<Real>::infinity();
          const Real nested_eta = SolveStableAnomalousOhmState(
              g_, i, v1, v2, v3, lapse, gamma,
              fluid_enthalpy_density, rest_mass_density, gas_pressure,
              eta_anom_use_total_inertia,
              eta_ohm, effective_eta_anom,
              electric_stage_eta_reference_(k, j, i),
              eta_alpha_crit, eta_alpha_width,
              eta_anom_rho_crit, eta_anom_rho_width,
              eta_anom_pgas_crit, eta_anom_pgas_width,
              eta_anom_use_compact_environment_gate, eta_root_tolerance,
              implicit_dt,
              target_coordinate[0], target_coordinate[1], target_coordinate[2],
              magnetic_coordinate[0], magnetic_coordinate[1],
              magnetic_coordinate[2],
              base_coordinate[0], base_coordinate[1], base_coordinate[2],
              &nested_coordinate[0], &nested_coordinate[1],
              &nested_coordinate[2], &nested_trigger_alpha,
              &nested_trigger_smooth, &nested_root_residual);
          Real nested_local[3] = {
              nested_coordinate[0], nested_coordinate[1], nested_coordinate[2]};
          if (use_orthonormal && std::isfinite(nested_eta)) {
            ContravariantToCouplingOrthonormal(
                coupling_map, nested_coordinate, nested_local);
          }
          const Real eta_change = std::abs(
              nested_eta - electric_coupling_eta_trial_(k, j, i));
          Real state_change_norm_sq = 0.0;
          Real best_state_norm_sq = 0.0;
          for (int n = 0; n < 3; ++n) {
            const Real candidate_state =
                (nested_local[n] - solver_offset[n]) / solver_scale[n];
            const Real best_state = electric_coupling_best_state_(n, k, j, i);
            state_change_norm_sq += SQR(candidate_state - best_state);
            best_state_norm_sq += SQR(best_state);
          }
          if (solve_eta) {
            const Real candidate_eta = std::min(
                std::max((nested_eta - eta_ohm) / eta_range,
                         static_cast<Real>(0.0)),
                static_cast<Real>(1.0));
            const Real best_eta = electric_coupling_best_state_(3, k, j, i);
            state_change_norm_sq += SQR(candidate_eta - best_eta);
            best_state_norm_sq += SQR(best_eta);
          }
          const Real state_change_floor = SQR(static_cast<Real>(64.0) * epsilon)
              * std::max(static_cast<Real>(1.0), best_state_norm_sq);
          // Eta can already satisfy its scalar constitutive equation while E is
          // still off the corresponding DIRK root. Skip the exact branch
          // predictor only when neither part of the coupled state changes.
          if (require_state_change && eta_change <= eta_root_tolerance
              && state_change_norm_sq <= state_change_floor) {
            return false;
          }
          const bool branch_secant_available = reduced_eta_system
              && electric_coupling_best_step_(3, k, j, i)
                     > static_cast<Real>(0.5)
              && electric_coupling_best_step_(3, k, j, i)
                     <= static_cast<Real>(1.5);
          Real branch_previous_state[4] = {};
          Real branch_previous_residual[4] = {};
          if (branch_secant_available) {
            for (int n = 0; n < variable_count; ++n) {
              branch_previous_state[n] =
                  electric_coupling_state_prev_(n, k, j, i);
              branch_previous_residual[n] =
                  electric_coupling_residual_prev_(n, k, j, i);
            }
          }
          if (reduced_eta_system) {
            electric_coupling_best_step_(3, k, j, i) = 1.0;
          }
          Real nested_trial[4] = {};
          Real nested_step_norm_sq = 0.0;
          bool finite_nested = std::isfinite(nested_eta)
              && std::isfinite(nested_root_residual)
              && nested_root_residual <= tolerance;
          for (int n = 0; n < 3; ++n) {
            const Real best_state = electric_coupling_best_state_(n, k, j, i);
            nested_trial[n] =
                (nested_local[n] - solver_offset[n]) / solver_scale[n];
            electric_coupling_best_step_(n, k, j, i) =
                nested_trial[n] - best_state;
            nested_step_norm_sq += SQR(electric_coupling_best_step_(n, k, j, i));
            electric_coupling_state_prev_(n, k, j, i) = best_state;
            electric_coupling_residual_prev_(n, k, j, i) =
                electric_coupling_best_residual_(n, k, j, i);
            finite_nested = finite_nested && std::isfinite(nested_trial[n]);
          }
          if (solve_eta) {
            nested_trial[3] = std::min(
                std::max((nested_eta - eta_ohm) / eta_range,
                         static_cast<Real>(0.0)),
                static_cast<Real>(1.0));
            const Real best_state = electric_coupling_best_state_(3, k, j, i);
            electric_coupling_best_step_(3, k, j, i) =
                nested_trial[3] - best_state;
            nested_step_norm_sq += SQR(
                electric_coupling_best_step_(3, k, j, i));
            electric_coupling_state_prev_(3, k, j, i) = best_state;
            electric_coupling_residual_prev_(3, k, j, i) =
                electric_coupling_best_residual_(3, k, j, i);
            finite_nested = finite_nested && std::isfinite(nested_trial[3]);
          }
          bool used_branch_secant = false;
          if (branch_secant_available && finite_nested) {
            Real residual_delta[4] = {};
            Real state_delta[4] = {};
            Real previous_residual[4] = {};
            Real residual_delta_norm_sq = 0.0;
            Real previous_dot_delta = 0.0;
            for (int n = 0; n < variable_count; ++n) {
              previous_residual[n] = branch_previous_residual[n];
              residual_delta[n] = residual[n] - previous_residual[n];
              state_delta[n] = input_e[n] - branch_previous_state[n];
              residual_delta_norm_sq += SQR(residual_delta[n]);
              previous_dot_delta += previous_residual[n] * residual_delta[n];
            }
            const Real secant_floor = static_cast<Real>(64.0) * SQR(epsilon)
                * std::max(static_cast<Real>(1.0), residual_norm_sq);
            if (residual_delta_norm_sq > secant_floor) {
              const Real secant_fraction =
                  -previous_dot_delta / residual_delta_norm_sq;
              bool finite_secant = std::isfinite(secant_fraction);
              Real secant_step_norm_sq = 0.0;
              for (int n = 0; n < variable_count; ++n) {
                const Real secant_trial = branch_previous_state[n]
                    + secant_fraction * state_delta[n];
                finite_secant = finite_secant && std::isfinite(secant_trial);
                secant_step_norm_sq += SQR(
                    secant_trial - electric_coupling_best_state_(n, k, j, i));
                if (finite_secant) nested_trial[n] = secant_trial;
              }
              if (!finite_secant
                  || secant_step_norm_sq <= std::numeric_limits<Real>::min()) {
                for (int n = 0; n < variable_count; ++n) {
                  nested_trial[n] = n < 3
                      ? (nested_local[n] - solver_offset[n]) / solver_scale[n]
                      : std::min(
                          std::max((nested_eta - eta_ohm) / eta_range,
                                   static_cast<Real>(0.0)),
                          static_cast<Real>(1.0));
                }
              } else {
                used_branch_secant = true;
              }
            }
          }
          if (reduced_eta_system) {
            // Alternate ordinary branch continuation (phase 1) with accepted
            // one-step Anderson extrapolation (phase 3). A rejected phase-3
            // direction falls back to the ordinary branch through the existing
            // globalization path.
            electric_coupling_best_step_(3, k, j, i) =
                used_branch_secant ? 3.0 : 1.0;
          }
          nested_step_norm_sq = 0.0;
          for (int n = 0; n < variable_count; ++n) {
            electric_coupling_best_step_(n, k, j, i) = nested_trial[n]
                - electric_coupling_best_state_(n, k, j, i);
            nested_step_norm_sq += SQR(
                electric_coupling_best_step_(n, k, j, i));
          }
          if (!finite_nested
              || nested_step_norm_sq <= std::numeric_limits<Real>::min()) {
            return false;
          }
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, nested_trial, solver_scale,
                             solver_offset,
                             variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          electric_coupling_eta_trial_(k, j, i) = nested_eta;
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 1.0;
          return true;
        };

        auto start_constitutive_homotopy_candidate = [&]() {
          if (!reduced_eta_system || constitutive_homotopy_active
              || electric_coupling_best_valid_(k, j, i)
                     <= static_cast<Real>(0.5)) {
            return false;
          }
          Real homotopy_trial[4] = {};
          for (int n = 0; n < variable_count; ++n) {
            homotopy_trial[n] =
                electric_coupling_best_state_(n, k, j, i);
          }
          electric_coupling_eta_simultaneous_(k, j, i) =
              EncodeCouplingConstitutiveHomotopy(0.0);
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, homotopy_trial, solver_scale,
                             solver_offset, variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_best_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          electric_coupling_trust_radius_(k, j, i) = 0.0;
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) =
                electric_coupling_best_prim_(n, k, j, i);
          }
          return true;
        };

        // MeshBlock convergence is checked before this per-cell update. Without
        // a latch, cells that have already found a root continue through their
        // finite-difference probe sequences while other cells converge, so the
        // block maximum may never observe all local roots simultaneously. Every
        // probe is a complete C2P + eta(E) + DIRK residual evaluation and is a
        // valid root candidate. Hold either the converged current trial or an
        // already recorded converged best point, then re-evaluate it normally on
        // the next outer iteration. Stage acceptance remains block-wide and uses
        // the unchanged strict tolerance.
        if (constitutive_homotopy_active && !current_cons_repaired
            && std::isfinite(electric_residual_max)
            && electric_residual_max <= tolerance) {
          // Continue the exact reduced system from a frozen stage-input eta to
          // the full eta(E,u(E)) closure. Intermediate equations are solver
          // globalization states only; the stage cannot pass until the full
          // closure is restored and re-evaluated at the original tolerance.
          const Real homotopy_fraction =
              CouplingConstitutiveHomotopyFraction(coupling_eta_mode);
          if (homotopy_fraction >= static_cast<Real>(1.0)) {
            electric_coupling_eta_simultaneous_(k, j, i) = 0.0;
          } else {
            constexpr Real kHomotopyStep = static_cast<Real>(1.0 / 8.0);
            electric_coupling_eta_simultaneous_(k, j, i) =
                EncodeCouplingConstitutiveHomotopy(
                    std::min(static_cast<Real>(1.0),
                             homotopy_fraction + kHomotopyStep));
          }
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, input_e, solver_scale,
                             solver_offset, variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_best_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          electric_coupling_trust_radius_(k, j, i) = 0.0;
          for (int n = 0; n < 4; ++n) {
            electric_coupling_best_step_(n, k, j, i) = 0.0;
          }
          continue;
        }

        const bool current_converged = strict_resistive_grmhd
            && !current_cons_repaired
            && std::isfinite(residual_merit) && residual_merit <= tolerance
            && (!reduced_eta_system
                || (std::isfinite(eta_constitutive_residual)
                    && eta_constitutive_residual <= tolerance));
        const bool best_converged = strict_resistive_grmhd
            && !reduced_eta_system && best_valid
            && std::isfinite(best_residual_merit)
            && best_residual_merit <= tolerance;
        if (reduced_eta_system && !current_cons_repaired
            && std::isfinite(electric_residual_max)
            && electric_residual_max <= tolerance
            && std::isfinite(eta_constitutive_residual)
            && eta_constitutive_residual > tolerance) {
          // The inner eta/Ohm solve belongs to mapped_e, while primitive recovery
          // belongs to input_e. Once the electric fixed-point residual is small,
          // use the exact inner solution as the next outer input and recover its
          // primitive state normally. This nested consistency iteration keeps the
          // three-variable Newton model square and checks both equations before
          // stage acceptance.
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, mapped_e, solver_scale,
                             solver_offset,
                             variable_count, eta_ohm, eta_range,
                             electric_coupling_eta_trial_);
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_best_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          continue;
        }
        if (current_converged || best_converged) {
          const bool hold_current = current_converged
              && (!best_converged || residual_merit <= best_residual_merit);
          Real held_state[4] = {};
          for (int n = 0; n < variable_count; ++n) {
            if (hold_current) {
              held_state[n] = input_e[n];
              electric_coupling_best_state_(n, k, j, i) = input_e[n];
              electric_coupling_best_residual_(n, k, j, i) = residual[n];
              electric_coupling_best_prim_(n, k, j, i) = mapped_prim(n, k, j, i);
            } else {
              held_state[n] = electric_coupling_best_state_(n, k, j, i);
              electric_coupling_state_prev_(n, k, j, i) = held_state[n];
              electric_coupling_residual_prev_(n, k, j, i) =
                  electric_coupling_best_residual_(n, k, j, i);
            }
          }
          if (hold_current) {
            // NHYDRO can exceed the nonlinear electric dimension.
            for (int n = variable_count; n < NHYDRO; ++n) {
              electric_coupling_best_prim_(n, k, j, i) = mapped_prim(n, k, j, i);
            }
            electric_coupling_best_norm_(k, j, i) = residual_merit;
            electric_coupling_best_valid_(k, j, i) = 1.0;
          } else {
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            // The restored point must be evaluated again before it can be
            // latched a second time. This prevents a best state from an equation
            // changed by a later material C2P repair from being trusted forever.
            electric_coupling_best_valid_(k, j, i) = 0.0;
          }
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, held_state, solver_scale,
                             solver_offset,
                             variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = 0.0;
          continue;
        }

        // A negative trial scale denotes one of 2*N central-difference probes
        // about the line-search best point. The probes are entered
        // only after a complete globalized direction has failed, so the
        // extra C2P evaluations are confined to genuinely difficult cells.
        // Reuse the inverse-Jacobian register first for F(E+h), then for the
        // completed raw Jacobian columns after F(E-h) is available;
        // this avoids another N*N Real values per cell in production runs.
        const bool jacobian_probe = best_valid
            && std::isfinite(stored_trial_scale)
            && stored_trial_scale <= static_cast<Real>(-0.5);
        if (jacobian_probe && current_cons_repaired) {
          int probe_phase =
              static_cast<int>(std::floor(-stored_trial_scale + 0.5)) - 1;
          probe_phase = std::max(
              0, std::min(2 * variable_count - 1, probe_phase));
          const int probe_column = probe_phase / 2;
          const bool positive_probe = (probe_phase % 2 == 0);
          const Real best_state =
              electric_coupling_best_state_(probe_column, k, j, i);
          const Real probe_delta = input_e[probe_column] - best_state;
          const Real minimum_probe = std::max(
              static_cast<Real>(128.0) * epsilon
                  * std::max(static_cast<Real>(1.0), std::abs(best_state)),
              static_cast<Real>(2.0) * electric_recovery_tol
                  * std::max(std::abs(probe_solver_scale[probe_column]),
                             std::sqrt(epsilon)));
          if (std::abs(probe_delta) <= minimum_probe && positive_probe) {
            // The best state lies on the positive side of a C2P admissibility
            // boundary. Use F(best) as the positive endpoint and evaluate the
            // negative side next; the ordinary probe code then forms a valid
            // one-sided derivative without differentiating the floor map.
            for (int row = 0; row < variable_count; ++row) {
              electric_coupling_inverse_jacobian_(
                  4 * row + probe_column, k, j, i) =
                      electric_coupling_best_residual_(row, k, j, i);
            }
            electric_coupling_best_step_(probe_column, k, j, i) = best_state;
            Real opposite_probe[4] = {};
            for (int n = 0; n < variable_count; ++n) {
              opposite_probe[n] = electric_coupling_best_state_(n, k, j, i);
            }
            opposite_probe[probe_column] -= jacobian_probe_step(probe_column);
            StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                               use_orthonormal, opposite_probe, solver_scale,
                               solver_offset,
                               variable_count, eta_ohm, eta_range,
                               electric_coupling_eta_trial_);
            electric_coupling_trial_scale_(k, j, i) =
                -static_cast<Real>(probe_phase + 2);
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            diag_imex_coupling_rejection_count += 1.0;
            continue;
          }
          if (std::abs(probe_delta) <= minimum_probe) {
            // The negative side is inadmissible. If the previously evaluated
            // positive endpoint is valid, substitute F(best) for this endpoint
            // and let the common difference code below form the positive
            // one-sided column. If both sides are blocked, no local derivative
            // of the unprojected equation is available.
            const Real positive_coordinate =
                electric_coupling_best_step_(probe_column, k, j, i);
            if (std::abs(positive_coordinate - best_state) <= minimum_probe) {
              std::stringstream msg;
              msg << "### FATAL ERROR in FieldDiffusion::"
                     "ApplyIMEXCouplingQuasiNewton" << std::endl
                  << "Neither side of the strict DIRK finite-difference "
                     "neighborhood is C2P-admissible in MeshBlock gid="
                  << pmb->gid << " at (k,j,i)=(" << k << "," << j << "," << i
                  << "), electric component=" << probe_column << "." << std::endl;
              ATHENA_ERROR(msg);
            }
            for (int row = 0; row < variable_count; ++row) {
              residual[row] =
                  electric_coupling_best_residual_(row, k, j, i);
            }
            input_e[probe_column] = best_state;
            current_cons_repaired = false;
          }
          if (current_cons_repaired) {
            Real retry_probe[4] = {};
            for (int n = 0; n < variable_count; ++n) {
              retry_probe[n] = electric_coupling_best_state_(n, k, j, i);
            }
            retry_probe[probe_column] = best_state
                + static_cast<Real>(0.5) * probe_delta;
            StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                               use_orthonormal, retry_probe, solver_scale,
                               solver_offset,
                               variable_count, eta_ohm, eta_range,
                               electric_coupling_eta_trial_);
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            diag_imex_coupling_rejection_count += 1.0;
            continue;
          }
        }
        if (jacobian_probe) {
          int probe_phase =
              static_cast<int>(std::floor(-stored_trial_scale + 0.5)) - 1;
          probe_phase = std::max(0, std::min(2 * variable_count - 1, probe_phase));
          const int probe_column = probe_phase / 2;
          const bool positive_probe = (probe_phase % 2 == 0);
          const Real probe_step = jacobian_probe_step(probe_column);
          if (positive_probe) {
            for (int row = 0; row < variable_count; ++row) {
              electric_coupling_inverse_jacobian_(
                  4 * row + probe_column, k, j, i) = residual[row];
            }
            // Retain the actual positive coordinate. Eta probes can be projected
            // at a constitutive bound, in which case the denominator is not 2h.
            electric_coupling_best_step_(probe_column, k, j, i) =
                input_e[probe_column];
            Real next_trial[4] = {};
            for (int n = 0; n < variable_count; ++n) {
              const Real best_state =
                  electric_coupling_best_state_(n, k, j, i);
              next_trial[n] = best_state
                  - (n == probe_column ? probe_step : static_cast<Real>(0.0));
              electric_coupling_state_prev_(n, k, j, i) = best_state;
              electric_coupling_residual_prev_(n, k, j, i) =
                  electric_coupling_best_residual_(n, k, j, i);
            }
            StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                               use_orthonormal, next_trial, solver_scale,
                               solver_offset,
                               variable_count,
                               eta_ohm, eta_range, electric_coupling_eta_trial_);
            electric_coupling_history_valid_(k, j, i) = 0.0;
            electric_coupling_trial_scale_(k, j, i) =
                -static_cast<Real>(probe_phase + 2);
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            continue;
          }

          const Real probe_denominator =
              electric_coupling_best_step_(probe_column, k, j, i)
              - input_e[probe_column];
          for (int row = 0; row < variable_count; ++row) {
            const Real positive_residual = electric_coupling_inverse_jacobian_(
                4 * row + probe_column, k, j, i);
            electric_coupling_inverse_jacobian_(
                4 * row + probe_column, k, j, i) =
                (positive_residual - residual[row]) / probe_denominator;
          }

          if (probe_column < variable_count - 1) {
            const int next_column = probe_column + 1;
            const Real next_step = jacobian_probe_step(next_column);
            Real next_trial[4] = {};
            for (int n = 0; n < variable_count; ++n) {
              const Real best_state =
                  electric_coupling_best_state_(n, k, j, i);
              next_trial[n] = best_state
                  + (n == next_column ? next_step : static_cast<Real>(0.0));
              electric_coupling_state_prev_(n, k, j, i) = best_state;
              electric_coupling_residual_prev_(n, k, j, i) =
                  electric_coupling_best_residual_(n, k, j, i);
            }
            StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                               use_orthonormal, next_trial, solver_scale,
                               solver_offset,
                               variable_count,
                               eta_ohm, eta_range, electric_coupling_eta_trial_);
            electric_coupling_history_valid_(k, j, i) = 0.0;
            electric_coupling_trial_scale_(k, j, i) =
                -static_cast<Real>(probe_phase + 2);
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            continue;
          }

          Real jacobian[4][4] = {};
          Real inverse_jacobian[4][4] = {};
          for (int row = 0; row < variable_count; ++row) {
            for (int col = 0; col < variable_count; ++col) {
              jacobian[row][col] = electric_coupling_inverse_jacobian_(
                  4 * row + col, k, j, i);
            }
          }
          const Real best_state[4] = {
              electric_coupling_best_state_(0, k, j, i),
              electric_coupling_best_state_(1, k, j, i),
              electric_coupling_best_state_(2, k, j, i),
              electric_coupling_best_state_(3, k, j, i)};
          const Real best_state_norm = std::sqrt(CouplingVectorNormSq(
              g_, i, use_orthonormal, best_state, variable_count));
          Real trust_radius = electric_coupling_trust_radius_(k, j, i);
          if (!(trust_radius > static_cast<Real>(0.0))
              || !std::isfinite(trust_radius)) {
            trust_radius = static_cast<Real>(0.125)
                * std::max(static_cast<Real>(1.0), best_state_norm);
            electric_coupling_trust_radius_(k, j, i) = trust_radius;
          }
          const Real best_residual[4] = {
              electric_coupling_best_residual_(0, k, j, i),
              electric_coupling_best_residual_(1, k, j, i),
              electric_coupling_best_residual_(2, k, j, i),
              electric_coupling_best_residual_(3, k, j, i)};
          Real step[4] = {};
          bool newton_direction = ComputeCouplingTrustRegionDirection(
              jacobian, best_residual, variable_count, trust_radius,
              step, inverse_jacobian);

          if (!newton_direction) {
            // At a floor kink the finite-difference Jacobian can be singular. Use a
            // normalized steepest-descent direction for 1/2 |F|^2 instead of
            // declaring convergence or retrying the already failed Picard
            // direction.  The outer solve still evaluates the exact residual.
            bool finite_descent = true;
            for (int col = 0; col < variable_count; ++col) {
              step[col] = 0.0;
              for (int row = 0; row < variable_count; ++row) {
                step[col] -= jacobian[row][col]
                    * electric_coupling_best_residual_(row, k, j, i);
              }
              finite_descent = finite_descent && std::isfinite(step[col]);
            }
            const Real descent_norm_sq = finite_descent
                ? CouplingVectorNormSq(
                    g_, i, use_orthonormal, step, variable_count)
                : static_cast<Real>(0.0);
            const Real best_norm_sq = CouplingVectorNormSq(
                g_, i, use_orthonormal, best_residual, variable_count);
            if (finite_descent
                && descent_norm_sq > std::numeric_limits<Real>::min()
                && best_norm_sq > std::numeric_limits<Real>::min()) {
              const Real scale = trust_radius / std::sqrt(descent_norm_sq);
              for (int n = 0; n < variable_count; ++n) step[n] *= scale;
            } else {
              for (int n = 0; n < variable_count; ++n) {
                step[n] = -electric_coupling_best_residual_(n, k, j, i);
              }
            }
            // Identity gives the anti-Picard fallback relation step=-H F.
            for (int row = 0; row < variable_count; ++row) {
              for (int col = 0; col < variable_count; ++col) {
                inverse_jacobian[row][col] =
                    (row == col ? static_cast<Real>(1.0)
                                : static_cast<Real>(0.0));
              }
            }
          }

          const Real best_norm_sq = CouplingVectorNormSq(
              g_, i, use_orthonormal, best_residual, variable_count);
          Real step_norm_sq = CouplingVectorNormSq(
              g_, i, use_orthonormal, step, variable_count);
          Real step_ratio = std::sqrt(step_norm_sq / std::max(
              best_norm_sq, std::numeric_limits<Real>::min()));
          if (!std::isfinite(step_ratio)) {
            for (int n = 0; n < variable_count; ++n) {
              step[n] = -electric_coupling_best_residual_(n, k, j, i);
            }
            step_ratio = 1.0;
            for (int row = 0; row < variable_count; ++row) {
              for (int col = 0; col < variable_count; ++col) {
                inverse_jacobian[row][col] =
                    (row == col ? static_cast<Real>(1.0)
                                : static_cast<Real>(0.0));
              }
            }
          }
          if (coupled_eta_system) {
            // Report and enforce actual trust-region utilization.  The legacy
            // |step|/|residual| ratio can be arbitrarily large for a perfectly
            // valid Newton inverse and therefore does not audit globalization.
            step_norm_sq = CouplingVectorNormSq(
                g_, i, use_orthonormal, step, variable_count);
            const Real step_norm = std::sqrt(std::max(
                step_norm_sq, static_cast<Real>(0.0)));
            if (step_norm > trust_radius) {
              const Real scale = trust_radius / step_norm;
              for (int n = 0; n < variable_count; ++n) step[n] *= scale;
              step_norm_sq = SQR(trust_radius);
            }
            step_ratio = std::sqrt(std::max(
                step_norm_sq, static_cast<Real>(0.0))) / trust_radius;
          } else if (step_ratio > maximum_step_ratio) {
            const Real scale = maximum_step_ratio / step_ratio;
            for (int n = 0; n < variable_count; ++n) step[n] *= scale;
            step_ratio = maximum_step_ratio;
          }

          Real newton_trial[4] = {};
          for (int n = 0; n < variable_count; ++n) {
            const Real best_state = electric_coupling_best_state_(n, k, j, i);
            const Real best_residual_component =
                electric_coupling_best_residual_(n, k, j, i);
            newton_trial[n] = best_state + step[n];
            electric_coupling_state_prev_(n, k, j, i) = best_state;
            electric_coupling_residual_prev_(n, k, j, i) =
                best_residual_component;
            electric_coupling_best_step_(n, k, j, i) = step[n];
          }
          // Reduced solves use the free fourth slot as a globalization phase:
          // 1 means a fixed-u continuation direction and 2 means a complete
          // finite-difference Newton/LM direction.
          if (reduced_eta_system) {
            electric_coupling_best_step_(3, k, j, i) = 2.0;
          }
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, newton_trial, solver_scale,
                             solver_offset,
                             variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          for (int row = 0; row < variable_count; ++row) {
            for (int col = 0; col < variable_count; ++col) {
              electric_coupling_inverse_jacobian_(4 * row + col, k, j, i) =
                  inverse_jacobian[row][col];
            }
          }
          electric_coupling_history_valid_(k, j, i) = 1.0;
          electric_coupling_trial_scale_(k, j, i) = 1.0;
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) =
                electric_coupling_best_prim_(n, k, j, i);
          }
          diag_imex_coupling_step_ratio_max = std::max(
              diag_imex_coupling_step_ratio_max, step_ratio);
          ++quasinewton_cells;
          diag_imex_coupling_quasinewton_count += 1.0;
          continue;
        }

        const Real rejection_guard = std::max(
            static_cast<Real>(1.0e-4)
                * std::max(best_residual_merit, tolerance),
            static_cast<Real>(64.0) * epsilon
                * std::max(static_cast<Real>(1.0), best_residual_merit));
        // The first fixed-eta trial uses the Picard map only to obtain a
        // scale-aware secant pair. Its residual may increase when the local
        // map is not contractive, but the trial still carries the Jacobian
        // information needed by Broyden and has already passed strict C2P.
        // Identify that one exact -I model so later Newton trials remain
        // subject to the monotone line search.
        bool initial_picard_secant = strict_resistive_grmhd
            && !current_cons_repaired
            && !coupled_eta_system && best_valid
            && std::isfinite(stored_trial_scale)
            && stored_trial_scale >= static_cast<Real>(0.999)
            && electric_coupling_history_valid_(k, j, i)
                > static_cast<Real>(0.5);
        for (int row = 0; row < variable_count && initial_picard_secant; ++row) {
          for (int col = 0; col < variable_count; ++col) {
            const Real expected = row == col ? static_cast<Real>(-1.0)
                                             : static_cast<Real>(0.0);
            initial_picard_secant = initial_picard_secant
                && electric_coupling_inverse_jacobian_(
                       4 * row + col, k, j, i) == expected;
          }
        }
        const bool simultaneous_predictor_trial = solve_eta && best_valid
            && coupling_iteration > 0
            && std::isfinite(stored_trial_scale)
            && stored_trial_scale > static_cast<Real>(0.0)
            && stored_trial_scale <= static_cast<Real>(1.0)
            && electric_coupling_history_valid_(k, j, i)
                <= static_cast<Real>(0.5);
        const Real predictor_required_reduction = simultaneous_predictor_trial
            ? broyden_min_relative_progress * stored_trial_scale
                * std::max(best_residual_merit, tolerance)
            : static_cast<Real>(0.0);
        const bool predictor_lacks_sufficient_decrease =
            simultaneous_predictor_trial
            && residual_merit > best_residual_merit
                - predictor_required_reduction;
        // Every strict full-E solve uses the same physical residual for
        // globalization and acceptance. Do not form a Broyden secant from a
        // non-improving trial. A simultaneous branch predictor also has to give
        // sufficient decrease before it supplies the initial secant; otherwise
        // continue along the same homotopy direction. Historical non-strict
        // paths retain their looser rejection rule.
        const bool reject_trial = best_valid && !initial_picard_secant
            && (strict_resistive_grmhd
                ? (current_cons_repaired
                   || residual_merit >= best_residual_merit
                   || predictor_lacks_sufficient_decrease)
                : residual_merit > best_residual_merit + rejection_guard);
        if (reject_trial) {
          const Real previous_scale = std::isfinite(stored_trial_scale)
              && stored_trial_scale > 0.0
              ? stored_trial_scale : static_cast<Real>(1.0);
          const Real retry_scale = 0.5 * previous_scale;
          if (retry_scale >= line_search_min_scale) {
            Real retry_trial[4] = {};
            for (int n = 0; n < variable_count; ++n) {
              const Real best_state = electric_coupling_best_state_(n, k, j, i);
              const Real best_residual =
                  electric_coupling_best_residual_(n, k, j, i);
              retry_trial[n] = best_state
                  + retry_scale * electric_coupling_best_step_(n, k, j, i);
              electric_coupling_state_prev_(n, k, j, i) = best_state;
              electric_coupling_residual_prev_(n, k, j, i) = best_residual;
            }
            StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                               use_orthonormal, retry_trial, solver_scale,
                               solver_offset,
                               variable_count,
                               eta_ohm, eta_range, electric_coupling_eta_trial_);
            // A rejected trial has not supplied a secant pair. Preserve the
            // current Jacobian-validity state while backtracking; the shortened
            // accepted trial will provide the next Broyden update.
            electric_coupling_trial_scale_(k, j, i) = retry_scale;
          } else {
            bool branch_candidate_started = false;
            const Real globalization_phase =
                electric_coupling_best_step_(3, k, j, i);
            const bool predictor_available = reduced_eta_system
                && globalization_phase <= static_cast<Real>(0.5);
            if (predictor_available) {
              // Form the fixed-primitive branch predictor once. Repeating it at
              // the same coupled state would cycle instead of differentiating
              // the full u(E) residual.
              electric_coupling_best_step_(3, k, j, i) = 0.0;
              branch_candidate_started =
                  start_nested_continuation_candidate(false);
            }
            if (!branch_candidate_started && reduced_eta_system) {
              branch_candidate_started =
                  start_constitutive_homotopy_candidate();
            }
            if (coupled_eta_system && !branch_candidate_started) {
              const Real old_radius = electric_coupling_trust_radius_(k, j, i);
              electric_coupling_trust_radius_(k, j, i) = std::max(
                  static_cast<Real>(1.0e-6),
                  static_cast<Real>(0.25) * std::max(
                      old_radius, static_cast<Real>(1.0e-6)));
            }
            if (!branch_candidate_started) {
              Real probe_trial[4] = {};
              for (int n = 0; n < variable_count; ++n) {
                const Real best_residual =
                    electric_coupling_best_residual_(n, k, j, i);
                probe_trial[n] = electric_coupling_best_state_(n, k, j, i);
                electric_coupling_state_prev_(n, k, j, i) =
                    electric_coupling_best_state_(n, k, j, i);
                electric_coupling_residual_prev_(n, k, j, i) = best_residual;
              }
              for (int row = 0; row < variable_count; ++row) {
                for (int col = 0; col < variable_count; ++col) {
                  electric_coupling_inverse_jacobian_(4 * row + col, k, j, i) =
                      static_cast<Real>(0.0);
                }
              }
              // The complete direction failed. Probe the exact local residual
              // around the best point before selecting a new direction; do not
              // recycle the Picard step that has just exhausted the line search.
              probe_trial[0] += jacobian_probe_step(0);
              StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                                 use_orthonormal, probe_trial, solver_scale,
                                 solver_offset,
                                 variable_count,
                                 eta_ohm, eta_range, electric_coupling_eta_trial_);
              electric_coupling_history_valid_(k, j, i) = 0.0;
              electric_coupling_trial_scale_(k, j, i) = -1.0;
            }
          }
          // Restore only the accepted C2P seed. It is never extrapolated and
          // will be recomputed from the fixed conserved state at the retry E.
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) = electric_coupling_best_prim_(n, k, j, i);
          }
          diag_imex_coupling_rejection_count += 1.0;
          continue;
        }

        const bool current_is_best = !current_cons_repaired
            && (!best_valid || residual_merit < best_residual_merit);
        const Real accepted_reduction = best_valid
            ? best_residual_merit - residual_merit
            : std::numeric_limits<Real>::infinity();
        const bool residual_stagnated = best_valid
            && coupling_iteration > 0
            && std::isfinite(residual_merit)
            && std::isfinite(best_residual_merit)
            && residual_merit > tolerance
            && accepted_reduction >= static_cast<Real>(0.0)
            && accepted_reduction <= broyden_min_relative_progress
                * std::max(best_residual_merit, tolerance);
        // Preserve accepted secants while the exact residual is decreasing.
        // Rebuilding a finite-difference Jacobian after every improved
        // anomalous-eta trial differentiates nested C2P termination noise and
        // can cycle even on a fully saturated, locally constant eta branch.
        // A genuine merit stagnation still triggers the safeguarded central-
        // difference Newton/LM path below.
        const bool refresh_exact_jacobian = residual_stagnated;
        if (current_is_best) {
          if (reduced_eta_system && !best_valid) {
            // Scalar branch continuation is only a predictor for this fixed
            // conserved stage equation.  Preserve its attempted marker when the
            // predictor improves the best point, so the exact reduced Jacobian
            // must perform the final convergence instead of repeating a
            // fixed-primitive Picard map.  A new stage or a material C2P repair
            // clears best_valid and therefore starts a genuinely new equation.
            electric_coupling_best_step_(3, k, j, i) = 0.0;
          }
          if (coupled_eta_system) {
            Real trust_radius = electric_coupling_trust_radius_(k, j, i);
            Real accepted_step_norm = 0.0;
            if (best_valid && stored_trial_scale > static_cast<Real>(0.0)) {
              Real accepted_step[4] = {};
              for (int n = 0; n < variable_count; ++n) {
                accepted_step[n] = input_e[n]
                    - electric_coupling_best_state_(n, k, j, i);
              }
              accepted_step_norm = std::sqrt(CouplingVectorNormSq(
                  g_, i, use_orthonormal, accepted_step, variable_count));
            }
            if (!best_valid || !(trust_radius > static_cast<Real>(0.0))
                || !std::isfinite(trust_radius)) {
              const Real state_norm = std::sqrt(CouplingVectorNormSq(
                  g_, i, use_orthonormal, input_e, variable_count));
              trust_radius = static_cast<Real>(0.125)
                  * std::max(static_cast<Real>(1.0), state_norm);
            } else {
              // A successful continuation step can lie outside the old local
              // trust ball. Subsequent Newton steps must inherit that accepted
              // scale instead of returning to the pre-continuation radius.
              if (std::isfinite(accepted_step_norm)) {
                trust_radius = std::max(trust_radius, accepted_step_norm);
              }
              if (stored_trial_scale >= static_cast<Real>(0.999)
                  && residual_merit <= static_cast<Real>(0.25)
                      * best_residual_merit) {
                const Real state_norm = std::sqrt(CouplingVectorNormSq(
                    g_, i, use_orthonormal, input_e, variable_count));
                trust_radius = std::min(
                    std::max(static_cast<Real>(1.0), state_norm),
                    static_cast<Real>(2.0) * trust_radius);
              }
            }
            electric_coupling_trust_radius_(k, j, i) = trust_radius;
          }
          for (int n = 0; n < variable_count; ++n) {
            electric_coupling_best_state_(n, k, j, i) = input_e[n];
            electric_coupling_best_residual_(n, k, j, i) = residual[n];
          }
          if (reduced_eta_system) {
            // The fourth state slot is free in the exact reduced 3-D solve.
            // Preserve the anomalous branch coordinate belonging to this best
            // residual so continuation decisions never inspect a rejected trial.
            electric_coupling_best_state_(3, k, j, i) = std::min(
                std::max((electric_coupling_eta_trial_(k, j, i) - eta_ohm)
                             / eta_range,
                         static_cast<Real>(0.0)),
                static_cast<Real>(1.0));
            electric_coupling_best_residual_(3, k, j, i) = 0.0;
          }
          for (int n = 0; n < NHYDRO; ++n) {
            electric_coupling_best_prim_(n, k, j, i) = mapped_prim(n, k, j, i);
          }
          electric_coupling_best_norm_(k, j, i) = residual_merit;
          electric_coupling_best_valid_(k, j, i) = 1.0;
        }

        if (reduced_eta_system && current_is_best
            && electric_coupling_best_step_(3, k, j, i)
                <= static_cast<Real>(0.5)
            && start_nested_continuation_candidate(true)) {
          // Use one exact fixed-primitive branch solve to seed the coupled
          // equation. Subsequent updates differentiate u(E) explicitly.
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) =
                electric_coupling_best_prim_(n, k, j, i);
          }
          continue;
        }

        // Initialize the simultaneous E-eta solve on the exact fixed-primitive
        // Ohm branch. The next iteration recovers primitives at this candidate
        // and evaluates the unchanged four-variable residual.
        if (solve_eta && coupling_iteration == 0
            && start_nested_continuation_candidate(false)) {
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) =
                electric_coupling_best_prim_(n, k, j, i);
          }
          continue;
        }

        const bool constitutive_homotopy_due = residual_stagnated
            || coupling_iteration >= constitutive_homotopy_iteration;
        if (constitutive_homotopy_due
            && start_constitutive_homotopy_candidate()) {
          // The continuation starts from the best strict state and reaches the
          // unchanged eta(E,u(E)) closure before this stage can be accepted.
          continue;
        }
        if (refresh_exact_jacobian) {
          // Fixed-u scalar continuation is an exact solve of the local eta
          // subproblem and is the most effective predictor across a trigger fold.
          // The next outer evaluation still uses the full reduced residual with
          // u(E); if this predictor does not improve, line search falls back to
          // the finite-difference Jacobian and LM path below.
          if (reduced_eta_system
              && electric_coupling_best_step_(3, k, j, i)
                  <= static_cast<Real>(0.5)
              && start_nested_continuation_candidate(false)) {
            for (int n = 0; n < NHYDRO; ++n) {
              mapped_prim(n, k, j, i) =
                  electric_coupling_best_prim_(n, k, j, i);
            }
            continue;
          }
          // The accepted Broyden secants already differentiate primitive
          // recovery and eta_model(E,u(E)) on the unchanged reduced equation.
          // Rebuild the small local Jacobian only after their exact merit has
          // genuinely stagnated.
          Real probe_trial[4] = {};
          for (int n = 0; n < variable_count; ++n) {
            const Real best_state = electric_coupling_best_state_(n, k, j, i);
            probe_trial[n] = best_state;
            electric_coupling_state_prev_(n, k, j, i) = best_state;
            electric_coupling_residual_prev_(n, k, j, i) =
                electric_coupling_best_residual_(n, k, j, i);
          }
          for (int row = 0; row < variable_count; ++row) {
            for (int col = 0; col < variable_count; ++col) {
              electric_coupling_inverse_jacobian_(4 * row + col, k, j, i) =
                  static_cast<Real>(0.0);
            }
          }
          probe_trial[0] += jacobian_probe_step(0);
          StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                             use_orthonormal, probe_trial, solver_scale,
                             solver_offset,
                             variable_count,
                             eta_ohm, eta_range, electric_coupling_eta_trial_);
          electric_coupling_history_valid_(k, j, i) = 0.0;
          electric_coupling_trial_scale_(k, j, i) = -1.0;
          for (int n = 0; n < NHYDRO; ++n) {
            mapped_prim(n, k, j, i) =
                electric_coupling_best_prim_(n, k, j, i);
          }
          continue;
        }

        // Do not discard a valid secant-updated Jacobian on a fixed iteration
        // cadence. Near low-density GR recovery states, eight iterations are
        // insufficient to resolve the stiff E-to-primitive sensitivity, and
        // periodic Picard resets can cycle between the same rejected trials.
        // Non-finite or genuinely worsening steps are reset below.
        const bool restart = coupling_iteration == 0;
        bool history_valid = electric_coupling_history_valid_(k, j, i) > 0.5;
        // Once the local E fixed-point equation and eta closure are inside their
        // tolerances, hold E fixed for one outer iteration while the nested
        // primitive state settles. The primitive velocity can be much more
        // sensitive to E than the Maxwell-
        // Ohm residual in low-density cells; even an unaccelerated fixed-point
        // step can then prevent the outer (E,eta) test from observing that the
        // state is stationary.  The next iteration recomputes and rechecks every
        // residual at the unchanged E, so this does not weaken the accepted
        // residual or alter the constitutive law.
        // eta must be checked for this cell: using its MeshBlock maximum prevents
        // converged cells from settling while another cell is active. j_perp is
        // reconstructed algebraically from the same DIRK E increment; its change
        // between nonlinear iterates is a conditioning diagnostic, not another
        // equation. The outer solve accepts only when the exact block-wide
        // max(E,eta) residual is within tolerance.
        const bool settle_primitives =
            electric_residual_max <= 0.25 * tolerance
            && electric_stage_eta_prev_(k, j, i) <= tolerance;
        if (restart || settle_primitives) history_valid = false;

        Real inverse_jacobian[4][4] = {};
        for (int row = 0; row < variable_count; ++row) {
          for (int col = 0; col < variable_count; ++col) {
            inverse_jacobian[row][col] = history_valid
                ? electric_coupling_inverse_jacobian_(4 * row + col, k, j, i)
                : (row == col ? static_cast<Real>(-1.0) : static_cast<Real>(0.0));
          }
        }

        if (history_valid && !settle_primitives) {
          Real state_delta[4] = {};
          Real residual_delta[4] = {};
          Real hy[4] = {};
          for (int n = 0; n < variable_count; ++n) {
            state_delta[n] = input_e[n]
                - electric_coupling_state_prev_(n, k, j, i);
            residual_delta[n] = residual[n]
                - electric_coupling_residual_prev_(n, k, j, i);
          }
          // All components of the secant must be available before applying H.
          for (int n = 0; n < variable_count; ++n) {
            for (int col = 0; col < variable_count; ++col) {
              hy[n] += inverse_jacobian[n][col] * residual_delta[col];
            }
          }
          const Real residual_delta_norm_sq = CouplingVectorNormSq(
              g_, i, use_orthonormal, residual_delta, variable_count);
          const Real secant_floor = 64.0 * SQR(epsilon)
              * std::max(static_cast<Real>(1.0), residual_norm_sq);
          if (residual_delta_norm_sq > secant_floor) {
            const Real y1_cov = use_orthonormal ? residual_delta[0]
                : g_(I11, i) * residual_delta[0]
                + g_(I12, i) * residual_delta[1]
                + g_(I13, i) * residual_delta[2];
            const Real y2_cov = use_orthonormal ? residual_delta[1]
                : g_(I12, i) * residual_delta[0]
                + g_(I22, i) * residual_delta[1]
                + g_(I23, i) * residual_delta[2];
            const Real y3_cov = use_orthonormal ? residual_delta[2]
                : g_(I13, i) * residual_delta[0]
                + g_(I23, i) * residual_delta[1]
                + g_(I33, i) * residual_delta[2];
            const Real y_cov[4] = {
                y1_cov, y2_cov, y3_cov,
                variable_count == 4 ? residual_delta[3] : static_cast<Real>(0.0)};
            for (int row = 0; row < variable_count; ++row) {
              const Real correction = state_delta[row] - hy[row];
              for (int col = 0; col < variable_count; ++col) {
                inverse_jacobian[row][col] +=
                    correction * y_cov[col] / residual_delta_norm_sq;
              }
            }
          }
        }

        Real solve_residual[4] = {};
        for (int n = 0; n < variable_count; ++n) {
          solve_residual[n] = initial_picard_secant
              ? electric_coupling_best_residual_(n, k, j, i)
              : residual[n];
        }
        const Real solve_residual_norm_sq = CouplingVectorNormSq(
            g_, i, use_orthonormal, solve_residual, variable_count);
        Real step[4] = {};
        bool finite_step = true;
        if (!settle_primitives) {
          for (int row = 0; row < variable_count; ++row) {
            for (int col = 0; col < variable_count; ++col) {
              step[row] -= inverse_jacobian[row][col] * solve_residual[col];
            }
            finite_step = finite_step && std::isfinite(step[row]);
          }
        }
        Real step_norm_sq = finite_step
            ? CouplingVectorNormSq(
                g_, i, use_orthonormal, step, variable_count)
            : std::numeric_limits<Real>::infinity();
        Real step_ratio = std::sqrt(step_norm_sq / std::max(
            solve_residual_norm_sq, std::numeric_limits<Real>::min()));
        if (!std::isfinite(step_ratio)) step_ratio = 1.0;

        const Real previous_residual[4] = {
            electric_coupling_residual_prev_(0, k, j, i),
            electric_coupling_residual_prev_(1, k, j, i),
            electric_coupling_residual_prev_(2, k, j, i),
            electric_coupling_residual_prev_(3, k, j, i)};
        const Real previous_norm_sq = history_valid
            ? CouplingVectorNormSq(
                g_, i, use_orthonormal, previous_residual, variable_count)
            : residual_norm_sq;
        const bool reset_step = !finite_step
            || (!initial_picard_secant && history_valid
                && residual_norm_sq > 1.25 * previous_norm_sq);
        if (reset_step) {
          for (int row = 0; row < variable_count; ++row) {
            for (int col = 0; col < variable_count; ++col) {
              inverse_jacobian[row][col] =
                  (row == col ? static_cast<Real>(-1.0) : static_cast<Real>(0.0));
            }
            step[row] = residual[row];
          }
          step_norm_sq = CouplingVectorNormSq(
              g_, i, use_orthonormal, step, variable_count);
          step_ratio = std::sqrt(step_norm_sq / std::max(
              residual_norm_sq, std::numeric_limits<Real>::min()));
        }
        if (coupled_eta_system) {
          // Use the same persistent trust region for accepted Broyden secants
          // and rebuilt Newton/LM models. The previous max(1,|E|) cap was much
          // larger than the local DIRK neighborhood and reported |step|/|F| as
          // a trust utilization, so a valid but heavily backtracked candidate
          // could appear to exceed the trust bound by orders of magnitude.
          Real trust_radius = electric_coupling_trust_radius_(k, j, i);
          if (!(trust_radius > static_cast<Real>(0.0))
              || !std::isfinite(trust_radius)) {
            const Real input_state_norm = std::sqrt(CouplingVectorNormSq(
                g_, i, use_orthonormal, input_e, variable_count));
            trust_radius = static_cast<Real>(0.125)
                * std::max(static_cast<Real>(1.0), input_state_norm);
            electric_coupling_trust_radius_(k, j, i) = trust_radius;
          }
          const Real step_norm = std::sqrt(std::max(
              step_norm_sq, static_cast<Real>(0.0)));
          if (step_norm > trust_radius) {
            const Real scale = trust_radius / step_norm;
            for (int n = 0; n < variable_count; ++n) step[n] *= scale;
            step_norm_sq = SQR(trust_radius);
          }
          step_ratio = std::sqrt(std::max(
              step_norm_sq, static_cast<Real>(0.0))) / trust_radius;
        } else if (step_ratio > maximum_step_ratio) {
          const Real scale = maximum_step_ratio / step_ratio;
          for (int n = 0; n < variable_count; ++n) step[n] *= scale;
          step_ratio = maximum_step_ratio;
        }

        Real next_trial[4] = {};
        for (int n = 0; n < variable_count; ++n) {
          const Real base_state = initial_picard_secant
              ? electric_coupling_best_state_(n, k, j, i) : input_e[n];
          const Real base_residual = initial_picard_secant
              ? electric_coupling_best_residual_(n, k, j, i) : residual[n];
          next_trial[n] = base_state + step[n];
          electric_coupling_state_prev_(n, k, j, i) = base_state;
          electric_coupling_residual_prev_(n, k, j, i) = base_residual;
        }
        StoreCouplingTrial(ecc_state, k, j, i, coupling_map,
                           use_orthonormal, next_trial, solver_scale,
                           solver_offset,
                           variable_count,
                           eta_ohm, eta_range, electric_coupling_eta_trial_);
        for (int row = 0; row < variable_count; ++row) {
          for (int col = 0; col < variable_count; ++col) {
            electric_coupling_inverse_jacobian_(4 * row + col, k, j, i) =
                inverse_jacobian[row][col];
          }
        }
        electric_coupling_history_valid_(k, j, i) = 1.0;
        if (current_is_best
            || (strict_resistive_grmhd && !coupled_eta_system)) {
          for (int n = 0; n < variable_count; ++n) {
            electric_coupling_best_step_(n, k, j, i) = next_trial[n]
                - electric_coupling_best_state_(n, k, j, i);
          }
          electric_coupling_trial_scale_(k, j, i) = 1.0;
        }
        diag_imex_coupling_step_ratio_max = std::max(
            diag_imex_coupling_step_ratio_max, step_ratio);
        if (std::abs(step_ratio - 1.0) > static_cast<Real>(1.0e-3)) {
          ++quasinewton_cells;
          diag_imex_coupling_quasinewton_count += 1.0;
        }
      }
    }
  }
  return quasinewton_cells;
}

void FieldDiffusion::AppendIMEXCouplingFailureDiagnostics(
    const AthenaArray<Real> &mapped_prim,
    const AthenaArray<Real> &mapped_ecc, std::ostream &os) {
  if (!FullResistiveGRMHDEnabled()) return;

  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  Real max_merit = -1.0;
  int max_k = -1;
  int max_j = -1;
  int max_i = -1;
  Real max_input[4] = {};
  Real max_mapped[4] = {};
  Real max_residual[4] = {};

  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
      } else {
        pco->CellMetric(k, j, pmb->is, pmb->ie, g_, gi_);
      }
#else
      LoadFlatMetric(pmb->is, pmb->ie, g_, gi_);
#endif
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real effective_eta_anom = AnomalousCoefficient(i);
        if (!UseElectricHydroClosureCell(
                pmb->pfield->bcc, k, j, i,
                mapped_prim(IDN, k, j, i), mapped_prim(IPR, k, j, i))) {
          continue;
        }
        CouplingOrthonormalMap map;
        if (strict_resistive_grmhd
            && !BuildCouplingOrthonormalMap(g_, i, &map)) {
          continue;
        }
        Real input_coordinate[3];
        Real mapped_coordinate[3];
        const bool solve_eta = strict_resistive_grmhd
            && effective_eta_anom > static_cast<Real>(0.0)
            && eta_anom_use_stage_conduction_current
            && electric_coupling_eta_simultaneous_(k, j, i)
                > static_cast<Real>(0.5);
        const int variable_count = solve_eta ? 4 : 3;
        Real input[4] = {};
        Real mapped[4] = {};
        Real residual[4] = {};
        for (int n = 0; n < 3; ++n) {
          input_coordinate[n] = electric_coupling_input_(n, k, j, i);
          mapped_coordinate[n] = mapped_ecc(IB1 + n, k, j, i);
        }
        if (strict_resistive_grmhd) {
          ContravariantToCouplingOrthonormal(map, input_coordinate, input);
          ContravariantToCouplingOrthonormal(map, mapped_coordinate, mapped);
        } else {
          for (int n = 0; n < 3; ++n) {
            input[n] = input_coordinate[n];
            mapped[n] = mapped_coordinate[n];
          }
        }
        if (solve_eta) {
          input[3] = electric_coupling_input_(3, k, j, i);
          mapped[3] = std::min(
              std::max((etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i)
                            - eta_ohm) / effective_eta_anom,
                       static_cast<Real>(0.0)),
              static_cast<Real>(1.0));
        }
        for (int n = 0; n < variable_count; ++n) {
          residual[n] = mapped[n] - input[n];
        }
        const Real input_norm_sq = CouplingVectorNormSq(
            g_, i, strict_resistive_grmhd, input);
        const Real mapped_norm_sq = CouplingVectorNormSq(
            g_, i, strict_resistive_grmhd, mapped);
        const Real state_scale = std::max(
            static_cast<Real>(1.0),
            std::max(std::sqrt(input_norm_sq), std::sqrt(mapped_norm_sq)));
        const Real electric_merit = strict_resistive_grmhd
            ? StrictElectricFixedPointResidual(
                  g_, i, input_coordinate, mapped_coordinate)
            : std::max(std::max(std::abs(residual[0]), std::abs(residual[1])),
                       std::abs(residual[2])) / state_scale;
        const Real merit = solve_eta
            ? std::max(electric_merit, std::abs(residual[3]))
            : electric_merit;
        if (!std::isfinite(merit) || merit <= max_merit) continue;
        max_merit = merit;
        max_k = k;
        max_j = j;
        max_i = i;
        for (int n = 0; n < variable_count; ++n) {
          max_input[n] = input[n];
          max_mapped[n] = mapped[n];
          max_residual[n] = residual[n];
        }
      }
    }
  }

  if (max_i < 0) return;
#if GENERAL_RELATIVITY
  if (UseFlatMetricShortcut()) {
    LoadFlatMetric(max_i, max_i, g_, gi_);
  } else {
    pco->CellMetric(max_k, max_j, max_i, max_i, g_, gi_);
  }
#else
  LoadFlatMetric(max_i, max_i, g_, gi_);
#endif
  const Real diagnostic_alpha = std::sqrt(-1.0 / gi_(I00, max_i));
  const Real diagnostic_gamma = SpatialGamma(
      g_, max_i, mapped_prim(IVX, max_k, max_j, max_i),
      mapped_prim(IVY, max_k, max_j, max_i),
      mapped_prim(IVZ, max_k, max_j, max_i));
  Real max_cons_delta = 0.0;
  for (int n = 0; n < NHYDRO; ++n) {
    const Real before = electric_coupling_cons_before_(n, max_k, max_j, max_i);
    const Real after = electric_stage_cons_tmp_(n, max_k, max_j, max_i);
    const Real scale = std::max(
        static_cast<Real>(1.0), std::max(std::abs(before), std::abs(after)));
    max_cons_delta = std::max(max_cons_delta, std::abs(after - before) / scale);
  }
  os << "electric_max_location=(k,j,i)=(" << max_k << "," << max_j << ","
     << max_i << "), merit=" << max_merit << '\n'
     << "electric_max_local=(input1,input2,input3,mapped1,mapped2,mapped3,"
        "residual1,residual2,residual3)=("
     << max_input[0] << "," << max_input[1] << "," << max_input[2] << ","
     << max_mapped[0] << "," << max_mapped[1] << "," << max_mapped[2] << ","
     << max_residual[0] << "," << max_residual[1] << "," << max_residual[2]
     << ")\n"
     << "electric_max_best=(valid,norm,trial_scale,history_valid,eta_residual,"
        "eta_trial)=("
     << electric_coupling_best_valid_(max_k, max_j, max_i) << ","
     << electric_coupling_best_norm_(max_k, max_j, max_i) << ","
     << electric_coupling_trial_scale_(max_k, max_j, max_i) << ","
     << electric_coupling_history_valid_(max_k, max_j, max_i) << ","
     << electric_stage_eta_prev_(max_k, max_j, max_i) << ","
     << electric_coupling_eta_trial_(max_k, max_j, max_i) << ")\n"
     << "electric_max_best_vectors=(state1,state2,state3,state_eta,residual1,"
        "residual2,residual3,residual_eta,step1,step2,step3,step_eta)=("
     << electric_coupling_best_state_(0, max_k, max_j, max_i) << ","
     << electric_coupling_best_state_(1, max_k, max_j, max_i) << ","
     << electric_coupling_best_state_(2, max_k, max_j, max_i) << ","
     << electric_coupling_best_state_(3, max_k, max_j, max_i) << ","
     << electric_coupling_best_residual_(0, max_k, max_j, max_i) << ","
     << electric_coupling_best_residual_(1, max_k, max_j, max_i) << ","
     << electric_coupling_best_residual_(2, max_k, max_j, max_i) << ","
     << electric_coupling_best_residual_(3, max_k, max_j, max_i) << ","
     << electric_coupling_best_step_(0, max_k, max_j, max_i) << ","
     << electric_coupling_best_step_(1, max_k, max_j, max_i) << ","
     << electric_coupling_best_step_(2, max_k, max_j, max_i) << ","
     << electric_coupling_best_step_(3, max_k, max_j, max_i) << ")\n"
     << "electric_max_inverse_jacobian=(";
  for (int n = 0; n < 16; ++n) {
    if (n != 0) os << ",";
    os << electric_coupling_inverse_jacobian_(n, max_k, max_j, max_i);
  }
  os << ")\n"
     << "electric_max_stage=(index,implicit_dt,alpha,gamma,rhoe)=("
     << electric_stage_index_ << ","
     << electric_stage_implicit_weight_ * pmb->pmy_mesh->dt << ","
     << diagnostic_alpha << "," << diagnostic_gamma << ","
     << rhoe_cc(max_k, max_j, max_i) << ")\n"
     << "electric_max_metric=(g11,g12,g13,g22,g23,g33,gi00,gi01,gi02,gi03)=("
     << g_(I11, max_i) << "," << g_(I12, max_i) << "," << g_(I13, max_i) << ","
     << g_(I22, max_i) << "," << g_(I23, max_i) << "," << g_(I33, max_i) << ","
     << gi_(I00, max_i) << "," << gi_(I01, max_i) << "," << gi_(I02, max_i) << ","
     << gi_(I03, max_i) << ")\n"
     << "electric_max_stage_base_target=(base1,base2,base3,target1,target2,target3)=("
     << electric_ssp2_base_(IB1, max_k, max_j, max_i) << ","
     << electric_ssp2_base_(IB2, max_k, max_j, max_i) << ","
     << electric_ssp2_base_(IB3, max_k, max_j, max_i) << ","
     << etarget_cc_(IB1, max_k, max_j, max_i) << ","
     << etarget_cc_(IB2, max_k, max_j, max_i) << ","
     << etarget_cc_(IB3, max_k, max_j, max_i) << ")\n"
     << "electric_max_trigger=(alpha,smooth,eta_cap_ratio,rho_floor,pgas_floor)=("
     << eta_trigger_alpha_cc(max_k, max_j, max_i) << ","
     << eta_trigger_smooth_cc(max_k, max_j, max_i) << ","
     << eta_cap_ratio_cc(max_k, max_j, max_i) << ","
     << DensityFloorLocal(max_i) << "," << PressureFloorLocal(max_i) << ")\n"
     << "electric_max_cons_repair=(relative_max,before_D,before_E,before_M1,before_M2,"
        "before_M3,after_D,after_E,after_M1,after_M2,after_M3)=("
     << max_cons_delta << ","
     << electric_coupling_cons_before_(IDN, max_k, max_j, max_i) << ","
     << electric_coupling_cons_before_(IEN, max_k, max_j, max_i) << ","
     << electric_coupling_cons_before_(IM1, max_k, max_j, max_i) << ","
     << electric_coupling_cons_before_(IM2, max_k, max_j, max_i) << ","
     << electric_coupling_cons_before_(IM3, max_k, max_j, max_i) << ","
     << electric_stage_cons_tmp_(IDN, max_k, max_j, max_i) << ","
     << electric_stage_cons_tmp_(IEN, max_k, max_j, max_i) << ","
     << electric_stage_cons_tmp_(IM1, max_k, max_j, max_i) << ","
     << electric_stage_cons_tmp_(IM2, max_k, max_j, max_i) << ","
     << electric_stage_cons_tmp_(IM3, max_k, max_j, max_i) << ")\n"
     << "electric_max_primitives=(rho,pgas,u1,u2,u3)=("
     << mapped_prim(IDN, max_k, max_j, max_i) << ","
     << mapped_prim(IPR, max_k, max_j, max_i) << ","
     << mapped_prim(IVX, max_k, max_j, max_i) << ","
     << mapped_prim(IVY, max_k, max_j, max_i) << ","
     << mapped_prim(IVZ, max_k, max_j, max_i) << ")\n"
     << "electric_max_coordinate_fields=(B1,B2,B3,E1,E2,E3,eta)=("
     << pmb->pfield->bcc(IB1, max_k, max_j, max_i) << ","
     << pmb->pfield->bcc(IB2, max_k, max_j, max_i) << ","
     << pmb->pfield->bcc(IB3, max_k, max_j, max_i) << ","
     << mapped_ecc(IB1, max_k, max_j, max_i) << ","
     << mapped_ecc(IB2, max_k, max_j, max_i) << ","
     << mapped_ecc(IB3, max_k, max_j, max_i) << ","
     << etaB(FieldDiffusion::DiffProcess::ohmic, max_k, max_j, max_i)
     << ")\n"
     << "electric_max_coordinates=(x1,x2,x3)=("
     << pco->x1v(max_i) << "," << pco->x2v(max_j) << "," << pco->x3v(max_k)
     << ")" << std::endl;
  // Failure-only output locates inadmissible C2P trials separately from the
  // largest electric residual, which can belong to a different cell.
  const Real repair_tolerance = std::max(
      static_cast<Real>(64.0) * std::numeric_limits<Real>::epsilon(),
      electric_recovery_tol);
  int repaired_count = 0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real effective_eta_anom = AnomalousCoefficient(i);
        if (!UseElectricHydroClosureCell(
                pmb->pfield->bcc, k, j, i,
                mapped_prim(IDN, k, j, i), mapped_prim(IPR, k, j, i))) continue;
        Real relative_max = 0.0;
        bool repaired = false;
        for (int n = 0; n < NHYDRO; ++n) {
          const Real before = electric_coupling_cons_before_(n, k, j, i);
          const Real after = electric_stage_cons_tmp_(n, k, j, i);
          if (!std::isfinite(before) || !std::isfinite(after)) {
            repaired = true;
            continue;
          }
          const Real scale = std::max(
              static_cast<Real>(1.0), std::max(std::abs(before), std::abs(after)));
          const Real relative = std::abs(after-before)/scale;
          relative_max = std::max(relative_max, relative);
          repaired = repaired || relative > repair_tolerance;
        }
        if (!repaired) continue;
        ++repaired_count;
        if (repaired_count > 8) continue;
        os << "conserved_repair_location=(k,j,i,x1,x2,x3,relative_max,tolerance)=("
           << k << "," << j << "," << i << "," << pco->x1v(i) << ","
           << pco->x2v(j) << "," << pco->x3v(k) << "," << relative_max
           << "," << repair_tolerance << ")\n";
        for (int n = 0; n < NHYDRO; ++n) {
          os << "conserved_repair_component=(n,before,after)=(" << n << ","
             << electric_coupling_cons_before_(n, k, j, i) << ","
             << electric_stage_cons_tmp_(n, k, j, i) << ")\n";
        }
        os << "conserved_repair_primitives=(rho,pgas,u1,u2,u3,rho_floor,pgas_floor)=("
           << mapped_prim(IDN, k, j, i) << "," << mapped_prim(IPR, k, j, i) << ","
           << mapped_prim(IVX, k, j, i) << "," << mapped_prim(IVY, k, j, i) << ","
           << mapped_prim(IVZ, k, j, i) << "," << DensityFloorLocal(i) << ","
           << PressureFloorLocal(i) << ")\n";
#if GENERAL_RELATIVITY
        if (UseFlatMetricShortcut()) {
          LoadFlatMetric(i, i, g_, gi_);
        } else {
          pco->CellMetric(k, j, i, i, g_, gi_);
        }
#else
        LoadFlatMetric(i, i, g_, gi_);
#endif
        os << "conserved_repair_metric=(g11,g12,g13,g22,g23,g33,gi00,gi01,gi02,gi03)=("
           << g_(I11, i) << "," << g_(I12, i) << "," << g_(I13, i) << ","
           << g_(I22, i) << "," << g_(I23, i) << "," << g_(I33, i) << ","
           << gi_(I00, i) << "," << gi_(I01, i) << "," << gi_(I02, i) << ","
           << gi_(I03, i) << ")\n"
           << "conserved_repair_fields=(B1,B2,B3,inputE1,inputE2,inputE3,mappedE1,mappedE2,mappedE3)=("
           << pmb->pfield->bcc(IB1, k, j, i) << ","
           << pmb->pfield->bcc(IB2, k, j, i) << ","
           << pmb->pfield->bcc(IB3, k, j, i) << ","
           << electric_coupling_input_(IB1, k, j, i) << ","
           << electric_coupling_input_(IB2, k, j, i) << ","
           << electric_coupling_input_(IB3, k, j, i) << ","
           << mapped_ecc(IB1, k, j, i) << ","
           << mapped_ecc(IB2, k, j, i) << ","
           << mapped_ecc(IB3, k, j, i) << ")\n"
           << "conserved_repair_stage=(index,implicit_dt,base1,base2,base3,eta,eta_reference,trigger,mode)=("
           << electric_stage_index_ << ","
           << electric_stage_implicit_weight_ * pmb->pmy_mesh->dt << ","
           << electric_ssp2_base_(IB1, k, j, i) << ","
           << electric_ssp2_base_(IB2, k, j, i) << ","
           << electric_ssp2_base_(IB3, k, j, i) << ","
           << etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) << ","
           << electric_stage_eta_reference_(k, j, i) << ","
           << eta_trigger_smooth_cc(k, j, i) << ","
           << electric_coupling_eta_simultaneous_(k, j, i) << ")\n"
           << "conserved_repair_parameters=(gamma,eta_bg,eta_anom,alpha_crit,alpha_width,rho_crit,rho_width,pgas_crit,pgas_width,total_inertia,compact_gate,stage_conduction,beta_min,recovery_tol)=("
           << pmb->peos->GetGamma() << "," << eta_ohm << ","
           << effective_eta_anom << "," << eta_alpha_crit << ","
           << eta_alpha_width << "," << eta_anom_rho_crit << ","
           << eta_anom_rho_width << "," << eta_anom_pgas_crit << ","
           << eta_anom_pgas_width << "," << eta_anom_use_total_inertia << ","
           << eta_anom_use_compact_environment_gate << ","
           << eta_anom_use_stage_conduction_current << ","
           << pmb->peos->GetMinimumBeta() << "," << electric_recovery_tol << ")\n";
      }
    }
  }
  os << "conserved_repair_summary=(cells,printed_limit)=(" << repaired_count
     << ",8)" << std::endl;
}

Real FieldDiffusion::UpdateElectricField(AthenaArray<Real> &ecc,
                                         AthenaArray<Real> &ecc_fl_div,
                                         const Real wght) {
  if (!field_diffusion_defined) return 0.0;
  const Real effective_eta_anom = AnomalousCoefficient();
  MeshBlock *pmb = pmy_block;
  Field *pf = pmb->pfield;
  Coordinates *pco = pmb->pcoord;
  const AthenaArray<Real> &bcc = pf->bcc;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;
  Real implicit_dt = electric_stage_implicit_weight_ * pmb->pmy_mesh->dt;
  Real implicit_theta = electric_stage_implicit_theta_;
  if (UseFlatMetricShortcut() && !(electric_hydro_coupling)) {
    implicit_dt = wght;
    implicit_theta = 1.0;
  }

  if (wght <= 0.0 && implicit_dt <= 0.0) {
    ecc_fl_div.ZeroClear();
    return 0.0;
  }

  const Real stage_wght = std::max(electric_stage_total_weight_, wght);
  const bool flat_metric = UseFlatMetricShortcut();
  const int tableau_stage_count = ElectricARS222IMEXEnabled() ? 2 : 4;
  const bool use_stage_tableau_imex =
      (FullResistiveGRMHDEnabled()
      && electric_stage_index_ >= 1
      && electric_stage_index_ <= tableau_stage_count);
  if (use_stage_tableau_imex) {
    bool missing_stage_cache = !electric_stage_explicit_valid_;
    if (ElectricARS222IMEXEnabled()) {
      missing_stage_cache = missing_stage_cache
          || (electric_stage_index_ == 2
              && (!electric_ssp2_rhs_first_valid_
                  || !electric_ssp2_stiff_first_valid_));
    } else {
      missing_stage_cache = missing_stage_cache
          || (electric_stage_index_ == 2 && !electric_ssp2_stiff_first_valid_)
          || (electric_stage_index_ == 3
              && (!electric_ssp2_stiff_first_valid_
                  || !electric_ssp2_stiff_second_valid_))
          || (electric_stage_index_ == 4
              && (!electric_ssp2_rhs_first_valid_
                  || !electric_ssp2_rhs_second_valid_));
    }
    if (missing_stage_cache) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion::UpdateElectricField" << std::endl
          << (ElectricARS222IMEXEnabled() ? "ARS(2,2,2)" : "SSP2(3,3,2)")
          << " stage " << electric_stage_index_
          << " is missing a required earlier-stage RHS/source cache." << std::endl;
      ATHENA_ERROR(msg);
    }
  }
  const AthenaArray<Real> &explicit_state =
      (use_stage_tableau_imex && electric_stage_state_valid_)
          ? electric_stage_state_prev_
          : ecc;
  if (!use_stage_tableau_imex) {
    ComputeElectricExplicitRHS(explicit_state, electric_stage_rhs_curr_);
  }
  const bool use_stage_rhs_blend = (!use_stage_tableau_imex
      && electric_stage_rhs_blend_enabled_
      && !flat_metric && electric_hydro_coupling
      && electric_stage_beta_ > static_cast<Real>(0.0)
      && effective_eta_anom <= static_cast<Real>(0.0));
  const bool use_stage_anom_conductivity_blend =
      (!use_stage_tableau_imex
      && electric_stage_anom_conductivity_blend_enabled_
      && !flat_metric && electric_hydro_coupling
      && electric_stage_beta_ > static_cast<Real>(0.0)
      && effective_eta_anom > static_cast<Real>(0.0));
#if GENERAL_RELATIVITY
  if (flat_metric) {
    LoadFlatMetric(il, iu, g_, gi_);
  }
#endif
  Real max_electric_delta = 0.0;
  Real max_current_delta = 0.0;
  Real max_eta_equation_residual = 0.0;
  const bool monitor_current_closure = use_stage_tableau_imex
      && strict_resistive_grmhd
      && effective_eta_anom > static_cast<Real>(0.0)
      && eta_anom_use_stage_conduction_current
      && electric_stage_index_ <= 3;
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#if GENERAL_RELATIVITY
      if (!flat_metric) pco->CellMetric(k, j, il, iu, g_, gi_);
#endif
#pragma omp simd reduction(max : max_electric_delta) \
  reduction(max : max_current_delta) reduction(max : max_eta_equation_residual)
      for (int i = il; i <= iu; ++i) {
        const Real effective_eta_anom = AnomalousCoefficient(i);
        const Real old1 = ecc(IB1, k, j, i);
        const Real old2 = ecc(IB2, k, j, i);
        const Real old3 = ecc(IB3, k, j, i);
        const Real old_jc1 = jcon_cc(IB1, k, j, i);
        const Real old_jc2 = jcon_cc(IB2, k, j, i);
        const Real old_jc3 = jcon_cc(IB3, k, j, i);
        const Real old_jc_sq = jcon_sq_cc(k, j, i);
        const bool use_stage_prim = use_stage_tableau_imex && electric_stage_prim_valid_;
        const Real uu1 = use_stage_prim
            ? electric_stage_u_prev_(IB1, k, j, i)
            : pmb->phydro->w(IVX, k, j, i);
        const Real uu2 = use_stage_prim
            ? electric_stage_u_prev_(IB2, k, j, i)
            : pmb->phydro->w(IVY, k, j, i);
        const Real uu3 = use_stage_prim
            ? electric_stage_u_prev_(IB3, k, j, i)
            : pmb->phydro->w(IVZ, k, j, i);

        Real alpha = 1.0;
        Real beta1 = 0.0, beta2 = 0.0, beta3 = 0.0;
        Real gamma = 1.0;
#if GENERAL_RELATIVITY
        gamma = SpatialGamma(g_, i, uu1, uu2, uu3);
        alpha = std::sqrt(-1.0 / gi_(I00, i));
        beta1 = alpha * alpha * gi_(I01, i);
        beta2 = alpha * alpha * gi_(I02, i);
        beta3 = alpha * alpha * gi_(I03, i);
#else
        gamma = std::sqrt(1.0 + SQR(uu1) + SQR(uu2) + SQR(uu3));
#endif
        const Real v1 = uu1 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
        const Real v2 = uu2 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
        const Real v3 = uu3 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
        const Real rhoe = use_stage_tableau_imex
            ? electric_explicit_rhoe_(k, j, i) : rhoe_cc(k, j, i);
        const bool active_cell = UseResistiveEvolutionCell(bcc, k, j, i);
        if (!active_cell || !std::isfinite(rhoe)) {
          const Real invalid_state = strict_resistive_grmhd
              ? std::numeric_limits<Real>::quiet_NaN() : 0.0;
          ecc_fl_div(IB1, k, j, i) = 0.0;
          ecc_fl_div(IB2, k, j, i) = 0.0;
          ecc_fl_div(IB3, k, j, i) = 0.0;
          ecc(IB1, k, j, i) = strict_resistive_grmhd
              ? invalid_state : etarget_cc_(IB1, k, j, i);
          ecc(IB2, k, j, i) = strict_resistive_grmhd
              ? invalid_state : etarget_cc_(IB2, k, j, i);
          ecc(IB3, k, j, i) = strict_resistive_grmhd
              ? invalid_state : etarget_cc_(IB3, k, j, i);
          jcon_cc(IB1, k, j, i) = invalid_state;
          jcon_cc(IB2, k, j, i) = invalid_state;
          jcon_cc(IB3, k, j, i) = invalid_state;
          jcon_sq_cc(k, j, i) = invalid_state;
          continue;
        }

        Real explicit_v1 = v1;
        Real explicit_v2 = v2;
        Real explicit_v3 = v3;
        if (use_stage_tableau_imex) {
          const Real explicit_uu1 = electric_explicit_u_(IB1, k, j, i);
          const Real explicit_uu2 = electric_explicit_u_(IB2, k, j, i);
          const Real explicit_uu3 = electric_explicit_u_(IB3, k, j, i);
#if GENERAL_RELATIVITY
          const Real explicit_gamma =
              SpatialGamma(g_, i, explicit_uu1, explicit_uu2, explicit_uu3);
#else
          const Real explicit_gamma = std::sqrt(1.0 + SQR(explicit_uu1)
                                               + SQR(explicit_uu2)
                                               + SQR(explicit_uu3));
#endif
          explicit_v1 = explicit_uu1
              / std::max(explicit_gamma, static_cast<Real>(TINY_NUMBER));
          explicit_v2 = explicit_uu2
              / std::max(explicit_gamma, static_cast<Real>(TINY_NUMBER));
          explicit_v3 = explicit_uu3
              / std::max(explicit_gamma, static_cast<Real>(TINY_NUMBER));
        }
        Real src1 = -alpha * rhoe * explicit_v1 + rhoe * beta1;
        Real src2 = -alpha * rhoe * explicit_v2 + rhoe * beta2;
        Real src3 = -alpha * rhoe * explicit_v3 + rhoe * beta3;
        if (use_stage_tableau_imex) {
          // ecc=E_normal/alpha is integrated with Athena++'s sqrt(-g) cell
          // volume. Dividing -sqrt(gamma)(alpha J^i-q beta^i) by sqrt(-g)
          // gives -J^i+q beta^i/alpha. The stiff conduction part below already
          // has the required alpha through lambda=dt*alpha*Gamma/eta.
          src1 = -rhoe * explicit_v1 + rhoe * beta1 / alpha;
          src2 = -rhoe * explicit_v2 + rhoe * beta2 / alpha;
          src3 = -rhoe * explicit_v3 + rhoe * beta3 / alpha;
        }
        Real prev1 = old1;
        Real prev2 = old2;
        Real prev3 = old3;
        if (use_stage_tableau_imex && electric_stage_state_valid_) {
          prev1 = electric_stage_state_prev_(IB1, k, j, i);
          prev2 = electric_stage_state_prev_(IB2, k, j, i);
          prev3 = electric_stage_state_prev_(IB3, k, j, i);
        }
        electric_stage_src_curr_(IB1, k, j, i) = src1;
        electric_stage_src_curr_(IB2, k, j, i) = src2;
        electric_stage_src_curr_(IB3, k, j, i) = src3;
        const Real eta_raw = etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i);
        // The strict contract must not turn an invalid callback coefficient
        // into a different physical model by silently applying abs(eta).
        const Real eta_current = strict_resistive_grmhd ? eta_raw : std::abs(eta_raw);
        // Keep relaxation, AP weights, and Ohm closure on the same stage state.
        Real eta = eta_current;
        if (use_stage_anom_conductivity_blend && electric_stage_eta_valid_) {
          const Real eta_prev = std::max(electric_stage_eta_prev_(k, j, i),
                                         static_cast<Real>(TINY_NUMBER));
          const Real sigma_theta = std::min(std::max(implicit_theta,
                                                     static_cast<Real>(0.5)),
                                            static_cast<Real>(1.0));
          const Real inv_eta_eff = sigma_theta
                                 / std::max(eta_current,
                                            static_cast<Real>(TINY_NUMBER))
                                 + (static_cast<Real>(1.0)-sigma_theta)
                                 / eta_prev;
          eta = static_cast<Real>(1.0)
              / std::max(inv_eta_eff, static_cast<Real>(TINY_NUMBER));
        }
        Real new1 = old1;
        Real new2 = old2;
        Real new3 = old3;
        Real eta_equation_residual = 0.0;
        Real rhs1 = electric_stage_rhs_curr_(IB1, k, j, i);
        Real rhs2 = electric_stage_rhs_curr_(IB2, k, j, i);
        Real rhs3 = electric_stage_rhs_curr_(IB3, k, j, i);
        if ((use_stage_rhs_blend || use_stage_anom_conductivity_blend)
            && electric_stage_rhs_valid_) {
          const Real rhs_theta = std::min(std::max(implicit_theta,
                                                   static_cast<Real>(0.5)),
                                          static_cast<Real>(1.0));
          if (use_stage_rhs_blend) {
            rhs1 = rhs_theta * rhs1
                 + (1.0 - rhs_theta) * electric_stage_rhs_prev_(IB1, k, j, i);
            rhs2 = rhs_theta * rhs2
                 + (1.0 - rhs_theta) * electric_stage_rhs_prev_(IB2, k, j, i);
            rhs3 = rhs_theta * rhs3
                 + (1.0 - rhs_theta) * electric_stage_rhs_prev_(IB3, k, j, i);
          }
          src1 = rhs_theta * src1
               + (1.0 - rhs_theta) * electric_stage_src_prev_(IB1, k, j, i);
          src2 = rhs_theta * src2
               + (1.0 - rhs_theta) * electric_stage_src_prev_(IB2, k, j, i);
          src3 = rhs_theta * src3
               + (1.0 - rhs_theta) * electric_stage_src_prev_(IB3, k, j, i);
        }

        if (use_stage_tableau_imex) {
          const Real rhs_tot1 = rhs1 + src1
                              + electric_clean_fl_div_(IB1, k, j, i);
          const Real rhs_tot2 = rhs2 + src2
                              + electric_clean_fl_div_(IB2, k, j, i);
          const Real rhs_tot3 = rhs3 + src3
                              + electric_clean_fl_div_(IB3, k, j, i);
          const Real dt = pmb->pmy_mesh->dt;
          Real base1 = electric_ssp2_base_(IB1, k, j, i);
          Real base2 = electric_ssp2_base_(IB2, k, j, i);
          Real base3 = electric_ssp2_base_(IB3, k, j, i);
          if (!electric_stage_base_valid_) {
            base1 = electric_stage_state_prev_(IB1, k, j, i);
            base2 = electric_stage_state_prev_(IB2, k, j, i);
            base3 = electric_stage_state_prev_(IB3, k, j, i);
          }
          if (!electric_stage_base_valid_ && ElectricARS222IMEXEnabled()) {
            const Real gamma = static_cast<Real>(1.0)
                - static_cast<Real>(1.0) / std::sqrt(static_cast<Real>(2.0));
            const Real delta = static_cast<Real>(1.0)
                - static_cast<Real>(1.0) / (static_cast<Real>(2.0) * gamma);
            if (electric_stage_index_ == 1) {
              base1 += gamma * dt * rhs_tot1;
              base2 += gamma * dt * rhs_tot2;
              base3 += gamma * dt * rhs_tot3;
              electric_ssp2_rhs_first_(IB1, k, j, i) = rhs_tot1;
              electric_ssp2_rhs_first_(IB2, k, j, i) = rhs_tot2;
              electric_ssp2_rhs_first_(IB3, k, j, i) = rhs_tot3;
            } else {
              // Starting from Y_2=U_n+gamma(F_1+G_2), construct the
              // off-diagonal base of the final GSA stage Y_3.
              base1 += dt * ((delta - gamma)
                                 * electric_ssp2_rhs_first_(IB1, k, j, i)
                             + (static_cast<Real>(1.0) - delta) * rhs_tot1
                             + (static_cast<Real>(1.0) - 2.0 * gamma)
                                 * electric_ssp2_stiff_first_(IB1, k, j, i));
              base2 += dt * ((delta - gamma)
                                 * electric_ssp2_rhs_first_(IB2, k, j, i)
                             + (static_cast<Real>(1.0) - delta) * rhs_tot2
                             + (static_cast<Real>(1.0) - 2.0 * gamma)
                                 * electric_ssp2_stiff_first_(IB2, k, j, i));
              base3 += dt * ((delta - gamma)
                                 * electric_ssp2_rhs_first_(IB3, k, j, i)
                             + (static_cast<Real>(1.0) - delta) * rhs_tot3
                             + (static_cast<Real>(1.0) - 2.0 * gamma)
                                 * electric_ssp2_stiff_first_(IB3, k, j, i));
            }
          } else if (!electric_stage_base_valid_ && electric_stage_index_ == 2) {
            base1 += 0.5 * dt * rhs_tot1
                   - 0.25 * dt * electric_ssp2_stiff_first_(IB1, k, j, i);
            base2 += 0.5 * dt * rhs_tot2
                   - 0.25 * dt * electric_ssp2_stiff_first_(IB2, k, j, i);
            base3 += 0.5 * dt * rhs_tot3
                   - 0.25 * dt * electric_ssp2_stiff_first_(IB3, k, j, i);
            electric_ssp2_rhs_first_(IB1, k, j, i) = rhs_tot1;
            electric_ssp2_rhs_first_(IB2, k, j, i) = rhs_tot2;
            electric_ssp2_rhs_first_(IB3, k, j, i) = rhs_tot3;
          } else if (!electric_stage_base_valid_ && electric_stage_index_ == 3) {
            base1 += 0.5 * dt * rhs_tot1
                   + (dt / 3.0) * electric_ssp2_stiff_first_(IB1, k, j, i)
                   + (dt / 12.0) * electric_ssp2_stiff_second_(IB1, k, j, i);
            base2 += 0.5 * dt * rhs_tot2
                   + (dt / 3.0) * electric_ssp2_stiff_first_(IB2, k, j, i)
                   + (dt / 12.0) * electric_ssp2_stiff_second_(IB2, k, j, i);
            base3 += 0.5 * dt * rhs_tot3
                   + (dt / 3.0) * electric_ssp2_stiff_first_(IB3, k, j, i)
                   + (dt / 12.0) * electric_ssp2_stiff_second_(IB3, k, j, i);
            electric_ssp2_rhs_second_(IB1, k, j, i) = rhs_tot1;
            electric_ssp2_rhs_second_(IB2, k, j, i) = rhs_tot2;
            electric_ssp2_rhs_second_(IB3, k, j, i) = rhs_tot3;
          } else if (!electric_stage_base_valid_ && electric_stage_index_ == 4) {
            base1 += dt * (-electric_ssp2_rhs_first_(IB1, k, j, i) / 6.0
                           - electric_ssp2_rhs_second_(IB1, k, j, i) / 6.0
                           + rhs_tot1 / 3.0);
            base2 += dt * (-electric_ssp2_rhs_first_(IB2, k, j, i) / 6.0
                           - electric_ssp2_rhs_second_(IB2, k, j, i) / 6.0
                           + rhs_tot2 / 3.0);
            base3 += dt * (-electric_ssp2_rhs_first_(IB3, k, j, i) / 6.0
                           - electric_ssp2_rhs_second_(IB3, k, j, i) / 6.0
                           + rhs_tot3 / 3.0);
          }
          if (!electric_stage_base_valid_) {
            electric_ssp2_base_(IB1, k, j, i) = base1;
            electric_ssp2_base_(IB2, k, j, i) = base2;
            electric_ssp2_base_(IB3, k, j, i) = base3;
          }

          if (!ElectricARS222IMEXEnabled() && electric_stage_index_ == 4) {
            new1 = base1;
            new2 = base2;
            new3 = base3;
            // SSP2(3,3,2) is not globally stiffly accurate in its explicit
            // tableau.  Its final linear combination can therefore leave the
            // singular eta=0 state off the algebraic ideal manifold even
            // though all three DIRK stages satisfy it.  Project only the exact
            // ideal limit; every finite eta retains the unmodified tableau
            // update.
            if (eta <= static_cast<Real>(0.0)) {
              new1 = etarget_cc_(IB1, k, j, i);
              new2 = etarget_cc_(IB2, k, j, i);
              new3 = etarget_cc_(IB3, k, j, i);
            }
            ApplyElectricMagnitudeLimit(g_, i, electric_bsq_limit,
                                        bcc(IB1, k, j, i), bcc(IB2, k, j, i),
                                        bcc(IB3, k, j, i), &new1, &new2, &new3);
          }

          const bool diagonal_implicit_stage = ElectricARS222IMEXEnabled()
              ? (electric_stage_index_ <= 2) : (electric_stage_index_ <= 3);
          if (diagonal_implicit_stage) {
            new1 = base1;
            new2 = base2;
            new3 = base3;
            const bool solve_anomalous_system = strict_resistive_grmhd
                && effective_eta_anom > static_cast<Real>(0.0)
                && eta_anom_use_stage_conduction_current
                && implicit_dt > static_cast<Real>(TINY_NUMBER);
            if (solve_anomalous_system) {
              const Real bb1 = bcc(IB1, k, j, i);
              const Real bb2 = bcc(IB2, k, j, i);
              const Real bb3 = bcc(IB3, k, j, i);
              Real trigger_alpha = 0.0;
              Real trigger_smooth = 0.0;
              const Real trial_fluid_enthalpy_density =
                  eta_anom_use_total_inertia
                      ? electric_stage_wgas_prev_(k, j, i)
                      : static_cast<Real>(0.0);
              const Real trial_rest_mass_density =
                  eta_anom_rho_crit > static_cast<Real>(0.0)
                      ? electric_stage_rho_prev_(k, j, i)
                      : static_cast<Real>(0.0);
              const Real trial_gas_pressure =
                  eta_anom_pgas_crit > static_cast<Real>(0.0)
                      ? electric_stage_pgas_prev_(k, j, i)
                      : static_cast<Real>(0.0);
              const Real eta_scale = std::max(
                  std::abs(eta_ohm) + std::abs(effective_eta_anom),
                  static_cast<Real>(TINY_NUMBER));
              const bool simultaneous_eta =
                  electric_coupling_eta_simultaneous_(k, j, i)
                      > static_cast<Real>(0.5);
              if (simultaneous_eta) {
                eta = std::min(
                    std::max(electric_coupling_eta_trial_(k, j, i), eta_ohm),
                    eta_ohm + effective_eta_anom);
                AdvanceElectricLocalThetaIMEXStage(
                    g_, i, v1, v2, v3, alpha, gamma, eta,
                    0.0, implicit_dt, 1.0, 0.0, 0.0, 0.0,
                    etarget_cc_(IB1, k, j, i), etarget_cc_(IB2, k, j, i),
                    etarget_cc_(IB3, k, j, i), bb1, bb2, bb3, 0.0,
                    base1, base2, base3, &new1, &new2, &new3);
                // Both components of the four-variable map use the same input
                // state: E maps through the DIRK Ohm solve, while eta maps
                // through eta_model(E,u(E)).
                const Real inv_implicit_dt =
                    static_cast<Real>(1.0) / implicit_dt;
                const Real input_j1 = -(old1 - base1) * inv_implicit_dt;
                const Real input_j2 = -(old2 - base2) * inv_implicit_dt;
                const Real input_j3 = -(old3 - base3) * inv_implicit_dt;
                const Real input_j_sq = ConductionCurrentInvariant(
                    g_, i, gamma, v1, v2, v3,
                    input_j1, input_j2, input_j3);
                const Real input_b_sq =
                    electric_geometry::ComputeComovingMagneticInvariant(
                        g_(I11, i), g_(I12, i), g_(I13, i), g_(I22, i),
                        g_(I23, i), g_(I33, i), alpha, gamma, v1, v2, v3,
                        old1, old2, old3, bb1, bb2, bb3);
                const AnomalousEtaEvaluation input_closure =
                    EvaluateAnomalousEtaClosure(
                        input_j_sq, input_b_sq, trial_fluid_enthalpy_density,
                        trial_rest_mass_density, trial_gas_pressure,
                        eta_anom_use_total_inertia, eta_ohm, effective_eta_anom,
                        eta_alpha_crit, eta_alpha_width,
                        eta_anom_rho_crit, eta_anom_rho_width,
                        eta_anom_pgas_crit, eta_anom_pgas_width,
                        eta_anom_use_compact_environment_gate);
                eta_equation_residual =
                    std::abs(input_closure.eta_model - eta) / eta_scale;
                etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) =
                    input_closure.eta_model;
                eta_trigger_alpha_cc(k, j, i) = input_closure.trigger_alpha;
                eta_trigger_smooth_cc(k, j, i) = input_closure.trigger_smooth;
                eta_cap_ratio_cc(k, j, i) = 1.0;
              } else {
                const Real inv_implicit_dt =
                    static_cast<Real>(1.0) / implicit_dt;
                const Real input_j1 = -(old1 - base1) * inv_implicit_dt;
                const Real input_j2 = -(old2 - base2) * inv_implicit_dt;
                const Real input_j3 = -(old3 - base3) * inv_implicit_dt;
                const Real input_j_sq = ConductionCurrentInvariant(
                    g_, i, gamma, v1, v2, v3,
                    input_j1, input_j2, input_j3);
                const Real input_b_sq =
                    electric_geometry::ComputeComovingMagneticInvariant(
                        g_(I11, i), g_(I12, i), g_(I13, i), g_(I22, i),
                        g_(I23, i), g_(I33, i), alpha, gamma, v1, v2, v3,
                        old1, old2, old3, bb1, bb2, bb3);
                const AnomalousEtaEvaluation input_closure =
                    EvaluateAnomalousEtaClosure(
                        input_j_sq, input_b_sq, trial_fluid_enthalpy_density,
                        trial_rest_mass_density, trial_gas_pressure,
                        eta_anom_use_total_inertia, eta_ohm, effective_eta_anom,
                        eta_alpha_crit, eta_alpha_width,
                        eta_anom_rho_crit, eta_anom_rho_width,
                        eta_anom_pgas_crit, eta_anom_pgas_width,
                        eta_anom_use_compact_environment_gate);
                const Real eta_model = input_closure.eta_model;
                const Real coupling_mode =
                    electric_coupling_eta_simultaneous_(k, j, i);
                if (CouplingConstitutiveHomotopyActive(coupling_mode)) {
                  const Real homotopy_fraction =
                      CouplingConstitutiveHomotopyFraction(coupling_mode);
                  const Real eta_reference = std::min(
                      std::max(electric_stage_eta_reference_(k, j, i),
                               eta_ohm),
                      eta_ohm + effective_eta_anom);
                  eta = eta_reference
                      + homotopy_fraction * (eta_model - eta_reference);
                } else {
                  eta = eta_model;
                }
                AdvanceElectricLocalThetaIMEXStage(
                    g_, i, v1, v2, v3, alpha, gamma, eta,
                    0.0, implicit_dt, 1.0, 0.0, 0.0, 0.0,
                    etarget_cc_(IB1, k, j, i), etarget_cc_(IB2, k, j, i),
                    etarget_cc_(IB3, k, j, i), bb1, bb2, bb3, 0.0,
                    base1, base2, base3, &new1, &new2, &new3);
                eta_equation_residual =
                    std::abs(eta_model - eta) / eta_scale;
                electric_coupling_eta_trial_(k, j, i) = eta;
                etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = eta;
                eta_trigger_alpha_cc(k, j, i) = input_closure.trigger_alpha;
                eta_trigger_smooth_cc(k, j, i) = input_closure.trigger_smooth;
                eta_cap_ratio_cc(k, j, i) = 1.0;
              }
            } else {
              // Solve only the diagonal DIRK term; base already contains every
              // explicit and earlier-stage source contribution from the tableau.
              AdvanceElectricLocalThetaIMEXStage(
                  g_, i, v1, v2, v3, alpha, gamma, eta,
                  0.0, implicit_dt, 1.0, 0.0, 0.0, 0.0,
                  etarget_cc_(IB1, k, j, i), etarget_cc_(IB2, k, j, i),
                  etarget_cc_(IB3, k, j, i),
                  bcc(IB1, k, j, i), bcc(IB2, k, j, i), bcc(IB3, k, j, i),
                  electric_bsq_limit, base1, base2, base3, &new1, &new2, &new3);
            }
          }

          if (electric_stage_index_ <= 3
              && implicit_dt > static_cast<Real>(TINY_NUMBER)) {
            // -G_s is C^i=J^i-qv^i. Recover the spatial projection of the
            // fluid-orthogonal four-current before publishing jcon_cc.
            const Real inv_dt = 1.0 / implicit_dt;
            const Real gs1 = (new1 - base1) * inv_dt;
            const Real gs2 = (new2 - base2) * inv_dt;
            const Real gs3 = (new3 - base3) * inv_dt;
            if (electric_stage_index_ == 1) {
              electric_ssp2_stiff_first_(IB1, k, j, i) = gs1;
              electric_ssp2_stiff_first_(IB2, k, j, i) = gs2;
              electric_ssp2_stiff_first_(IB3, k, j, i) = gs3;
            } else if (electric_stage_index_ == 2) {
              electric_ssp2_stiff_second_(IB1, k, j, i) = gs1;
              electric_ssp2_stiff_second_(IB2, k, j, i) = gs2;
              electric_ssp2_stiff_second_(IB3, k, j, i) = gs3;
            }
            const Real jc1 = -gs1;
            const Real jc2 = -gs2;
            const Real jc3 = -gs3;
            Real jp1 = 0.0;
            Real jp2 = 0.0;
            Real jp3 = 0.0;
            const Real jc_sq = ConductionCurrentInvariant(
                g_, i, gamma, v1, v2, v3, jc1, jc2, jc3,
                &jp1, &jp2, &jp3);
            const bool finite_current = std::isfinite(jp1) && std::isfinite(jp2)
                                     && std::isfinite(jp3) && std::isfinite(jc_sq);
            const Real invalid_current = strict_resistive_grmhd
                ? std::numeric_limits<Real>::quiet_NaN() : 0.0;
            jcon_cc(IB1, k, j, i) = finite_current ? jp1 : invalid_current;
            jcon_cc(IB2, k, j, i) = finite_current ? jp2 : invalid_current;
            jcon_cc(IB3, k, j, i) = finite_current ? jp3 : invalid_current;
            jcon_sq_cc(k, j, i) = finite_current
                ? std::max(jc_sq, static_cast<Real>(0.0)) : invalid_current;
            if (monitor_current_closure) {
              const Real new_jc1 = jcon_cc(IB1, k, j, i);
              const Real new_jc2 = jcon_cc(IB2, k, j, i);
              const Real new_jc3 = jcon_cc(IB3, k, j, i);
              const Real new_jc_sq = jcon_sq_cc(k, j, i);
              const Real current_scale = std::max(
                  static_cast<Real>(1.0),
                  std::max(std::max(std::abs(old_jc1), std::abs(new_jc1)),
                           std::max(std::max(std::abs(old_jc2), std::abs(new_jc2)),
                                    std::max(std::abs(old_jc3), std::abs(new_jc3)))));
              const Real current_sq_scale = std::max(
                  static_cast<Real>(1.0),
                  std::max(std::abs(old_jc_sq), std::abs(new_jc_sq)));
              const Real current_delta = std::max(
                  std::max(std::abs(new_jc1 - old_jc1),
                           std::abs(new_jc2 - old_jc2)),
                  std::max(std::abs(new_jc3 - old_jc3),
                           std::abs(new_jc_sq - old_jc_sq)
                               * current_scale / current_sq_scale))
                  / current_scale;
              max_current_delta = std::max(max_current_delta, current_delta);
            }
          } else if (electric_stage_index_ <= 3) {
            jcon_cc(IB1, k, j, i) = 0.0;
            jcon_cc(IB2, k, j, i) = 0.0;
            jcon_cc(IB3, k, j, i) = 0.0;
            jcon_sq_cc(k, j, i) = 0.0;
          }
        } else {
          AdvanceElectricLocalThetaIMEXStage(g_, i, v1, v2, v3, alpha, gamma, eta,
                                        wght, implicit_dt, implicit_theta,
                                        rhs1 + src1,
                                        rhs2 + src2,
                                        rhs3 + src3,
                                        etarget_cc_(IB1, k, j, i),
                                        etarget_cc_(IB2, k, j, i),
                                        etarget_cc_(IB3, k, j, i),
                                        bcc(IB1, k, j, i),
                                        bcc(IB2, k, j, i),
                                        bcc(IB3, k, j, i),
                                        electric_bsq_limit,
                                        prev1, prev2, prev3,
                                        &new1, &new2, &new3);
        }

        ecc_fl_div(IB1, k, j, i) = (new1 - old1) / stage_wght;
        ecc_fl_div(IB2, k, j, i) = (new2 - old2) / stage_wght;
        ecc_fl_div(IB3, k, j, i) = (new3 - old3) / stage_wght;
        if (!use_stage_tableau_imex) {
          ecc_fl_div(IB1, k, j, i) += electric_clean_fl_div_(IB1, k, j, i);
          ecc_fl_div(IB2, k, j, i) += electric_clean_fl_div_(IB2, k, j, i);
          ecc_fl_div(IB3, k, j, i) += electric_clean_fl_div_(IB3, k, j, i);
        }
        ecc(IB1, k, j, i) = new1;
        ecc(IB2, k, j, i) = new2;
        ecc(IB3, k, j, i) = new3;
        electric_stage_eta_prev_(k, j, i) = eta_equation_residual;
        max_eta_equation_residual = std::max(
            max_eta_equation_residual, eta_equation_residual);
        Real electric_delta = 0.0;
        if (strict_resistive_grmhd) {
          // Measure the fixed-point residual in the physical spatial norm.
          // Coordinate E^phi scales as 1/sin(theta) and is ill-conditioned at
          // a polar axis even when the Eulerian electric field is regular.
          const Real old_e[3] = {old1, old2, old3};
          const Real new_e[3] = {new1, new2, new3};
          electric_delta = StrictElectricFixedPointResidual(
              g_, i, old_e, new_e);
        } else {
          const Real e_scale = std::max(
              static_cast<Real>(1.0),
              std::max(std::max(std::abs(old1), std::abs(old2)),
                       std::max(std::abs(old3),
                                std::max(std::max(std::abs(new1), std::abs(new2)),
                                         std::abs(new3)))));
          electric_delta = std::max(
              std::max(std::abs(new1 - old1), std::abs(new2 - old2)),
              std::abs(new3 - old3)) / e_scale;
        }
        max_electric_delta = std::max(max_electric_delta, electric_delta);
      }
    }
  }

  if (strict_resistive_grmhd) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        for (int i = il; i <= iu; ++i) {
          const bool finite_e = std::isfinite(ecc(IB1, k, j, i))
              && std::isfinite(ecc(IB2, k, j, i))
              && std::isfinite(ecc(IB3, k, j, i));
          const bool finite_j = std::isfinite(jcon_cc(IB1, k, j, i))
              && std::isfinite(jcon_cc(IB2, k, j, i))
              && std::isfinite(jcon_cc(IB3, k, j, i))
              && std::isfinite(jcon_sq_cc(k, j, i));
          const Real eta_local =
              etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i);
          const bool finite_eta = std::isfinite(eta_local)
              && eta_local >= static_cast<Real>(0.0)
              && std::isfinite(eta_trigger_alpha_cc(k, j, i))
              && std::isfinite(eta_trigger_smooth_cc(k, j, i));
          if (!finite_e || !finite_j || !finite_eta) {
            std::stringstream msg;
            msg << "### FATAL ERROR in FieldDiffusion::UpdateElectricField"
                << std::endl
                << "Strict "
                << (ElectricARS222IMEXEnabled() ? "ARS(2,2,2)" : "SSP2(3,3,2)")
                << " produced an invalid electric/current/eta "
                << "state in MeshBlock gid=" << pmb->gid << " at stage="
                << electric_stage_index_ << ", (k,j,i)=(" << k << "," << j
                << "," << i << ")." << std::endl
                << std::setprecision(17)
                << "E=(" << ecc(IB1, k, j, i) << ","
                << ecc(IB2, k, j, i) << "," << ecc(IB3, k, j, i)
                << "), j_perp=(" << jcon_cc(IB1, k, j, i) << ","
                << jcon_cc(IB2, k, j, i) << ","
                << jcon_cc(IB3, k, j, i) << "), j_perp_sq="
                << jcon_sq_cc(k, j, i) << ", eta=" << eta_local
                << ", trigger_alpha=" << eta_trigger_alpha_cc(k, j, i)
                << ", trigger_smooth=" << eta_trigger_smooth_cc(k, j, i)
                << ", eta_residual=" << electric_stage_eta_prev_(k, j, i)
                << "." << std::endl;
            ATHENA_ERROR(msg);
          }
        }
      }
    }
  }

  if (use_stage_tableau_imex) {
    electric_stage_base_valid_ = true;
    if (ElectricARS222IMEXEnabled()) {
      if (electric_stage_index_ == 1) {
        electric_ssp2_rhs_first_valid_ = true;
        electric_ssp2_stiff_first_valid_ = true;
      }
      if (electric_stage_index_ == 2) electric_ssp2_stiff_second_valid_ = true;
    } else {
      if (electric_stage_index_ == 1) electric_ssp2_stiff_first_valid_ = true;
      if (electric_stage_index_ == 2) {
        electric_ssp2_rhs_first_valid_ = true;
        electric_ssp2_stiff_second_valid_ = true;
      }
      if (electric_stage_index_ == 3) electric_ssp2_rhs_second_valid_ = true;
    }
    stage_conduction_current_initialized_ = true;
  }
  last_imex_electric_residual_ = max_electric_delta;
  last_imex_current_residual_ = max_current_delta;
  last_imex_eta_equation_residual_ = max_eta_equation_residual;
  electric_stage_resistive_update_done_ = true;

  if (use_stage_rhs_blend || use_stage_anom_conductivity_blend) {
    if (use_stage_rhs_blend) {
      for (int k = kl; k <= ku; ++k) {
        for (int j = jl; j <= ju; ++j) {
#pragma omp simd
          for (int i = il; i <= iu; ++i) {
            electric_stage_rhs_prev_(IB1, k, j, i) =
                electric_stage_rhs_curr_(IB1, k, j, i);
            electric_stage_rhs_prev_(IB2, k, j, i) =
                electric_stage_rhs_curr_(IB2, k, j, i);
            electric_stage_rhs_prev_(IB3, k, j, i) =
                electric_stage_rhs_curr_(IB3, k, j, i);
          }
        }
      }
    }
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          electric_stage_src_prev_(IB1, k, j, i) = electric_stage_src_curr_(IB1, k, j, i);
          electric_stage_src_prev_(IB2, k, j, i) = electric_stage_src_curr_(IB2, k, j, i);
          electric_stage_src_prev_(IB3, k, j, i) = electric_stage_src_curr_(IB3, k, j, i);
        }
      }
    }
    electric_stage_rhs_valid_ = true;
  }
  if (use_stage_anom_conductivity_blend) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          electric_stage_eta_prev_(k, j, i) =
              std::abs(etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
        }
      }
    }
    electric_stage_eta_valid_ = true;
  }
  // j_perp is reconstructed from -(E-E_base)/dt after the same implicit Ohm
  // projector. Its inter-iterate change scales as the E step divided by dt and
  // is retained in last_imex_current_residual_ as a conditioning diagnostic.
  // It is not an independent residual of the discrete Maxwell-Ohm equations.
  // The anomalous eta equation is solved at the same (E,u,j_perp) state and is
  // included explicitly rather than using its inter-iterate change.
  return std::max(max_electric_delta, max_eta_equation_residual);
}


void FieldDiffusion::ComputeCleaningExplicitRHS() {
  psi_fl_div_.ZeroClear();
  electric_clean_fl_div_.ZeroClear();
  if (!field_diffusion_defined || !FullResistiveGRMHDEnabled()) return;

  MeshBlock *pmb = pmy_block;
  if ((UseFlatMetricShortcut() && !electric_hydro_coupling)
      || (electric_clean_ch <= 0.0 && electric_clean_kappa <= 0.0)) {
    return;
  }

  Coordinates *pco = pmb->pcoord;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const Real psi = psi_cc_(0, k, j, i);
        // In the full Maxwell system charge is the Gauss constraint, as in the
        // standard resistive-GRMHD formulation.  rhoe_evolved_ is retained as
        // a compatible conservation audit, but it must not independently drive
        // the physical electric field through GLM. A nonzero psi loaded from a
        // restart still propagates and damps below.
        const Real err = rhoe_gauss_cc(k, j, i) - rhoe_cc(k, j, i);
        psi_fl_div_(0, k, j, i) =
            -SQR(electric_clean_ch) * err - electric_clean_kappa * psi;
      }
    }
  }

  for (int k = kl; k <= ku; ++k) {
    const int km = pmb->pmy_mesh->f3 ? k - 1 : k;
    const int kp = pmb->pmy_mesh->f3 ? k + 1 : k;
    const Real dx3 = pmb->pmy_mesh->f3
        ? std::max(pco->x3v(kp) - pco->x3v(km), static_cast<Real>(TINY_NUMBER))
        : 1.0;
    for (int j = jl; j <= ju; ++j) {
      const int jm = pmb->pmy_mesh->f2 ? j - 1 : j;
      const int jp = pmb->pmy_mesh->f2 ? j + 1 : j;
      const Real dx2 = pmb->pmy_mesh->f2
          ? std::max(pco->x2v(jp) - pco->x2v(jm), static_cast<Real>(TINY_NUMBER))
          : 1.0;
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(il, iu, g_, gi_);
      } else {
        pco->CellMetric(k, j, il, iu, g_, gi_);
      }
#endif
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const int im = i - 1;
        const int ip = i + 1;
        const Real dx1 = std::max(pco->x1v(ip) - pco->x1v(im),
                                  static_cast<Real>(TINY_NUMBER));
        const Real grad1 =
            (psi_cc_(0, k, j, ip) - psi_cc_(0, k, j, im)) / dx1;
        const Real grad2 = pmb->pmy_mesh->f2
            ? (psi_cc_(0, k, jp, i) - psi_cc_(0, k, jm, i)) / dx2 : 0.0;
        const Real grad3 = pmb->pmy_mesh->f3
            ? (psi_cc_(0, kp, j, i) - psi_cc_(0, km, j, i)) / dx3 : 0.0;
#if GENERAL_RELATIVITY
        const Real alpha = std::sqrt(-1.0 / gi_(I00, i));
        const Real alpha_sq = SQR(alpha);
        const Real gam11 = gi_(I11, i) + alpha_sq * SQR(gi_(I01, i));
        const Real gam12 = gi_(I12, i) + alpha_sq * gi_(I01, i) * gi_(I02, i);
        const Real gam13 = gi_(I13, i) + alpha_sq * gi_(I01, i) * gi_(I03, i);
        const Real gam22 = gi_(I22, i) + alpha_sq * SQR(gi_(I02, i));
        const Real gam23 = gi_(I23, i) + alpha_sq * gi_(I02, i) * gi_(I03, i);
        const Real gam33 = gi_(I33, i) + alpha_sq * SQR(gi_(I03, i));
        electric_clean_fl_div_(IB1, k, j, i) =
            -(gam11 * grad1 + gam12 * grad2 + gam13 * grad3);
        electric_clean_fl_div_(IB2, k, j, i) =
            -(gam12 * grad1 + gam22 * grad2 + gam23 * grad3);
        electric_clean_fl_div_(IB3, k, j, i) =
            -(gam13 * grad1 + gam23 * grad2 + gam33 * grad3);
#else
        electric_clean_fl_div_(IB1, k, j, i) = -grad1;
        electric_clean_fl_div_(IB2, k, j, i) = -grad2;
        electric_clean_fl_div_(IB3, k, j, i) = -grad3;
#endif
      }
    }
  }
}

void FieldDiffusion::UpdateCleaningField(const Real wght) {
  if (!field_diffusion_defined) return;
  if (FullResistiveGRMHDEnabled()) {
    if (wght <= 0.0) return;
    if (!electric_stage_explicit_valid_) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion::UpdateCleaningField" << std::endl
          << "The strict "
          << (ElectricARS222IMEXEnabled() ? "ARS(2,2,2)" : "SSP2(3,3,2)")
          << " cleaning RHS was not cached at the stage input."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    MeshBlock *pmb = pmy_block;
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      for (int j = pmb->js; j <= pmb->je; ++j) {
#pragma omp simd
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          psi_cc_(0, k, j, i) += wght * psi_fl_div_(0, k, j, i);
        }
      }
    }
    return;
  }
  if (wght <= 0.0) {
    psi_fl_div_.ZeroClear();
    return;
  }
  MeshBlock *pmb = pmy_block;
  Field *pf = pmb->pfield;
  AthenaArray<Real> &ecc = pf->ecc;
  AthenaArray<Real> &ecc_fl_div = pf->ecc_fl_div;
  Coordinates *pco = pmb->pcoord;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;
  const Real implicit_dt = electric_stage_implicit_weight_ * pmb->pmy_mesh->dt;
  const bool simplified_flat_charge =
      UseFlatMetricShortcut() && !(electric_hydro_coupling);
  if (simplified_flat_charge
      || (electric_clean_ch <= 0.0 && electric_clean_kappa <= 0.0)) {
    psi_cc_.ZeroClear();
    psi_fl_div_.ZeroClear();
    electric_clean_fl_div_.ZeroClear();
    return;
  }

  const Real stage_wght = std::max(electric_stage_total_weight_, wght);

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(il, iu, g_, gi_);
      } else {
        pco->CellMetric(k, j, il, iu, g_, gi_);
      }
#endif
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const Real oldpsi = psi_cc_(0, k, j, i);
        if (!UseResistiveEvolutionCell(pmb->pfield->bcc, k, j, i)) {
          psi_fl_div_(0, k, j, i) += -oldpsi / stage_wght;
          psi_cc_(0, k, j, i) = 0.0;
          continue;
        }
        const Real err = rhoe_gauss_cc(k, j, i) - rhoe_cc(k, j, i);
        const Real newpsi = oldpsi - wght * (SQR(electric_clean_ch) * err
                           + electric_clean_kappa * oldpsi);
        psi_fl_div_(0, k, j, i) += (newpsi - oldpsi) / stage_wght;
        psi_cc_(0, k, j, i) = newpsi;
      }
    }
  }

  for (int k = kl; k <= ku; ++k) {
    const int km = (pmb->block_size.nx3 > 1 ? std::max(k - 1, kl) : k);
    const int kp = (pmb->block_size.nx3 > 1 ? std::min(k + 1, ku) : k);
    const Real dx3 = pmb->block_size.nx3 > 1
        ? std::max(pco->x3v(kp)-pco->x3v(km),
                   static_cast<Real>(TINY_NUMBER))
        : 1.0;
    for (int j = jl; j <= ju; ++j) {
      const int jm = (pmb->block_size.nx2 > 1 ? std::max(j - 1, jl) : j);
      const int jp = (pmb->block_size.nx2 > 1 ? std::min(j + 1, ju) : j);
      const Real dx2 = pmb->block_size.nx2 > 1
          ? std::max(pco->x2v(jp)-pco->x2v(jm),
                     static_cast<Real>(TINY_NUMBER))
          : 1.0;
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(il, iu, g_, gi_);
      } else {
        pco->CellMetric(k, j, il, iu, g_, gi_);
      }
#endif
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const int im = std::max(i - 1, il);
        const int ip = std::min(i + 1, iu);
        const Real dx1 = std::max(
            pco->x1v(ip)-pco->x1v(im), static_cast<Real>(TINY_NUMBER));
        Real grad1 = (psi_cc_(0, k, j, ip) - psi_cc_(0, k, j, im)) / dx1;
        Real grad2 = 0.0;
        Real grad3 = 0.0;
        if (pmb->block_size.nx2 > 1) {
          grad2 = (psi_cc_(0, k, jp, i)-psi_cc_(0, k, jm, i)) / dx2;
        }
        if (pmb->block_size.nx3 > 1) {
          grad3 = (psi_cc_(0, kp, j, i)-psi_cc_(0, km, j, i)) / dx3;
        }
        Real alpha = 1.0;
#if GENERAL_RELATIVITY
        alpha = std::sqrt(-1.0 / gi_(I00, i));
        const Real clean1 = alpha * (gi_(I11, i) * grad1
                                    + gi_(I12, i) * grad2
                                    + gi_(I13, i) * grad3);
        const Real clean2 = alpha * (gi_(I12, i) * grad1
                                    + gi_(I22, i) * grad2
                                    + gi_(I23, i) * grad3);
        const Real clean3 = alpha * (gi_(I13, i) * grad1
                                    + gi_(I23, i) * grad2
                                    + gi_(I33, i) * grad3);
#else
        const Real clean1 = grad1;
        const Real clean2 = grad2;
        const Real clean3 = grad3;
#endif
        const Real old1 = ecc(IB1, k, j, i);
        const Real old2 = ecc(IB2, k, j, i);
        const Real old3 = ecc(IB3, k, j, i);
        if (FullResistiveGRMHDEnabled()) {
          // The strict variable is E_normal/alpha, so the GLM source is
          // -gamma^{ij} d_j psi after division by sqrt(-g).  gi_(Iij) is the
          // spatial block of the inverse four-metric; restore gamma^{ij} by
          // adding beta^i beta^j/alpha^2 = alpha^2 g^{0i}g^{0j}.
          const Real alpha_sq = SQR(alpha);
          const Real gam11 = gi_(I11, i) + alpha_sq * SQR(gi_(I01, i));
          const Real gam12 = gi_(I12, i) + alpha_sq * gi_(I01, i) * gi_(I02, i);
          const Real gam13 = gi_(I13, i) + alpha_sq * gi_(I01, i) * gi_(I03, i);
          const Real gam22 = gi_(I22, i) + alpha_sq * SQR(gi_(I02, i));
          const Real gam23 = gi_(I23, i) + alpha_sq * gi_(I02, i) * gi_(I03, i);
          const Real gam33 = gi_(I33, i) + alpha_sq * SQR(gi_(I03, i));
          electric_clean_fl_div_(IB1, k, j, i) =
              -(gam11 * grad1 + gam12 * grad2 + gam13 * grad3);
          electric_clean_fl_div_(IB2, k, j, i) =
              -(gam12 * grad1 + gam22 * grad2 + gam23 * grad3);
          electric_clean_fl_div_(IB3, k, j, i) =
              -(gam13 * grad1 + gam23 * grad2 + gam33 * grad3);
          continue;
        }
        if (UseResistiveEvolutionCell(pmb->pfield->bcc, k, j, i)) {
          const Real uu1 = pmb->phydro->w(IVX, k, j, i);
          const Real uu2 = pmb->phydro->w(IVY, k, j, i);
          const Real uu3 = pmb->phydro->w(IVZ, k, j, i);
          Real e1 = old1;
          Real e2 = old2;
          Real e3 = old3;
          Real local_alpha = 1.0;
          Real gamma = 1.0;
#if GENERAL_RELATIVITY
          gamma = SpatialGamma(g_, i, uu1, uu2, uu3);
          local_alpha = std::sqrt(-1.0 / gi_(I00, i));
#else
          gamma = std::sqrt(1.0 + SQR(uu1) + SQR(uu2) + SQR(uu3));
#endif
          const Real v1 = uu1 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
          const Real v2 = uu2 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
          const Real v3 = uu3 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
          const Real eta = std::abs(
              etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
          AdvanceElectricLocalThetaIMEXStage(
              g_, i, v1, v2, v3, local_alpha, gamma, eta, wght, implicit_dt,
              electric_stage_implicit_theta_, -clean1, -clean2, -clean3,
              etarget_cc_(IB1, k, j, i), etarget_cc_(IB2, k, j, i),
              etarget_cc_(IB3, k, j, i),
              pmb->pfield->bcc(IB1, k, j, i),
              pmb->pfield->bcc(IB2, k, j, i),
              pmb->pfield->bcc(IB3, k, j, i), electric_bsq_limit,
              old1, old2, old3, &e1, &e2, &e3);
          const Real de1 = e1 - old1;
          const Real de2 = e2 - old2;
          const Real de3 = e3 - old3;
          electric_clean_fl_div_(IB1, k, j, i) += de1 / stage_wght;
          electric_clean_fl_div_(IB2, k, j, i) += de2 / stage_wght;
          electric_clean_fl_div_(IB3, k, j, i) += de3 / stage_wght;
          if (electric_stage_resistive_update_done_) {
            ecc_fl_div(IB1, k, j, i) += de1 / stage_wght;
            ecc_fl_div(IB2, k, j, i) += de2 / stage_wght;
            ecc_fl_div(IB3, k, j, i) += de3 / stage_wght;
          }
          ecc(IB1, k, j, i) = e1;
          ecc(IB2, k, j, i) = e2;
          ecc(IB3, k, j, i) = e3;
        } else {
          const Real de1 = -wght * clean1;
          const Real de2 = -wght * clean2;
          const Real de3 = -wght * clean3;
          electric_clean_fl_div_(IB1, k, j, i) += de1 / stage_wght;
          electric_clean_fl_div_(IB2, k, j, i) += de2 / stage_wght;
          electric_clean_fl_div_(IB3, k, j, i) += de3 / stage_wght;
          if (electric_stage_resistive_update_done_) {
            ecc_fl_div(IB1, k, j, i) += de1 / stage_wght;
            ecc_fl_div(IB2, k, j, i) += de2 / stage_wght;
            ecc_fl_div(IB3, k, j, i) += de3 / stage_wght;
          }
          ecc(IB1, k, j, i) = old1 + de1;
          ecc(IB2, k, j, i) = old2 + de2;
          ecc(IB3, k, j, i) = old3 + de3;
        }
      }
    }
  }
}
