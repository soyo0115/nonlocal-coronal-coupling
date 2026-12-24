//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file diffusivity.cpp
//! \brief implements functions that are related to non-ideal MHD diffusivities

// C headers

// C++ headers
#include <algorithm>  // max()
#include <cmath>      // sqrt()
#include <cstring>    // strcmp()
#include <iostream>   // cout, endl
#include <sstream>

// Athena++ headers
#include "../../athena.hpp"          // Real
#include "../../athena_arrays.hpp"   // AthenaArray
#include "../../coordinates/coordinates.hpp" // Coordinates
#include "../../eos/eos.hpp"         // EquationOfState
#include "../../hydro/hydro.hpp"     // Fluid
#include "../../mesh/mesh.hpp"       // MeshBlock
#include "../../parameter_input.hpp" // ParameterInput
#include "../field.hpp"              // Field
#include "electric_geometry.hpp"
#include "field_diffusion.hpp"

namespace {
inline Real SpatialMetricDeterminant(const AthenaArray<Real> &g, const int i) {
  const Real g11 = g(I11, i);
  const Real g12 = g(I12, i);
  const Real g13 = g(I13, i);
  const Real g22 = g(I22, i);
  const Real g23 = g(I23, i);
  const Real g33 = g(I33, i);
  return g11 * (g22 * g33 - g23 * g23)
       - g12 * (g12 * g33 - g13 * g23)
       + g13 * (g12 * g23 - g13 * g22);
}

inline void InvertSpatialMetric(const Real g11, const Real g12, const Real g13,
                                const Real g22, const Real g23, const Real g33,
                                Real *gi11, Real *gi12, Real *gi13,
                                Real *gi22, Real *gi23, Real *gi33) {
  const Real det = g11 * (g22 * g33 - g23 * g23)
                 - g12 * (g12 * g33 - g13 * g23)
                 + g13 * (g12 * g23 - g13 * g22);
  const Real inv_det = 1.0 / std::max(std::abs(det), static_cast<Real>(TINY_NUMBER));
  *gi11 =  (g22 * g33 - g23 * g23) * inv_det;
  *gi12 = -(g12 * g33 - g13 * g23) * inv_det;
  *gi13 =  (g12 * g23 - g13 * g22) * inv_det;
  *gi22 =  (g11 * g33 - g13 * g13) * inv_det;
  *gi23 = -(g11 * g23 - g12 * g13) * inv_det;
  *gi33 =  (g11 * g22 - g12 * g12) * inv_det;
}

inline void LowerSpatialVector(const Real g11, const Real g12, const Real g13,
                               const Real g22, const Real g23, const Real g33,
                               const Real a1, const Real a2, const Real a3,
                               Real *a1_cov, Real *a2_cov, Real *a3_cov) {
  *a1_cov = g11 * a1 + g12 * a2 + g13 * a3;
  *a2_cov = g12 * a1 + g22 * a2 + g23 * a3;
  *a3_cov = g13 * a1 + g23 * a2 + g33 * a3;
}

inline void RaiseSpatialVector(const Real gi11, const Real gi12, const Real gi13,
                               const Real gi22, const Real gi23, const Real gi33,
                               const Real a1_cov, const Real a2_cov, const Real a3_cov,
                               Real *a1, Real *a2, Real *a3) {
  *a1 = gi11 * a1_cov + gi12 * a2_cov + gi13 * a3_cov;
  *a2 = gi12 * a1_cov + gi22 * a2_cov + gi23 * a3_cov;
  *a3 = gi13 * a1_cov + gi23 * a2_cov + gi33 * a3_cov;
}

inline Real NormalFrameGamma(const Real g11, const Real g12, const Real g13,
                             const Real g22, const Real g23, const Real g33,
                             const Real uu1, const Real uu2, const Real uu3) {
  const Real usq = g11 * SQR(uu1) + 2.0 * g12 * uu1 * uu2 + 2.0 * g13 * uu1 * uu3
                 + g22 * SQR(uu2) + 2.0 * g23 * uu2 * uu3 + g33 * SQR(uu3);
  return std::sqrt(1.0 + std::max(usq, static_cast<Real>(0.0)));
}

inline void ProjectConductionCurrent(const Real g11, const Real g12, const Real g13,
                                     const Real g22, const Real g23, const Real g33,
                                     const Real uu1, const Real uu2, const Real uu3,
                                     const Real rhoe,
                                     const Real j1, const Real j2, const Real j3,
                                     Real *jp1, Real *jp2, Real *jp3, Real *jsq) {
  const Real gamma = NormalFrameGamma(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3);
  const Real inv_gamma = static_cast<Real>(1.0)
      / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real v1 = uu1 * inv_gamma;
  const Real v2 = uu2 * inv_gamma;
  const Real v3 = uu3 * inv_gamma;
  const Real c1 = j1 - rhoe * v1;
  const Real c2 = j2 - rhoe * v2;
  const Real c3 = j3 - rhoe * v3;
  Real projected[3];
  *jsq = electric_geometry::RecoverOrthogonalConductionCurrent(
      g11, g12, g13, g22, g23, g33, gamma, v1, v2, v3,
      c1, c2, c3, projected);
  *jp1 = projected[0];
  *jp2 = projected[1];
  *jp3 = projected[2];
}

inline void ComputeIdealElectricContravariantCell(MeshBlock *pmb,
                                                  const AthenaArray<Real> &w,
                                                  const AthenaArray<Real> &bc,
                                                  const AthenaArray<Real> &g,
                                                  const AthenaArray<Real> &gi,
                                                  int k, int j, int i,
                                                  bool normal_electric,
                                                  Real *e1, Real *e2, Real *e3,
                                                  Real *sqrtgam) {
  const Real uu1 = w(IVX, k, j, i);
  const Real uu2 = w(IVY, k, j, i);
  const Real uu3 = w(IVZ, k, j, i);
  const Real gamma = NormalFrameGamma(g(I11, i), g(I12, i), g(I13, i),
                                      g(I22, i), g(I23, i), g(I33, i),
                                      uu1, uu2, uu3);
  const Real v1 = uu1 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real v2 = uu2 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real v3 = uu3 / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  const Real bb1 = bc(IB1, k, j, i);
  const Real bb2 = bc(IB2, k, j, i);
  const Real bb3 = bc(IB3, k, j, i);
  *sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g, i),
                                static_cast<Real>(TINY_NUMBER)));

  Real e1_cov = 0.0;
  Real e2_cov = 0.0;
  Real e3_cov = 0.0;
  if (normal_electric) {
    // Full IMEX evolves the Eulerian electric field divided by lapse.
    e1_cov = (*sqrtgam) * (bb2 * v3 - bb3 * v2);
    e2_cov = (*sqrtgam) * (bb3 * v1 - bb1 * v3);
    e3_cov = (*sqrtgam) * (bb1 * v2 - bb2 * v1);
  } else {
    // Preserve the historical coordinate-EMF convention outside full IMEX.
    Coordinates *pco = pmb->pcoord;
    const Real alpha = std::sqrt(-1.0 / gi(I00, i));
    const Real u0 = gamma / alpha;
    const Real u1 = uu1 - alpha * gamma * gi(I01, i);
    const Real u2 = uu2 - alpha * gamma * gi(I02, i);
    const Real u3 = uu3 - alpha * gamma * gi(I03, i);
    Real u_0 = 0.0, u_1 = 0.0, u_2 = 0.0, u_3 = 0.0;
    pco->LowerVectorCell(u0, u1, u2, u3, k, j, i, &u_0, &u_1, &u_2, &u_3);
    const Real b0 = u_1 * bb1 + u_2 * bb2 + u_3 * bb3;
    const Real b1 = (bb1 + b0 * u1) / u0;
    const Real b2 = (bb2 + b0 * u2) / u0;
    const Real b3 = (bb3 + b0 * u3) / u0;
    e1_cov = b2 * u3 - b3 * u2;
    e2_cov = b3 * u1 - b1 * u3;
    e3_cov = b1 * u2 - b2 * u1;
  }

  Real gi11 = 0.0, gi12 = 0.0, gi13 = 0.0, gi22 = 0.0, gi23 = 0.0, gi33 = 0.0;
  InvertSpatialMetric(g(I11, i), g(I12, i), g(I13, i), g(I22, i), g(I23, i), g(I33, i),
                      &gi11, &gi12, &gi13, &gi22, &gi23, &gi33);
  RaiseSpatialVector(gi11, gi12, gi13, gi22, gi23, gi33,
                     e1_cov, e2_cov, e3_cov, e1, e2, e3);
}

inline void ComputeCovariantResistiveField(const Real g11, const Real g12, const Real g13,
                                           const Real g22, const Real g23, const Real g33,
                                           const Real uu1, const Real uu2, const Real uu3,
                                           const Real rhoe,
                                           const Real j1_cov, const Real j2_cov,
                                           const Real j3_cov, const Real eta,
                                           Real *e1_cov, Real *e2_cov, Real *e3_cov) {
  Real gi11 = 0.0, gi12 = 0.0, gi13 = 0.0, gi22 = 0.0, gi23 = 0.0, gi33 = 0.0;
  InvertSpatialMetric(g11, g12, g13, g22, g23, g33,
                      &gi11, &gi12, &gi13, &gi22, &gi23, &gi33);
  Real j1 = 0.0, j2 = 0.0, j3 = 0.0;
  RaiseSpatialVector(gi11, gi12, gi13, gi22, gi23, gi33,
                     j1_cov, j2_cov, j3_cov, &j1, &j2, &j3);
  Real jp1 = 0.0, jp2 = 0.0, jp3 = 0.0, jsq = 0.0;
  ProjectConductionCurrent(g11, g12, g13, g22, g23, g33,
                           uu1, uu2, uu3, rhoe, j1, j2, j3,
                           &jp1, &jp2, &jp3, &jsq);
  const Real gamma = NormalFrameGamma(g11, g12, g13, g22, g23, g33, uu1, uu2, uu3);
  const Real coeff = eta / std::max(gamma, static_cast<Real>(TINY_NUMBER));
  LowerSpatialVector(g11, g12, g13, g22, g23, g33,
                     coeff * jp1, coeff * jp2, coeff * jp3,
                     e1_cov, e2_cov, e3_cov);
}

inline bool UseFlatMetricShortcut() {
  return (std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
}

inline bool UseSimplifiedFlatCharge(const FieldDiffusion *pfdif) {
  return UseFlatMetricShortcut() && !(pfdif->electric_hydro_coupling);
}

inline bool ClosureBoundaryCommunicates(const BoundaryFlag flag) {
  return flag == BoundaryFlag::block || flag == BoundaryFlag::periodic
      || flag == BoundaryFlag::shear_periodic;
}

inline bool IsPhysicalClosureGhost(const MeshBlock *pmb, const int k,
                                   const int j, const int i) {
  if (i < pmb->is
      && !ClosureBoundaryCommunicates(
          pmb->pbval->block_bcs[BoundaryFace::inner_x1])) return true;
  if (i > pmb->ie
      && !ClosureBoundaryCommunicates(
          pmb->pbval->block_bcs[BoundaryFace::outer_x1])) return true;
  if (pmb->block_size.nx2 > 1) {
    if (j < pmb->js
        && !ClosureBoundaryCommunicates(
            pmb->pbval->block_bcs[BoundaryFace::inner_x2])) return true;
    if (j > pmb->je
        && !ClosureBoundaryCommunicates(
            pmb->pbval->block_bcs[BoundaryFace::outer_x2])) return true;
  }
  if (pmb->block_size.nx3 > 1) {
    if (k < pmb->ks
        && !ClosureBoundaryCommunicates(
            pmb->pbval->block_bcs[BoundaryFace::inner_x3])) return true;
    if (k > pmb->ke
        && !ClosureBoundaryCommunicates(
            pmb->pbval->block_bcs[BoundaryFace::outer_x3])) return true;
  }
  return false;
}

inline Real OneSidedQuadraticDerivative(const Real x0, const Real x1,
                                        const Real x2, const Real f0,
                                        const Real f1, const Real f2) {
  return f0 * (2.0 * x0 - x1 - x2) / ((x0 - x1) * (x0 - x2))
       + f1 * (x0 - x2) / ((x1 - x0) * (x1 - x2))
       + f2 * (x0 - x1) / ((x2 - x0) * (x2 - x1));
}

inline Real InterpolateToFace(const Real ql, const Real qr,
                              const Real xl, const Real xr,
                              const Real xf) {
  const Real dx = xr - xl;
  if (std::abs(dx) <= static_cast<Real>(TINY_NUMBER)) return 0.5 * (ql + qr);
  const Real wr = (xf - xl) / dx;
  return (static_cast<Real>(1.0) - wr) * ql + wr * qr;
}

inline void LoadFlatMetric(const int il, const int iu,
                           AthenaArray<Real> &g, AthenaArray<Real> &g_inv) {
  for (int i = il; i <= iu; ++i) {
    for (int n = 0; n < NMETRIC; ++n) {
      g(n, i) = 0.0;
      g_inv(n, i) = 0.0;
    }
    g(I00, i) = -1.0;
    g(I11, i) = 1.0;
    g(I22, i) = 1.0;
    g(I33, i) = 1.0;
    g_inv(I00, i) = -1.0;
    g_inv(I11, i) = 1.0;
    g_inv(I22, i) = 1.0;
    g_inv(I33, i) = 1.0;
  }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ConstDiffusivity
//! \brief Magnetic diffusivity from constant coefficients

void ConstDiffusivity(FieldDiffusion *pfdif, MeshBlock *pmb, const AthenaArray<Real> &w,
                      const AthenaArray<Real> &bmag,
                      const int is, const int ie, const int js, const int je,
                      const int ks, const int ke) {
  // The independent Maxwell state exists in the exact eta=0 limit as well.
  // Its electric target and Gauss charge must therefore be initialized even
  // when no finite Ohmic coefficient is present.  In non-GR builds
  // CovariantElectricEvolutionEnabled() is false, preserving the native
  // Athena++ eta=0 diffusion path.
  if ((pfdif->eta_ohm > 0.0) || (pfdif->eta_ohm_anom > 0.0)
      || pfdif->CovariantElectricEvolutionEnabled()) {
    const bool use_qcap = ((pfdif->eta_qohm_cap_frac > 0.0)
                           || (pfdif->eta_qohm_cap_abs > 0.0));
    const Real width = pfdif->strict_resistive_grmhd
        ? pfdif->eta_alpha_width
        : std::max(pfdif->eta_alpha_width, static_cast<Real>(1.0e-12));
    const Real dt = std::max(pmb->pmy_mesh->dt, static_cast<Real>(0.0));
    Coordinates *pco = pmb->pcoord;
    const AthenaArray<Real> &bcc = pmb->pfield->bcc;
    Real gm1 = 1.0;
    Real gamma_over_gamma_minus_one = 0.0;
#if NON_BAROTROPIC_EOS
    if ((use_qcap && (pfdif->eta_qohm_cap_frac > 0.0))
        || pfdif->eta_anom_use_total_inertia) {
      const Real adiabatic_index = pmb->peos->GetGamma();
      gm1 = adiabatic_index - 1.0;
      gamma_over_gamma_minus_one = adiabatic_index / gm1;
    }
#endif

#if GENERAL_RELATIVITY
    const bool ideal_closure = pfdif->IdealOhmicPrescriptionEnabled();
    // The ideal closure evaluates a centered Gauss charge on the closure
    // range, so its ideal electric field is needed one cell further out.
    const int eis = ideal_closure ? std::max(is - 1, 0) : is;
    const int eie = ideal_closure ? std::min(ie + 1, pmb->ncells1 - 1) : ie;
    const int ejs = (ideal_closure && pmb->pmy_mesh->f2) ? std::max(js - 1, 0) : js;
    const int eje = (ideal_closure && pmb->pmy_mesh->f2)
        ? std::min(je + 1, pmb->ncells2 - 1) : je;
    const int eks = (ideal_closure && pmb->pmy_mesh->f3) ? std::max(ks - 1, 0) : ks;
    const int eke = (ideal_closure && pmb->pmy_mesh->f3)
        ? std::min(ke + 1, pmb->ncells3 - 1) : ke;
    for (int k = eks; k <= eke; ++k) {
      for (int j = ejs; j <= eje; ++j) {
        if (UseFlatMetricShortcut()) {
          LoadFlatMetric(eis, eie, pfdif->g_, pfdif->gi_);
        } else {
          pco->CellMetric(k, j, eis, eie, pfdif->g_, pfdif->gi_);
        }
        for (int i = eis; i <= eie; ++i) {
          const Real b1 = bcc(IB1, k, j, i);
          const Real b2 = bcc(IB2, k, j, i);
          const Real b3 = bcc(IB3, k, j, i);
          const Real Bsq = pfdif->g_(I11, i) * b1 * b1
                         + 2.0 * pfdif->g_(I12, i) * b1 * b2
                         + 2.0 * pfdif->g_(I13, i) * b1 * b3
                         + pfdif->g_(I22, i) * b2 * b2
                         + 2.0 * pfdif->g_(I23, i) * b2 * b3
                         + pfdif->g_(I33, i) * b3 * b3;
          pfdif->bmag_(k, j, i) = std::sqrt(std::max(Bsq, static_cast<Real>(0.0)));
          const bool normal_electric =
              pfdif->FullResistiveGRMHDEnabled() || ideal_closure;
          ComputeIdealElectricContravariantCell(
              pmb, w, bcc, pfdif->g_, pfdif->gi_, k, j, i, normal_electric,
              &pfdif->eideal_cc_(IB1, k, j, i),
              &pfdif->eideal_cc_(IB2, k, j, i),
              &pfdif->eideal_cc_(IB3, k, j, i),
              &pfdif->sqrtg_cc_(k, j, i));
          const Real alpha = std::sqrt(-1.0 / pfdif->gi_(I00, i));
          pfdif->lapse_cc_(k, j, i) = alpha;
        }
      }
    }

    const bool use_evolved_gauss = pfdif->electric_initialized_;
    const bool use_stage_evolved_gauss = use_evolved_gauss
        && pfdif->ElectricStageTableauIMEXEnabled()
        && pfdif->electric_stage_state_valid_;
    const AthenaArray<Real> &gauss_e = use_stage_evolved_gauss
        ? pfdif->electric_stage_state_prev_ : pmb->pfield->ecc;
    const bool strict_eulerian_gauss =
        pfdif->FullResistiveGRMHDEnabled() || ideal_closure;
    // Charge fluxes consume the Gauss error in the first ghost cell on a
    // communicating face.  Its centered derivative needs the second E ghost,
    // but no Ohm/current quantity needs a wider closure stencil.  Cache only
    // the metric factors required to densitize that outer electric state.
    const bool centered_ghost_gauss = (use_evolved_gauss
        && pfdif->FullResistiveGRMHDEnabled()) || ideal_closure;
    if (centered_ghost_gauss) {
      const int metric_is = std::max(is - 1, 0);
      const int metric_ie = std::min(ie + 1, pmb->ncells1 - 1);
      const int metric_js = pmb->pmy_mesh->f2 ? std::max(js - 1, 0) : js;
      const int metric_je = pmb->pmy_mesh->f2
          ? std::min(je + 1, pmb->ncells2 - 1) : je;
      const int metric_ks = pmb->pmy_mesh->f3 ? std::max(ks - 1, 0) : ks;
      const int metric_ke = pmb->pmy_mesh->f3
          ? std::min(ke + 1, pmb->ncells3 - 1) : ke;
      for (int k = metric_ks; k <= metric_ke; ++k) {
        for (int j = metric_js; j <= metric_je; ++j) {
          if (UseFlatMetricShortcut()) {
            LoadFlatMetric(metric_is, metric_ie, pfdif->g_, pfdif->gi_);
          } else {
            pco->CellMetric(k, j, metric_is, metric_ie,
                            pfdif->g_, pfdif->gi_);
          }
          for (int i = metric_is; i <= metric_ie; ++i) {
            pfdif->sqrtg_cc_(k, j, i) = std::sqrt(std::max(
                SpatialMetricDeterminant(pfdif->g_, i),
                static_cast<Real>(TINY_NUMBER)));
            pfdif->lapse_cc_(k, j, i) =
                std::sqrt(-1.0 / pfdif->gi_(I00, i));
          }
        }
      }
    }
    auto densitized_e = [&](const int k, const int j, const int i,
                            const Real e) {
      const Real lapse = strict_eulerian_gauss ? pfdif->lapse_cc_(k, j, i) : 1.0;
      return lapse * pfdif->sqrtg_cc_(k, j, i) * e;
    };
    for (int k = ks; k <= ke; ++k) {
      const int km = (pmb->block_size.nx3 > 1
          ? (centered_ghost_gauss ? k - 1 : std::max(k - 1, ks)) : k);
      const int kp = (pmb->block_size.nx3 > 1
          ? (centered_ghost_gauss ? k + 1 : std::min(k + 1, ke)) : k);
      for (int j = js; j <= je; ++j) {
        const int jm = (pmb->block_size.nx2 > 1
            ? (centered_ghost_gauss ? j - 1 : std::max(j - 1, js)) : j);
        const int jp = (pmb->block_size.nx2 > 1
            ? (centered_ghost_gauss ? j + 1 : std::min(j + 1, je)) : j);
        for (int i = is; i <= ie; ++i) {
          const int im = centered_ghost_gauss ? i - 1 : std::max(i - 1, is);
          const int ip = centered_ghost_gauss ? i + 1 : std::min(i + 1, ie);
          const Real dx1 = std::max(pco->x1f(i + 1) - pco->x1f(i),
                                    static_cast<Real>(TINY_NUMBER));
          const Real ex_i = use_evolved_gauss ? gauss_e(IB1, k, j, i)
                                              : pfdif->eideal_cc_(IB1, k, j, i);
          const Real ex_ip = use_evolved_gauss ? gauss_e(IB1, k, j, ip)
                                               : pfdif->eideal_cc_(IB1, k, j, ip);
          const Real ex_im = use_evolved_gauss ? gauss_e(IB1, k, j, im)
                                               : pfdif->eideal_cc_(IB1, k, j, im);
          // Athena++ stores ecc=F^{i0}=E_normal^i/alpha.  Gauss' law is
          // q=(1/sqrt(gamma)) d_i[sqrt(gamma) E_normal^i], so its densitized
          // flux is sqrt(-g)*ecc=alpha*sqrt(gamma)*ecc.
          const Real d1_i = densitized_e(k, j, i, ex_i);
          const Real d1_m = densitized_e(k, j, im, ex_im);
          const Real d1_p = densitized_e(k, j, ip, ex_ip);
          const Real d1_lo = InterpolateToFace(
              d1_m, d1_i, pco->x1v(im), pco->x1v(i), pco->x1f(i));
          const Real d1_hi = InterpolateToFace(
              d1_i, d1_p, pco->x1v(i), pco->x1v(ip), pco->x1f(i + 1));
          const Real flux1 = (d1_hi - d1_lo) / dx1;
          Real flux2 = 0.0;
          if (pmb->block_size.nx2 > 1) {
            const Real ey_i = use_evolved_gauss ? gauss_e(IB2, k, j, i)
                                                 : pfdif->eideal_cc_(IB2, k, j, i);
            const Real ey_jp = use_evolved_gauss ? gauss_e(IB2, k, jp, i)
                                                 : pfdif->eideal_cc_(IB2, k, jp, i);
            const Real ey_jm = use_evolved_gauss ? gauss_e(IB2, k, jm, i)
                                                 : pfdif->eideal_cc_(IB2, k, jm, i);
            const Real d2_i = densitized_e(k, j, i, ey_i);
            const Real d2_m = densitized_e(k, jm, i, ey_jm);
            const Real d2_p = densitized_e(k, jp, i, ey_jp);
            const Real d2_lo = InterpolateToFace(
                d2_m, d2_i, pco->x2v(jm), pco->x2v(j), pco->x2f(j));
            const Real d2_hi = InterpolateToFace(
                d2_i, d2_p, pco->x2v(j), pco->x2v(jp), pco->x2f(j + 1));
            flux2 = (d2_hi - d2_lo)
                  / std::max(pco->x2f(j + 1) - pco->x2f(j),
                             static_cast<Real>(TINY_NUMBER));
          }
          Real flux3 = 0.0;
          if (pmb->block_size.nx3 > 1) {
            const Real ez_i = use_evolved_gauss ? gauss_e(IB3, k, j, i)
                                                 : pfdif->eideal_cc_(IB3, k, j, i);
            const Real ez_kp = use_evolved_gauss ? gauss_e(IB3, kp, j, i)
                                                 : pfdif->eideal_cc_(IB3, kp, j, i);
            const Real ez_km = use_evolved_gauss ? gauss_e(IB3, km, j, i)
                                                 : pfdif->eideal_cc_(IB3, km, j, i);
            const Real d3_i = densitized_e(k, j, i, ez_i);
            const Real d3_m = densitized_e(km, j, i, ez_km);
            const Real d3_p = densitized_e(kp, j, i, ez_kp);
            const Real d3_lo = InterpolateToFace(
                d3_m, d3_i, pco->x3v(km), pco->x3v(k), pco->x3f(k));
            const Real d3_hi = InterpolateToFace(
                d3_i, d3_p, pco->x3v(k), pco->x3v(kp), pco->x3f(k + 1));
            flux3 = (d3_hi - d3_lo)
                  / std::max(pco->x3f(k + 1) - pco->x3f(k),
                             static_cast<Real>(TINY_NUMBER));
          }
          const Real gauss_dens = UseSimplifiedFlatCharge(pfdif)
              ? static_cast<Real>(0.0) : flux1 + flux2 + flux3;
          pfdif->rhoe_gauss_cc(k, j, i) = gauss_dens
                                        / std::max(pfdif->sqrtg_cc_(k, j, i),
                                                   static_cast<Real>(TINY_NUMBER));
          if (!(pfdif->charge_initialized_)
              && pfdif->CovariantElectricEvolutionEnabled()) {
            pfdif->rhoe_evolved_(0, k, j, i) = gauss_dens;
          }
        }
      }
    }
    if (!(pfdif->charge_initialized_)
        && pfdif->CovariantElectricEvolutionEnabled()) {
      pfdif->charge_initialized_ = true;
    }

    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        if (UseFlatMetricShortcut()) {
          LoadFlatMetric(is, ie, pfdif->g_, pfdif->gi_);
        } else {
          pco->CellMetric(k, j, is, ie, pfdif->g_, pfdif->gi_);
        }
        for (int i = is; i <= ie; ++i) {
          const Real effective_eta_anom = pfdif->AnomalousCoefficient(i);
          const bool use_anom = effective_eta_anom > 0.0;
          if (pfdif->FullResistiveGRMHDEnabled()
              && IsPhysicalClosureGhost(pmb, k, j, i)) {
            // A centered curl/current is undefined across a physical boundary.
            // Treat that exterior state as the ideal-conductor boundary of the
            // independent-E domain.  Communicating MeshBlock ghosts still use
            // the synchronized neighboring current and are not changed here.
            const int ka = std::min(std::max(k, pmb->ks), pmb->ke);
            const int ja = std::min(std::max(j, pmb->js), pmb->je);
            const int ia = std::min(std::max(i, pmb->is), pmb->ie);
            pfdif->rhoe_cc(k, j, i) = 0.0;
            pfdif->etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = 0.0;
            pfdif->etaB(FieldDiffusion::DiffProcess::hall, k, j, i) = 0.0;
            pfdif->etaB(FieldDiffusion::DiffProcess::ambipolar, k, j, i) = 0.0;
            pfdif->eta_trigger_alpha_cc(k, j, i) = 0.0;
            pfdif->eta_trigger_smooth_cc(k, j, i) = 0.0;
            pfdif->eta_cap_ratio_cc(k, j, i) = 1.0;
            pfdif->etarget_cc_(IB1, k, j, i) =
                pfdif->eideal_cc_(IB1, ka, ja, ia);
            pfdif->etarget_cc_(IB2, k, j, i) =
                pfdif->eideal_cc_(IB2, ka, ja, ia);
            pfdif->etarget_cc_(IB3, k, j, i) =
                pfdif->eideal_cc_(IB3, ka, ja, ia);
            continue;
          }
          const Real uu1 = w(IVX, k, j, i);
          const Real uu2 = w(IVY, k, j, i);
          const Real uu3 = w(IVZ, k, j, i);
          if (UseSimplifiedFlatCharge(pfdif)) {
            pfdif->rhoe_cc(k, j, i) = 0.0;
          } else if (pfdif->FullResistiveGRMHDEnabled() || ideal_closure) {
            // Charge is the temporal Maxwell constraint, not an independent
            // thermodynamic degree of freedom.  Use the same-stage Gauss
            // value in Ampere and the covariant Ohm closure.  The separately
            // conserved rhoe_evolved_ remains an independent charge-
            // conservation diagnostic and is never projected here.
            pfdif->rhoe_cc(k, j, i) = pfdif->rhoe_gauss_cc(k, j, i);
          } else {
            pfdif->rhoe_cc(k, j, i) = pfdif->rhoe_evolved_(0, k, j, i)
                / std::max(pfdif->sqrtg_cc_(k, j, i),
                           static_cast<Real>(TINY_NUMBER));
          }
          const Real j1 = pfdif->jcc(IB1, k, j, i);
          const Real j2 = pfdif->jcc(IB2, k, j, i);
          const Real j3 = pfdif->jcc(IB3, k, j, i);
          const Real j1_cov = pfdif->g_(I11, i) * j1 + pfdif->g_(I12, i) * j2
                            + pfdif->g_(I13, i) * j3;
          const Real j2_cov = pfdif->g_(I12, i) * j1 + pfdif->g_(I22, i) * j2
                            + pfdif->g_(I23, i) * j3;
          const Real j3_cov = pfdif->g_(I13, i) * j1 + pfdif->g_(I23, i) * j2
                            + pfdif->g_(I33, i) * j3;
          const Real spatial_jsq = std::max(j1 * j1_cov + j2 * j2_cov + j3 * j3_cov,
                                            static_cast<Real>(0.0));
          Real jp1 = 0.0, jp2 = 0.0, jp3 = 0.0, jsq = 0.0;
          ProjectConductionCurrent(
              pfdif->g_(I11, i), pfdif->g_(I12, i), pfdif->g_(I13, i),
              pfdif->g_(I22, i), pfdif->g_(I23, i), pfdif->g_(I33, i),
              uu1, uu2, uu3, pfdif->rhoe_cc(k, j, i), j1, j2, j3,
              &jp1, &jp2, &jp3, &jsq);
          const bool strict_ohm_current = pfdif->FullResistiveGRMHDEnabled();
          const bool use_stage_conduction_current = strict_ohm_current
              && pfdif->eta_anom_use_stage_conduction_current
              && pfdif->stage_conduction_current_initialized_;
          const Real eta_model_jsq = pfdif->eta_anom_use_stage_conduction_current
              ? (use_stage_conduction_current
                  ? std::max(pfdif->jcon_sq_cc(k, j, i), static_cast<Real>(0.0))
                  : static_cast<Real>(0.0))
              : (pfdif->eta_anom_use_conduction_current ? jsq : spatial_jsq);
          if (!strict_ohm_current) {
            pfdif->jcon_cc(IB1, k, j, i) = jp1;
            pfdif->jcon_cc(IB2, k, j, i) = jp2;
            pfdif->jcon_cc(IB3, k, j, i) = jp3;
            pfdif->jcon_sq_cc(k, j, i) = jsq;
          } else if (!(pfdif->electric_initialized_)) {
            pfdif->jcon_cc(IB1, k, j, i) = 0.0;
            pfdif->jcon_cc(IB2, k, j, i) = 0.0;
            pfdif->jcon_cc(IB3, k, j, i) = 0.0;
            pfdif->jcon_sq_cc(k, j, i) = 0.0;
          }

          Real eta_local = pfdif->eta_ohm;
          Real alpha = 0.0;
          Real smooth = 0.0;
          if (use_anom) {
            Real bnorm = pfdif->bmag_(k, j, i);
            if ((strict_ohm_current && pfdif->eta_anom_use_stage_conduction_current)
                || ideal_closure) {
              // The numerator and either selected denominator are fluid-frame
              // scalars. total_inertia uses rho*h+b^2 from this same primitive
              // stage; magnetic retains the historical b^2 normalization.
              const Real bb1 = bcc(IB1, k, j, i);
              const Real bb2 = bcc(IB2, k, j, i);
              const Real bb3 = bcc(IB3, k, j, i);
              const Real gamma = NormalFrameGamma(
                  pfdif->g_(I11, i), pfdif->g_(I12, i), pfdif->g_(I13, i),
                  pfdif->g_(I22, i), pfdif->g_(I23, i), pfdif->g_(I33, i),
                  uu1, uu2, uu3);
              const Real lapse = pfdif->lapse_cc_(k, j, i);
              const AthenaArray<Real> &trigger_e = pfdif->electric_initialized_
                  ? pmb->pfield->ecc : pfdif->eideal_cc_;
              const Real inv_gamma = static_cast<Real>(1.0)
                  / std::max(gamma, static_cast<Real>(TINY_NUMBER));
              const Real bcom_sq =
                  electric_geometry::ComputeComovingMagneticInvariant(
                      pfdif->g_(I11, i), pfdif->g_(I12, i), pfdif->g_(I13, i),
                      pfdif->g_(I22, i), pfdif->g_(I23, i), pfdif->g_(I33, i),
                      lapse, gamma, uu1 * inv_gamma, uu2 * inv_gamma,
                      uu3 * inv_gamma, trigger_e(IB1, k, j, i),
                      trigger_e(IB2, k, j, i), trigger_e(IB3, k, j, i),
                      bb1, bb2, bb3);
              const Real fluid_enthalpy_density = pfdif->eta_anom_use_total_inertia
                  ? w(IDN, k, j, i)
                      + gamma_over_gamma_minus_one * w(IPR, k, j, i)
                  : static_cast<Real>(0.0);
              alpha = electric_geometry::CovariantAnomalousTriggerAlpha(
                  eta_model_jsq, bcom_sq, fluid_enthalpy_density,
                  pfdif->eta_anom_use_total_inertia);
            } else if (strict_ohm_current && pfdif->eta_anom_use_conduction_current) {
              bnorm *= pfdif->lapse_cc_(k, j, i);
              bnorm = std::max(bnorm, static_cast<Real>(TINY_NUMBER));
              alpha = std::sqrt(eta_model_jsq) / bnorm;
            } else {
              bnorm = std::max(bnorm, static_cast<Real>(TINY_NUMBER));
              alpha = std::sqrt(eta_model_jsq) / bnorm;
            }
            smooth = electric_geometry::SmoothUnitTanh(
                (alpha - pfdif->eta_alpha_crit) / width);
            smooth *= electric_geometry::CovariantAnomalousDensityGate(
                w(IDN, k, j, i), pfdif->eta_anom_rho_crit,
                pfdif->eta_anom_rho_width,
                pfdif->eta_anom_use_compact_environment_gate);
#if NON_BAROTROPIC_EOS
            smooth *= electric_geometry::CovariantAnomalousPressureGate(
                w(IPR, k, j, i), pfdif->eta_anom_pgas_crit,
                pfdif->eta_anom_pgas_width,
                pfdif->eta_anom_use_compact_environment_gate);
#endif
            eta_local += effective_eta_anom * smooth;
          }
          const Real eta_uncapped = eta_local;
          if (use_qcap && (eta_model_jsq > static_cast<Real>(TINY_NUMBER))) {
            Real qcap = std::max(pfdif->eta_qohm_cap_abs, static_cast<Real>(0.0));
#if NON_BAROTROPIC_EOS
            if ((pfdif->eta_qohm_cap_frac > 0.0) && (dt > 0.0)) {
              const Real eint = std::max(
                  w(IPR, k, j, i)
                      / std::max(gm1, static_cast<Real>(TINY_NUMBER)),
                                         static_cast<Real>(0.0));
              qcap += pfdif->eta_qohm_cap_frac * eint / dt;
            }
#endif
            if (qcap > 0.0) {
              eta_local = std::min(eta_local, qcap / eta_model_jsq);
            }
          }
          const Real eta_cap_ratio = eta_uncapped > static_cast<Real>(TINY_NUMBER)
              ? std::max(static_cast<Real>(0.0),
                         std::min(static_cast<Real>(1.0), eta_local / eta_uncapped))
              : static_cast<Real>(1.0);
          if (!pfdif->UseResistiveEvolutionCell(bcc, k, j, i)) {
            eta_local = static_cast<Real>(0.0);
          }
          pfdif->etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = eta_local;
          pfdif->eta_trigger_alpha_cc(k, j, i) = alpha;
          pfdif->eta_trigger_smooth_cc(k, j, i) = smooth;
          pfdif->eta_cap_ratio_cc(k, j, i) = eta_cap_ratio;
          if (pfdif->CovariantElectricEvolutionEnabled()) {
            pfdif->etarget_cc_(IB1, k, j, i) = pfdif->eideal_cc_(IB1, k, j, i);
            pfdif->etarget_cc_(IB2, k, j, i) = pfdif->eideal_cc_(IB2, k, j, i);
            pfdif->etarget_cc_(IB3, k, j, i) = pfdif->eideal_cc_(IB3, k, j, i);
          }
          if (pfdif->CovariantElectricEvolutionEnabled()
              && !(pfdif->electric_initialized_)) {
            pmb->pfield->ecc(IB1, k, j, i) = pfdif->etarget_cc_(IB1, k, j, i);
            pmb->pfield->ecc(IB2, k, j, i) = pfdif->etarget_cc_(IB2, k, j, i);
            pmb->pfield->ecc(IB3, k, j, i) = pfdif->etarget_cc_(IB3, k, j, i);
          }
        }
      }
    }
#else
    // Preserve Athena++'s Newtonian Ohmic coefficient path exactly.  The
    // independent E, charge, and projected-current state belongs to the GR
    // covariant solver and is neither allocated nor advanced in this build.
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
#pragma omp simd
        for (int i = is; i <= ie; ++i) {
          const Real effective_eta_anom = pfdif->AnomalousCoefficient(i);
          const bool use_anom = effective_eta_anom > 0.0;
          Real eta_local = pfdif->eta_ohm;
          const Real jsq = SQR(pfdif->jcc(IB1, k, j, i))
                         + SQR(pfdif->jcc(IB2, k, j, i))
                         + SQR(pfdif->jcc(IB3, k, j, i));
          if (use_anom) {
            const Real jmag = std::sqrt(jsq);
            const Real bnorm = std::max(bmag(k, j, i), static_cast<Real>(TINY_NUMBER));
            const Real alpha = jmag / bnorm;
            Real smooth = electric_geometry::SmoothUnitTanh(
                (alpha - pfdif->eta_alpha_crit) / width);
            smooth *= electric_geometry::CovariantAnomalousDensityGate(
                w(IDN, k, j, i), pfdif->eta_anom_rho_crit,
                pfdif->eta_anom_rho_width,
                pfdif->eta_anom_use_compact_environment_gate);
#if NON_BAROTROPIC_EOS
            smooth *= electric_geometry::CovariantAnomalousPressureGate(
                w(IPR, k, j, i), pfdif->eta_anom_pgas_crit,
                pfdif->eta_anom_pgas_width,
                pfdif->eta_anom_use_compact_environment_gate);
#endif
            eta_local += effective_eta_anom * smooth;
          }
          if (use_qcap && (jsq > static_cast<Real>(TINY_NUMBER))) {
            Real qcap = std::max(pfdif->eta_qohm_cap_abs, static_cast<Real>(0.0));
#if NON_BAROTROPIC_EOS
            if ((pfdif->eta_qohm_cap_frac > 0.0) && (dt > 0.0)) {
              const Real eint = std::max(
                  w(IPR, k, j, i)
                      / std::max(gm1, static_cast<Real>(TINY_NUMBER)),
                                         static_cast<Real>(0.0));
              qcap += pfdif->eta_qohm_cap_frac * eint / dt;
            }
#endif
            if (qcap > 0.0) {
              eta_local = std::min(eta_local, qcap / jsq);
            }
          }
          pfdif->etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = eta_local;
        }
      }
    }
#endif
  }
  if (pfdif->CovariantElectricEvolutionEnabled()
      && !(pfdif->electric_initialized_)) {
    pfdif->electric_initialized_ = true;
  }
  if (pfdif->eta_hall != 0.0) { // Hall diffusivity is turned on
    for (int k=ks; k<=ke; k++) {
      for (int j=js; j<=je; j++) {
#pragma omp simd
        for (int i=is; i<=ie; i++)
          pfdif->etaB(FieldDiffusion::DiffProcess::hall, k,j,i) =
              pfdif->eta_hall*bmag(k,j,i)/w(IDN,k,j,i);
      }
    }
  }
  if (pfdif->eta_ad > 0.0) { // ambipolar diffusivity is turned on
    for (int k=ks; k<=ke; k++) {
      for (int j=js; j<=je; j++) {
#pragma omp simd
        for (int i=is; i<=ie; i++)
          pfdif->etaB(FieldDiffusion::DiffProcess::ambipolar, k,j,i) =
              pfdif->eta_ad*SQR(bmag(k,j,i));
      }
    }
  }
  return;
}

void FieldDiffusion::RefreshGaussDiagnostic() {
  if (!CovariantElectricEvolutionEnabled() || !electric_initialized_) return;
  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  const AthenaArray<Real> &ecc = pmb->pfield->ecc;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;
  auto densitized_e = [&](const int n, const int k, const int j, const int i) {
    const Real lapse = FullResistiveGRMHDEnabled() ? lapse_cc_(k, j, i) : 1.0;
    return lapse * sqrtg_cc_(k, j, i) * ecc(n, k, j, i);
  };

  for (int k = kl; k <= ku; ++k) {
    const int km = pmb->pmy_mesh->f3 ? k - 1 : k;
    const int kp = pmb->pmy_mesh->f3 ? k + 1 : k;
    for (int j = jl; j <= ju; ++j) {
      const int jm = pmb->pmy_mesh->f2 ? j - 1 : j;
      const int jp = pmb->pmy_mesh->f2 ? j + 1 : j;
      for (int i = il; i <= iu; ++i) {
        const Real d1_lo = InterpolateToFace(
            densitized_e(IB1, k, j, i - 1), densitized_e(IB1, k, j, i),
            pco->x1v(i - 1), pco->x1v(i), pco->x1f(i));
        const Real d1_hi = InterpolateToFace(
            densitized_e(IB1, k, j, i), densitized_e(IB1, k, j, i + 1),
            pco->x1v(i), pco->x1v(i + 1), pco->x1f(i + 1));
        Real gauss_dens = (d1_hi - d1_lo)
            / std::max(pco->x1f(i + 1) - pco->x1f(i),
                       static_cast<Real>(TINY_NUMBER));
        if (pmb->pmy_mesh->f2) {
          const Real d2_lo = InterpolateToFace(
              densitized_e(IB2, k, jm, i), densitized_e(IB2, k, j, i),
              pco->x2v(jm), pco->x2v(j), pco->x2f(j));
          const Real d2_hi = InterpolateToFace(
              densitized_e(IB2, k, j, i), densitized_e(IB2, k, jp, i),
              pco->x2v(j), pco->x2v(jp), pco->x2f(j + 1));
          gauss_dens += (d2_hi - d2_lo)
              / std::max(pco->x2f(j + 1) - pco->x2f(j),
                         static_cast<Real>(TINY_NUMBER));
        }
        if (pmb->pmy_mesh->f3) {
          const Real d3_lo = InterpolateToFace(
              densitized_e(IB3, km, j, i), densitized_e(IB3, k, j, i),
              pco->x3v(km), pco->x3v(k), pco->x3f(k));
          const Real d3_hi = InterpolateToFace(
              densitized_e(IB3, k, j, i), densitized_e(IB3, kp, j, i),
              pco->x3v(k), pco->x3v(kp), pco->x3f(k + 1));
          gauss_dens += (d3_hi - d3_lo)
              / std::max(pco->x3f(k + 1) - pco->x3f(k),
                         static_cast<Real>(TINY_NUMBER));
        }
        rhoe_gauss_diag_dens_(k, j, i) = gauss_dens;
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::CalcCurrent
//! \brief Calculate current density

void FieldDiffusion::CalcCurrent(FaceField &b) {
  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;

  int ext2 = 0,ext3 = 0;
  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;
  if (pmb->block_size.nx2 > 1) ext2 = 1;
  if (pmb->block_size.nx3 > 1) ext3 = 1;

  AthenaArray<Real> &J1 = jedge_.x1e, &J2 = jedge_.x2e, &J3 = jedge_.x3e,
                   &b1i = b.x1f, &b2i = b.x2f, &b3i = b.x3f;

  AthenaArray<Real> &area = face_area_, &len = edge_length_, &len_m1 = edge_length_m1_;

#if GENERAL_RELATIVITY
  // GR branch:
  // 1) Compute cell-centered J^i = (1/sqrt(gamma)) eps^{ijk} d_j(B_k),
  //    where B_k = gamma_kl B^l.
  // 2) Interpolate J^j and gamma_ij to edge locations and lower indices with
  //    full matrix products J_i = gamma_ij J^j.
  AthenaArray<Real> bcc(3, pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> bcov(3, pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g12cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g13cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g23cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g11cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g22cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> g33cc(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  AthenaArray<Real> sqrtgamcc(pmb->ncells3, pmb->ncells2, pmb->ncells1);

  const int il = is - 2, iu = ie + 2;
  const int jl = js - 2 * ext2, ju = je + 2 * ext2;
  const int kl = ks - 2 * ext3, ku = ke + 2 * ext3;
  pmb->pfield->CalculateCellCenteredField(b, bcc, pco, il, iu, jl, ju, kl, ku);

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      pco->CellMetric(k, j, il, iu, g_, gi_);
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const Real b1 = bcc(IB1, k, j, i);
        const Real b2 = bcc(IB2, k, j, i);
        const Real b3 = bcc(IB3, k, j, i);
        bcov(IB1, k, j, i) = g_(I11, i) * b1 + g_(I12, i) * b2 + g_(I13, i) * b3;
        bcov(IB2, k, j, i) = g_(I12, i) * b1 + g_(I22, i) * b2 + g_(I23, i) * b3;
        bcov(IB3, k, j, i) = g_(I13, i) * b1 + g_(I23, i) * b2 + g_(I33, i) * b3;
        g12cc(k, j, i) = g_(I12, i);
        g13cc(k, j, i) = g_(I13, i);
        g23cc(k, j, i) = g_(I23, i);
        g11cc(k, j, i) = g_(I11, i);
        g22cc(k, j, i) = g_(I22, i);
        g33cc(k, j, i) = g_(I33, i);
        const Real det = SpatialMetricDeterminant(g_, i);
        sqrtgamcc(k, j, i) = std::sqrt(std::max(det, static_cast<Real>(TINY_NUMBER)));
      }
    }
  }

  jcc.ZeroClear();
  const bool physical_inner_x1 = !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::inner_x1]);
  const bool physical_outer_x1 = !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::outer_x1]);
  const bool physical_inner_x2 = ext2 > 0 && !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::inner_x2]);
  const bool physical_outer_x2 = ext2 > 0 && !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::outer_x2]);
  const bool physical_inner_x3 = ext3 > 0 && !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::inner_x3]);
  const bool physical_outer_x3 = ext3 > 0 && !ClosureBoundaryCommunicates(
      pmb->pbval->block_bcs[BoundaryFace::outer_x3]);
  for (int k = ks - ext3; k <= ke + ext3; ++k) {
    for (int j = js - ext2; j <= je + ext2; ++j) {
      for (int i = is - 1; i <= ie + 1; ++i) {
        if (IsPhysicalClosureGhost(pmb, k, j, i)) continue;

        Real d1b2 = 0.0;
        Real d1b3 = 0.0;
        if (i == is && physical_inner_x1) {
          d1b2 = OneSidedQuadraticDerivative(
              pco->x1v(i), pco->x1v(i + 1), pco->x1v(i + 2),
              bcov(IB2, k, j, i), bcov(IB2, k, j, i + 1),
              bcov(IB2, k, j, i + 2));
          d1b3 = OneSidedQuadraticDerivative(
              pco->x1v(i), pco->x1v(i + 1), pco->x1v(i + 2),
              bcov(IB3, k, j, i), bcov(IB3, k, j, i + 1),
              bcov(IB3, k, j, i + 2));
        } else if (i == ie && physical_outer_x1) {
          d1b2 = OneSidedQuadraticDerivative(
              pco->x1v(i), pco->x1v(i - 1), pco->x1v(i - 2),
              bcov(IB2, k, j, i), bcov(IB2, k, j, i - 1),
              bcov(IB2, k, j, i - 2));
          d1b3 = OneSidedQuadraticDerivative(
              pco->x1v(i), pco->x1v(i - 1), pco->x1v(i - 2),
              bcov(IB3, k, j, i), bcov(IB3, k, j, i - 1),
              bcov(IB3, k, j, i - 2));
        } else {
          const Real dx1 = pco->x1v(i + 1) - pco->x1v(i - 1);
          d1b2 = (bcov(IB2, k, j, i + 1) - bcov(IB2, k, j, i - 1)) / dx1;
          d1b3 = (bcov(IB3, k, j, i + 1) - bcov(IB3, k, j, i - 1)) / dx1;
        }

        Real d2b1 = 0.0, d2b3 = 0.0;
        if (ext2 > 0) {
          if (j == js && physical_inner_x2) {
            d2b1 = OneSidedQuadraticDerivative(
                pco->x2v(j), pco->x2v(j + 1), pco->x2v(j + 2),
                bcov(IB1, k, j, i), bcov(IB1, k, j + 1, i),
                bcov(IB1, k, j + 2, i));
            d2b3 = OneSidedQuadraticDerivative(
                pco->x2v(j), pco->x2v(j + 1), pco->x2v(j + 2),
                bcov(IB3, k, j, i), bcov(IB3, k, j + 1, i),
                bcov(IB3, k, j + 2, i));
          } else if (j == je && physical_outer_x2) {
            d2b1 = OneSidedQuadraticDerivative(
                pco->x2v(j), pco->x2v(j - 1), pco->x2v(j - 2),
                bcov(IB1, k, j, i), bcov(IB1, k, j - 1, i),
                bcov(IB1, k, j - 2, i));
            d2b3 = OneSidedQuadraticDerivative(
                pco->x2v(j), pco->x2v(j - 1), pco->x2v(j - 2),
                bcov(IB3, k, j, i), bcov(IB3, k, j - 1, i),
                bcov(IB3, k, j - 2, i));
          } else {
            const Real dx2 = pco->x2v(j + 1) - pco->x2v(j - 1);
            d2b1 = (bcov(IB1, k, j + 1, i) - bcov(IB1, k, j - 1, i)) / dx2;
            d2b3 = (bcov(IB3, k, j + 1, i) - bcov(IB3, k, j - 1, i)) / dx2;
          }
        }

        Real d3b1 = 0.0, d3b2 = 0.0;
        if (ext3 > 0) {
          if (k == ks && physical_inner_x3) {
            d3b1 = OneSidedQuadraticDerivative(
                pco->x3v(k), pco->x3v(k + 1), pco->x3v(k + 2),
                bcov(IB1, k, j, i), bcov(IB1, k + 1, j, i),
                bcov(IB1, k + 2, j, i));
            d3b2 = OneSidedQuadraticDerivative(
                pco->x3v(k), pco->x3v(k + 1), pco->x3v(k + 2),
                bcov(IB2, k, j, i), bcov(IB2, k + 1, j, i),
                bcov(IB2, k + 2, j, i));
          } else if (k == ke && physical_outer_x3) {
            d3b1 = OneSidedQuadraticDerivative(
                pco->x3v(k), pco->x3v(k - 1), pco->x3v(k - 2),
                bcov(IB1, k, j, i), bcov(IB1, k - 1, j, i),
                bcov(IB1, k - 2, j, i));
            d3b2 = OneSidedQuadraticDerivative(
                pco->x3v(k), pco->x3v(k - 1), pco->x3v(k - 2),
                bcov(IB2, k, j, i), bcov(IB2, k - 1, j, i),
                bcov(IB2, k - 2, j, i));
          } else {
            const Real dx3 = pco->x3v(k + 1) - pco->x3v(k - 1);
            d3b1 = (bcov(IB1, k + 1, j, i) - bcov(IB1, k - 1, j, i)) / dx3;
            d3b2 = (bcov(IB2, k + 1, j, i) - bcov(IB2, k - 1, j, i)) / dx3;
          }
        }

        const Real inv_sqrtgam = 1.0 / sqrtgamcc(k, j, i);
        jcc(IB1, k, j, i) = (d2b3 - d3b2) * inv_sqrtgam;
        jcc(IB2, k, j, i) = (d3b1 - d1b3) * inv_sqrtgam;
        jcc(IB3, k, j, i) = (d1b2 - d2b1) * inv_sqrtgam;
      }
    }
  }

  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        if (!std::isfinite(jcc(IB1, k, j, i))
            || !std::isfinite(jcc(IB2, k, j, i))
            || !std::isfinite(jcc(IB3, k, j, i))) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FieldDiffusion::CalcCurrent" << std::endl
              << "The GR curl(B) current is non-finite in MeshBlock gid="
              << pmb->gid << " at (k,j,i)=(" << k << "," << j << "," << i
              << "); J=(" << jcc(IB1, k, j, i) << ","
              << jcc(IB2, k, j, i) << "," << jcc(IB3, k, j, i)
              << "), Bcon=(" << bcc(IB1, k, j, i) << ","
              << bcc(IB2, k, j, i) << "," << bcc(IB3, k, j, i)
              << "), Bcov_i=(" << bcov(IB1, k, j, i) << ","
              << bcov(IB2, k, j, i) << "," << bcov(IB3, k, j, i)
              << "), Bcov_im=(" << bcov(IB1, k, j, i - 1) << ","
              << bcov(IB2, k, j, i - 1) << "," << bcov(IB3, k, j, i - 1)
              << "), Bcov_ip=(" << bcov(IB1, k, j, i + 1) << ","
              << bcov(IB2, k, j, i + 1) << "," << bcov(IB3, k, j, i + 1)
              << "), Bcov_ip2=(" << bcov(IB1, k, j, i + 2) << ","
              << bcov(IB2, k, j, i + 2) << "," << bcov(IB3, k, j, i + 2)
              << "), Bcov_jm=(" << bcov(IB1, k, j - ext2, i) << ","
              << bcov(IB2, k, j - ext2, i) << ","
              << bcov(IB3, k, j - ext2, i)
              << "), Bcov_jp=(" << bcov(IB1, k, j + ext2, i) << ","
              << bcov(IB2, k, j + ext2, i) << ","
              << bcov(IB3, k, j + ext2, i)
              << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
      }
    }
  }

  J1.ZeroClear();
  J2.ZeroClear();
  J3.ZeroClear();

  for (int k = ks; k <= ke + ext3; ++k) {
    for (int j = js; j <= je + ext2; ++j) {
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        Real ju1 = 0.0;
        Real ju2 = 0.0;
        Real ju3 = 0.0;
        Real g11e = 0.0, g12e = 0.0, g13e = 0.0;
        if (ext2 > 0 && ext3 > 0) {
          ju1 = 0.25 * (jcc(IB1, k, j, i) + jcc(IB1, k, j - 1, i)
                      + jcc(IB1, k - 1, j, i) + jcc(IB1, k - 1, j - 1, i));
          ju2 = 0.25 * (jcc(IB2, k, j, i) + jcc(IB2, k, j - 1, i)
                      + jcc(IB2, k - 1, j, i) + jcc(IB2, k - 1, j - 1, i));
          ju3 = 0.25 * (jcc(IB3, k, j, i) + jcc(IB3, k, j - 1, i)
                      + jcc(IB3, k - 1, j, i) + jcc(IB3, k - 1, j - 1, i));
          g11e = 0.25 * (g11cc(k, j, i) + g11cc(k, j - 1, i)
                       + g11cc(k - 1, j, i) + g11cc(k - 1, j - 1, i));
          g12e = 0.25 * (g12cc(k, j, i) + g12cc(k, j - 1, i)
                       + g12cc(k - 1, j, i) + g12cc(k - 1, j - 1, i));
          g13e = 0.25 * (g13cc(k, j, i) + g13cc(k, j - 1, i)
                       + g13cc(k - 1, j, i) + g13cc(k - 1, j - 1, i));
        } else if (ext2 > 0) {
          ju1 = 0.5 * (jcc(IB1, ks, j, i) + jcc(IB1, ks, j - 1, i));
          ju2 = 0.5 * (jcc(IB2, ks, j, i) + jcc(IB2, ks, j - 1, i));
          ju3 = 0.5 * (jcc(IB3, ks, j, i) + jcc(IB3, ks, j - 1, i));
          g11e = 0.5 * (g11cc(ks, j, i) + g11cc(ks, j - 1, i));
          g12e = 0.5 * (g12cc(ks, j, i) + g12cc(ks, j - 1, i));
          g13e = 0.5 * (g13cc(ks, j, i) + g13cc(ks, j - 1, i));
        } else if (ext3 > 0) {
          ju1 = 0.5 * (jcc(IB1, k, js, i) + jcc(IB1, k - 1, js, i));
          ju2 = 0.5 * (jcc(IB2, k, js, i) + jcc(IB2, k - 1, js, i));
          ju3 = 0.5 * (jcc(IB3, k, js, i) + jcc(IB3, k - 1, js, i));
          g11e = 0.5 * (g11cc(k, js, i) + g11cc(k - 1, js, i));
          g12e = 0.5 * (g12cc(k, js, i) + g12cc(k - 1, js, i));
          g13e = 0.5 * (g13cc(k, js, i) + g13cc(k - 1, js, i));
        } else {
          ju1 = jcc(IB1, ks, js, i);
          ju2 = jcc(IB2, ks, js, i);
          ju3 = jcc(IB3, ks, js, i);
          g11e = g11cc(ks, js, i);
          g12e = g12cc(ks, js, i);
          g13e = g13cc(ks, js, i);
        }
        J1(k, j, i) = g11e * ju1 + g12e * ju2 + g13e * ju3;
      }
    }
  }

  for (int k = ks; k <= ke + ext3; ++k) {
    for (int j = js; j <= je + ext2; ++j) {
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        Real ju1 = 0.0;
        Real ju2 = 0.0;
        Real ju3 = 0.0;
        Real g12e = 0.0, g22e = 0.0, g23e = 0.0;
        if (ext3 > 0) {
          ju1 = 0.25 * (jcc(IB1, k, j, i) + jcc(IB1, k, j, i - 1)
                      + jcc(IB1, k - 1, j, i) + jcc(IB1, k - 1, j, i - 1));
          ju2 = 0.25 * (jcc(IB2, k, j, i) + jcc(IB2, k, j, i - 1)
                      + jcc(IB2, k - 1, j, i) + jcc(IB2, k - 1, j, i - 1));
          ju3 = 0.25 * (jcc(IB3, k, j, i) + jcc(IB3, k, j, i - 1)
                      + jcc(IB3, k - 1, j, i) + jcc(IB3, k - 1, j, i - 1));
          g12e = 0.25 * (g12cc(k, j, i) + g12cc(k, j, i - 1)
                       + g12cc(k - 1, j, i) + g12cc(k - 1, j, i - 1));
          g22e = 0.25 * (g22cc(k, j, i) + g22cc(k, j, i - 1)
                       + g22cc(k - 1, j, i) + g22cc(k - 1, j, i - 1));
          g23e = 0.25 * (g23cc(k, j, i) + g23cc(k, j, i - 1)
                       + g23cc(k - 1, j, i) + g23cc(k - 1, j, i - 1));
        } else {
          ju1 = 0.5 * (jcc(IB1, ks, j, i) + jcc(IB1, ks, j, i - 1));
          ju2 = 0.5 * (jcc(IB2, ks, j, i) + jcc(IB2, ks, j, i - 1));
          ju3 = 0.5 * (jcc(IB3, ks, j, i) + jcc(IB3, ks, j, i - 1));
          g12e = 0.5 * (g12cc(ks, j, i) + g12cc(ks, j, i - 1));
          g22e = 0.5 * (g22cc(ks, j, i) + g22cc(ks, j, i - 1));
          g23e = 0.5 * (g23cc(ks, j, i) + g23cc(ks, j, i - 1));
        }
        J2(k, j, i) = g12e * ju1 + g22e * ju2 + g23e * ju3;
      }
    }
  }

  for (int k = ks; k <= ke + ext3; ++k) {
    for (int j = js; j <= je + ext2; ++j) {
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        Real ju1 = 0.0;
        Real ju2 = 0.0;
        Real ju3 = 0.0;
        Real g13e = 0.0, g23e = 0.0, g33e = 0.0;
        if (ext2 > 0) {
          ju1 = 0.25 * (jcc(IB1, k, j, i) + jcc(IB1, k, j, i - 1)
                      + jcc(IB1, k, j - 1, i) + jcc(IB1, k, j - 1, i - 1));
          ju2 = 0.25 * (jcc(IB2, k, j, i) + jcc(IB2, k, j, i - 1)
                      + jcc(IB2, k, j - 1, i) + jcc(IB2, k, j - 1, i - 1));
          ju3 = 0.25 * (jcc(IB3, k, j, i) + jcc(IB3, k, j, i - 1)
                      + jcc(IB3, k, j - 1, i) + jcc(IB3, k, j - 1, i - 1));
          g13e = 0.25 * (g13cc(k, j, i) + g13cc(k, j, i - 1)
                       + g13cc(k, j - 1, i) + g13cc(k, j - 1, i - 1));
          g23e = 0.25 * (g23cc(k, j, i) + g23cc(k, j, i - 1)
                       + g23cc(k, j - 1, i) + g23cc(k, j - 1, i - 1));
          g33e = 0.25 * (g33cc(k, j, i) + g33cc(k, j, i - 1)
                       + g33cc(k, j - 1, i) + g33cc(k, j - 1, i - 1));
        } else {
          ju1 = 0.5 * (jcc(IB1, k, js, i) + jcc(IB1, k, js, i - 1));
          ju2 = 0.5 * (jcc(IB2, k, js, i) + jcc(IB2, k, js, i - 1));
          ju3 = 0.5 * (jcc(IB3, k, js, i) + jcc(IB3, k, js, i - 1));
          g13e = 0.5 * (g13cc(k, js, i) + g13cc(k, js, i - 1));
          g23e = 0.5 * (g23cc(k, js, i) + g23cc(k, js, i - 1));
          g33e = 0.5 * (g33cc(k, js, i) + g33cc(k, js, i - 1));
        }
        J3(k, j, i) = g13e * ju1 + g23e * ju2 + g33e * ju3;
      }
    }
  }
  return;
#endif  // GENERAL_RELATIVITY

  for (int k=ks-ext3; k<=ke+2*ext3; ++k) {
    for (int j=js-2*ext2; j<=je+2*ext2; ++j) {
      pco->VolCenterFace2Area(k-ext3, j, is-2, ie+1, area);
      pco->VolCenter3Length(k-ext3, j, is-2, ie+2, len);
#pragma omp simd
      for (int i=is-1; i<=ie+2; ++i) {
        J2(k,j,i) = -(len(i)*b3i(k,j,i) - len(i-1)*b3i(k,j,i-1))/area(i-1);
      }
    }
  }

  for (int k=ks-2*ext3; k<=ke+2*ext3; ++k) {
    for (int j=js-ext2; j<=je+2*ext2; ++j) {
      pco->VolCenterFace3Area(k, j-ext2, is-2, ie+1, area);
      pco->VolCenter2Length(k, j-ext2, is-2, ie+2, len);
#pragma omp simd
      for (int i=is-1; i<=ie+2; ++i) {
        J3(k,j,i) = (len(i)*b2i(k,j,i) - len(i-1)*b2i(k,j,i-1))/area(i-1);
      }
    }
  }

  if (pmb->block_size.nx2 > 1) {
    for (int k=ks-ext3; k<=ke+2*ext3; ++k) {
      for (int j=js-1; j<=je+2; ++j) {
        pco->VolCenterFace1Area(k-ext3, j-1, is-2, ie+2, area);
        pco->VolCenter3Length(k-ext3, j-1, is-2, ie+2, len_m1);
        pco->VolCenter3Length(k-ext3, j  , is-2, ie+2, len);
#pragma omp simd
        for (int i=is-2; i<=ie+2; ++i) {
          J1(k,j,i) = (len(i)*b3i(k,j,i) - len_m1(i)*b3i(k,j-1,i))/area(i);
        }
      }
    }

    for (int k=ks-2*ext3; k<=ke+2*ext3; ++k) {
      for (int j=js-1; j<=je+2; ++j) {
        pco->VolCenterFace3Area(k, j-1, is-2, ie+1, area);
        pco->VolCenter1Length(k, j-1, is-2, ie+1, len_m1);
        pco->VolCenter1Length(k, j  , is-2, ie+1, len);
#pragma omp simd
        for (int i=is-1; i<=ie+2; ++i) {
          J3(k,j,i) -= (len(i-1)*b1i(k,j,i) - len_m1(i-1)*b1i(k,j-1,i))/area(i-1);
        }
      }
    }
  }

  if (pmb->block_size.nx3 > 1) {
    for (int k=ks-1; k<=ke+2; ++k) {
      for (int j=js-1; j<=je+2; ++j) {
        pco->VolCenterFace1Area(k-1, j-1, is-2, ie+2, area);
        pco->VolCenter2Length(k-1, j-1, is-2, ie+2, len_m1);
        pco->VolCenter2Length(k  , j-1, is-2, ie+2, len);
#pragma omp simd
        for (int i=is-2; i<=ie+2; ++i) {
          J1(k,j,i) -= (len(i)*b2i(k,j,i) - len_m1(i)*b2i(k-1,j,i))/area(i);
        }
      }
    }

    for (int k=ks-1; k<=ke+2; ++k) {
      for (int j=js-2; j<=je+2; ++j) {
        pco->VolCenterFace2Area(k-1, j, is-2, ie+1, area);
        pco->VolCenter1Length(k-1, j, is-2, ie+1, len_m1);
        pco->VolCenter1Length(k  , j, is-2, ie+1, len);
#pragma omp simd
        for (int i=is-1; i<=ie+2; ++i) {
          J2(k,j,i) += (len(i-1)*b1i(k,j,i) - len_m1(i-1)*b1i(k-1,j,i))/area(i-1);
        }
      }
    }
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::OhmicEMF
//! \brief EMF from Ohmic resistivity

void FieldDiffusion::OhmicEMF(const FaceField &b, const AthenaArray<Real> &bc,
                              EdgeField &e) {
  MeshBlock *pmb = pmy_block;
  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;

  AthenaArray<Real> &e1 = e.x1e, &e2 = e.x2e, &e3 = e.x3e,
                    &J1 = jedge_.x1e, &J2 = jedge_.x2e, &J3 = jedge_.x3e;

  const bool flat_vnv_1d = (pmb->block_size.nx2 == 1
                         && std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0
                         && !(electric_hydro_coupling));
  if (flat_vnv_1d) {
    const bool periodic_x1 =
        (pmb->pbval->block_bcs[BoundaryFace::inner_x1] == BoundaryFlag::periodic
      && pmb->pbval->block_bcs[BoundaryFace::outer_x1] == BoundaryFlag::periodic);
    const Real xmin = pmb->pmy_mesh->mesh_size.x1min;
    const Real xmax = pmb->pmy_mesh->mesh_size.x1max;
    const Real dx = (xmax - xmin) / static_cast<Real>(pmb->pmy_mesh->mesh_size.nx1);
    for (int i = is; i <= ie + 1; ++i) {
      int il = i - 1;
      int ir = i;
      if (periodic_x1) {
        if (i == is) il = ie;
        if (i == ie + 1) ir = is;
      } else {
        il = std::max(is, il);
        ir = std::min(ie, ir);
      }
      if (CovariantElectricEvolutionEnabled() && electric_initialized_) {
        e2(ks, js, i) += 0.5 * (pmb->pfield->ecc(IB2, ks, js, il)
                              + pmb->pfield->ecc(IB2, ks, js, ir));
      }
      e2(ke + 1, js, i) = e2(ks, js, i);
      const Real eta_face = 0.5 * (etaB(ohmic, ks, js, il) + etaB(ohmic, ks, js, ir));
      e3(ks, js, i) += eta_face * (b.x2f(ks, js, ir) - b.x2f(ks, js, il)) / dx;
      e3(ks, je + 1, i) = e3(ks, js, i);
    }
    return;
  }

  if (CovariantElectricEvolutionEnabled() && electric_initialized_) {
    const AthenaArray<Real> &ecc = pmb->pfield->ecc;
    if (pmb->block_size.nx2 == 1) {
      for (int i = is; i <= ie + 1; ++i) {
        e2(ks, js, i) += 0.5 * (ecc(IB2, ks, js, i - 1) + ecc(IB2, ks, js, i));
        e2(ke + 1, js, i) = e2(ks, js, i);
        e3(ks, js, i) += 0.5 * (ecc(IB3, ks, js, i - 1) + ecc(IB3, ks, js, i));
        e3(ks, je + 1, i) = e3(ks, js, i);
      }
      return;
    }
    if (pmb->block_size.nx3 == 1) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie + 1; ++i) {
          e2(ks, j, i) += 0.5 * (ecc(IB2, ks, j, i - 1) + ecc(IB2, ks, j, i));
          e2(ke + 1, j, i) = e2(ks, j, i);
        }
      }
      for (int j = js; j <= je + 1; ++j) {
        for (int i = is; i <= ie; ++i) {
          e1(ks, j, i) += 0.5 * (ecc(IB1, ks, j - 1, i) + ecc(IB1, ks, j, i));
          e1(ke + 1, j, i) = e1(ks, j, i);
        }
      }
      for (int j = js; j <= je + 1; ++j) {
        for (int i = is; i <= ie + 1; ++i) {
          e3(ks, j, i) += 0.25 * (ecc(IB3, ks, j - 1, i - 1) + ecc(IB3, ks, j - 1, i)
                                 + ecc(IB3, ks, j, i - 1) + ecc(IB3, ks, j, i));
        }
      }
      return;
    }
    for (int k = ks; k <= ke + 1; ++k) {
      for (int j = js; j <= je + 1; ++j) {
        for (int i = is; i <= ie + 1; ++i) {
          e1(k, j, i) += 0.25 * (ecc(IB1, k - 1, j - 1, i) + ecc(IB1, k - 1, j, i)
                                + ecc(IB1, k, j - 1, i) + ecc(IB1, k, j, i));
          e2(k, j, i) += 0.25 * (ecc(IB2, k - 1, j, i - 1) + ecc(IB2, k - 1, j, i)
                                + ecc(IB2, k, j, i - 1) + ecc(IB2, k, j, i));
          e3(k, j, i) += 0.25 * (ecc(IB3, k, j - 1, i - 1) + ecc(IB3, k, j - 1, i)
                                + ecc(IB3, k, j, i - 1) + ecc(IB3, k, j, i));
        }
      }
    }
    return;
  }

#if GENERAL_RELATIVITY
  auto x1_edge_state = [&](int k, int j, int i, Real *g11, Real *g12, Real *g13,
                           Real *g22, Real *g23, Real *g33,
                           Real *uu1, Real *uu2, Real *uu3, Real *rhoe) {
    const int km = (pmb->block_size.nx3 > 1 ? k - 1 : ks);
    const int jm = (pmb->block_size.nx2 > 1 ? j - 1 : js);
    *g11 = *g12 = *g13 = *g22 = *g23 = *g33 = 0.0;
    *uu1 = *uu2 = *uu3 = *rhoe = 0.0;
    int n = 0;
    for (int kk = km; kk <= k; ++kk) {
      for (int jj = jm; jj <= j; ++jj) {
        pmb->pcoord->CellMetric(kk, jj, i, i, g_, gi_);
        *g11 += g_(I11, i); *g12 += g_(I12, i); *g13 += g_(I13, i);
        *g22 += g_(I22, i); *g23 += g_(I23, i); *g33 += g_(I33, i);
        *uu1 += pmb->phydro->w(IVX, kk, jj, i);
        *uu2 += pmb->phydro->w(IVY, kk, jj, i);
        *uu3 += pmb->phydro->w(IVZ, kk, jj, i);
        *rhoe += rhoe_cc(kk, jj, i);
        ++n;
      }
    }
    const Real invn = 1.0 / static_cast<Real>(std::max(n, 1));
    *g11 *= invn; *g12 *= invn; *g13 *= invn;
    *g22 *= invn; *g23 *= invn; *g33 *= invn;
    *uu1 *= invn; *uu2 *= invn; *uu3 *= invn; *rhoe *= invn;
  };

  auto x2_edge_state = [&](int k, int j, int i, Real *g11, Real *g12, Real *g13,
                           Real *g22, Real *g23, Real *g33,
                           Real *uu1, Real *uu2, Real *uu3, Real *rhoe) {
    const int km = (pmb->block_size.nx3 > 1 ? k - 1 : ks);
    const int im = i - 1;
    *g11 = *g12 = *g13 = *g22 = *g23 = *g33 = 0.0;
    *uu1 = *uu2 = *uu3 = *rhoe = 0.0;
    int n = 0;
    for (int kk = km; kk <= k; ++kk) {
      for (int ii = im; ii <= i; ++ii) {
        pmb->pcoord->CellMetric(kk, j, ii, ii, g_, gi_);
        *g11 += g_(I11, ii); *g12 += g_(I12, ii); *g13 += g_(I13, ii);
        *g22 += g_(I22, ii); *g23 += g_(I23, ii); *g33 += g_(I33, ii);
        *uu1 += pmb->phydro->w(IVX, kk, j, ii);
        *uu2 += pmb->phydro->w(IVY, kk, j, ii);
        *uu3 += pmb->phydro->w(IVZ, kk, j, ii);
        *rhoe += rhoe_cc(kk, j, ii);
        ++n;
      }
    }
    const Real invn = 1.0 / static_cast<Real>(std::max(n, 1));
    *g11 *= invn; *g12 *= invn; *g13 *= invn;
    *g22 *= invn; *g23 *= invn; *g33 *= invn;
    *uu1 *= invn; *uu2 *= invn; *uu3 *= invn; *rhoe *= invn;
  };

  auto x3_edge_state = [&](int k, int j, int i, Real *g11, Real *g12, Real *g13,
                           Real *g22, Real *g23, Real *g33,
                           Real *uu1, Real *uu2, Real *uu3, Real *rhoe) {
    const int jm = (pmb->block_size.nx2 > 1 ? j - 1 : js);
    const int im = i - 1;
    *g11 = *g12 = *g13 = *g22 = *g23 = *g33 = 0.0;
    *uu1 = *uu2 = *uu3 = *rhoe = 0.0;
    int n = 0;
    for (int jj = jm; jj <= j; ++jj) {
      for (int ii = im; ii <= i; ++ii) {
        pmb->pcoord->CellMetric(k, jj, ii, ii, g_, gi_);
        *g11 += g_(I11, ii); *g12 += g_(I12, ii); *g13 += g_(I13, ii);
        *g22 += g_(I22, ii); *g23 += g_(I23, ii); *g33 += g_(I33, ii);
        *uu1 += pmb->phydro->w(IVX, k, jj, ii);
        *uu2 += pmb->phydro->w(IVY, k, jj, ii);
        *uu3 += pmb->phydro->w(IVZ, k, jj, ii);
        *rhoe += rhoe_cc(k, jj, ii);
        ++n;
      }
    }
    const Real invn = 1.0 / static_cast<Real>(std::max(n, 1));
    *g11 *= invn; *g12 *= invn; *g13 *= invn;
    *g22 *= invn; *g23 *= invn; *g33 *= invn;
    *uu1 *= invn; *uu2 *= invn; *uu3 *= invn; *rhoe *= invn;
  };

  if (pmb->block_size.nx2 == 1) {
    for (int i = is; i <= ie + 1; ++i) {
      const Real eta_O = 0.5 * (etaB(ohmic, ks, js, i - 1) + etaB(ohmic, ks, js, i));
      Real g11 = 0.0, g12 = 0.0, g13 = 0.0, g22 = 0.0, g23 = 0.0, g33 = 0.0;
      Real uu1 = 0.0, uu2 = 0.0, uu3 = 0.0, rhoe = 0.0;
      x2_edge_state(ks, js, i, &g11, &g12, &g13, &g22, &g23, &g33,
                    &uu1, &uu2, &uu3, &rhoe);
      Real e1_cov = 0.0, e2_cov = 0.0, e3_cov = 0.0;
      ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                     uu1, uu2, uu3, rhoe,
                                     0.0, J2(ks, js, i), J3(ks, js, i), eta_O,
                                     &e1_cov, &e2_cov, &e3_cov);
      e2(ks, js, i) += e2_cov;
      e2(ke + 1, js, i) = e2(ks, js, i);
      e3(ks, js, i) += e3_cov;
      e3(ks, je + 1, i) = e3(ks, js, i);
    }
    return;
  }

  if (pmb->block_size.nx3 == 1) {
    for (int j = js; j <= je + 1; ++j) {
      for (int i = is; i <= ie + 1; ++i) {
        Real intJ1 = J1(ks, j, i);
        Real intJ2 = 0.25 * (J2(ks, j, i) + J2(ks, j, i + 1)
                           + J2(ks, j - 1, i) + J2(ks, j - 1, i + 1));
        Real intJ3 = 0.5 * (J3(ks, j, i) + J3(ks, j, i + 1));
        Real eta_O = 0.5 * (etaB(ohmic, ks, j, i) + etaB(ohmic, ks, j - 1, i));
        Real g11 = 0.0, g12 = 0.0, g13 = 0.0, g22 = 0.0, g23 = 0.0, g33 = 0.0;
        Real uu1 = 0.0, uu2 = 0.0, uu3 = 0.0, rhoe = 0.0;
        x1_edge_state(ks, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        Real e1_cov = 0.0, e2_cov = 0.0, e3_cov = 0.0;
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e1(ks, j, i) += e1_cov;
        e1(ke + 1, j, i) = e1(ks, j, i);

        intJ1 = 0.25 * (J1(ks, j, i) + J1(ks, j + 1, i)
                      + J1(ks, j, i - 1) + J1(ks, j + 1, i - 1));
        intJ2 = J2(ks, j, i);
        intJ3 = 0.5 * (J3(ks, j, i) + J3(ks, j + 1, i));
        eta_O = 0.5 * (etaB(ohmic, ks, j, i) + etaB(ohmic, ks, j, i - 1));
        x2_edge_state(ks, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e2(ks, j, i) += e2_cov;
        e2(ke + 1, j, i) = e2(ks, j, i);

        intJ1 = 0.5 * (J1(ks, j, i) + J1(ks, j, i - 1));
        intJ2 = 0.5 * (J2(ks, j, i) + J2(ks, j - 1, i));
        intJ3 = J3(ks, j, i);
        eta_O = 0.25 * (etaB(ohmic, ks, j, i) + etaB(ohmic, ks, j, i - 1)
                      + etaB(ohmic, ks, j - 1, i) + etaB(ohmic, ks, j - 1, i - 1));
        x3_edge_state(ks, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e3(ks, j, i) += e3_cov;
      }
    }
    return;
  }

  for (int k = ks; k <= ke + 1; ++k) {
    for (int j = js; j <= je + 1; ++j) {
      for (int i = is; i <= ie + 1; ++i) {
        Real intJ1 = J1(k, j, i);
        Real intJ2 = 0.25 * (J2(k, j, i) + J2(k, j, i + 1)
                           + J2(k, j - 1, i) + J2(k, j - 1, i + 1));
        Real intJ3 = 0.25 * (J3(k, j, i) + J3(k, j, i + 1)
                           + J3(k - 1, j, i) + J3(k - 1, j, i + 1));
        Real eta_O = 0.25 * (etaB(ohmic, k, j, i) + etaB(ohmic, k, j - 1, i)
                           + etaB(ohmic, k - 1, j, i) + etaB(ohmic, k - 1, j - 1, i));
        Real g11 = 0.0, g12 = 0.0, g13 = 0.0, g22 = 0.0, g23 = 0.0, g33 = 0.0;
        Real uu1 = 0.0, uu2 = 0.0, uu3 = 0.0, rhoe = 0.0;
        x1_edge_state(k, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        Real e1_cov = 0.0, e2_cov = 0.0, e3_cov = 0.0;
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e1(k, j, i) += e1_cov;

        intJ1 = 0.25 * (J1(k, j, i) + J1(k, j + 1, i)
                      + J1(k, j, i - 1) + J1(k, j + 1, i - 1));
        intJ2 = J2(k, j, i);
        intJ3 = 0.25 * (J3(k, j, i) + J3(k, j + 1, i)
                      + J3(k - 1, j, i) + J3(k - 1, j + 1, i));
        eta_O = 0.25 * (etaB(ohmic, k, j, i) + etaB(ohmic, k, j, i - 1)
                      + etaB(ohmic, k - 1, j, i) + etaB(ohmic, k - 1, j, i - 1));
        x2_edge_state(k, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e2(k, j, i) += e2_cov;

        intJ1 = 0.25 * (J1(k, j, i) + J1(k, j, i - 1)
                      + J1(k + 1, j, i) + J1(k + 1, j, i - 1));
        intJ2 = 0.25 * (J2(k, j, i) + J2(k, j - 1, i)
                      + J2(k + 1, j, i) + J2(k + 1, j - 1, i));
        intJ3 = J3(k, j, i);
        eta_O = 0.25 * (etaB(ohmic, k, j, i) + etaB(ohmic, k, j, i - 1)
                      + etaB(ohmic, k, j - 1, i) + etaB(ohmic, k, j - 1, i - 1));
        x3_edge_state(k, j, i, &g11, &g12, &g13, &g22, &g23, &g33,
                      &uu1, &uu2, &uu3, &rhoe);
        ComputeCovariantResistiveField(g11, g12, g13, g22, g23, g33,
                                       uu1, uu2, uu3, rhoe,
                                       intJ1, intJ2, intJ3, eta_O,
                                       &e1_cov, &e2_cov, &e3_cov);
        e3(k, j, i) += e3_cov;
      }
    }
  }
  return;
#else
  if (pmb->block_size.nx2 == 1) {
    for (int i=is; i<=ie+1; ++i) {
      Real eta_O = 0.5*(etaB(ohmic,ks,js,i-1)+etaB(ohmic,ks,js,i));
      e2(ks  ,js  ,i) += eta_O * J2(ks,js,i);
      e2(ke+1,js  ,i)  = e2(ks,js,i);
      e3(ks  ,js  ,i) += eta_O * J3(ks,js,i);
      e3(ks  ,je+1,i)  = e3(ks,js,i);
    }
    return;
  }

  if (pmb->block_size.nx3 == 1) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        Real eta_O = 0.5*(etaB(ohmic,ks,j,i) + etaB(ohmic,ks,j-1,i));
        e1(ks  ,j,i) += eta_O * J1(ks,j,i);
        e1(ke+1,j,i)  = e1(ks,j,i);
        eta_O = 0.5*(etaB(ohmic,ks,j,i) + etaB(ohmic,ks,j,i-1));
        e2(ks  ,j,i) += eta_O * J2(ks,j,i);
        e2(ke+1,j,i)  = e2(ks,j,i);
        eta_O = 0.25*(etaB(ohmic,ks,j  ,i) + etaB(ohmic,ks,j  ,i-1)
                      + etaB(ohmic,ks,j-1,i) + etaB(ohmic,ks,j-1,i-1));
        e3(ks,  j,i) += eta_O * J3(ks,j,i);
      }
    }
    return;
  }

  for (int k=ks; k<=ke+1; ++k) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        Real eta_O = 0.25*(etaB(ohmic,k  ,j,i) + etaB(ohmic,k  ,j-1,i)
                           + etaB(ohmic,k-1,j,i) + etaB(ohmic,k-1,j-1,i));
        e1(k,j,i) += eta_O * J1(k,j,i);
        eta_O = 0.25*(etaB(ohmic,k  ,j,i) + etaB(ohmic,k  ,j,i-1)
                      + etaB(ohmic,k-1,j,i) + etaB(ohmic,k-1,j,i-1));
        e2(k,j,i) += eta_O * J2(k,j,i);
        eta_O = 0.25*(etaB(ohmic,k,j  ,i) + etaB(ohmic,k,j  ,i-1)
                      + etaB(ohmic,k,j-1,i) + etaB(ohmic,k,j-1,i-1));
        e3(k,j,i) += eta_O * J3(k,j,i);
      }
    }
  }
  return;
#endif
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::AmbipolarEMF
//! \brief EMF from ambipolar diffusion

void FieldDiffusion::AmbipolarEMF(const FaceField &b, const AthenaArray<Real> &bc,
                                  EdgeField &e) {
  MeshBlock *pmb = pmy_block;
  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;

  AthenaArray<Real> &e1 = e.x1e, &e2 = e.x2e, &e3 = e.x3e,
                    &J1 = jedge_.x1e, &J2 = jedge_.x2e, &J3 = jedge_.x3e;

  // 1D update:
  if (pmb->block_size.nx2 == 1) {
    for (int i=is; i<=ie+1; ++i) {
      Real eta_A = 0.5*(etaB(ambipolar,ks,js,i-1) + etaB(ambipolar,ks,js,i));

      Real intBx = b.x1f(ks,js,i);
      Real intBy = 0.5*(b.x2f(ks,js,i) + b.x2f(ks,js,i-1));
      Real intBz = 0.5*(b.x3f(ks,js,i) + b.x3f(ks,js,i-1));

      Real Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
      Real JdotB = J2(ks,js,i)*intBy + J3(ks,js,i)*intBz;

      e2(ks  ,js  ,i) += eta_A * (J2(ks,js,i) - JdotB*intBy/Bsq);
      e3(ks  ,js  ,i) += eta_A * (J3(ks,js,i) - JdotB*intBz/Bsq);

      e2(ke+1,js  ,i)  = e2(ks,js,i);
      e3(ks  ,je+1,i)  = e3(ks,js,i);
    }
    return;
  }

  // 2D update:
  if (pmb->block_size.nx3 == 1) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        // emf.x
        Real eta_A = 0.5*(etaB(ambipolar,ks,j,i) + etaB(ambipolar,ks,j-1,i));

        Real intJx = J1(ks,j,i);
        Real intJy = 0.25*(J2(ks,j,  i) + J2(ks,j,  i+1)
                           +J2(ks,j-1,i) + J2(ks,j-1,i+1));
        Real intJz = 0.5 *(J3(ks,j,  i)   + J3(ks,j,i+1));

        Real intBx = 0.5*(bc(IB1,ks,j,i)+bc(IB1,ks,j-1,i));
        Real intBy = b.x2f(ks,j,i);
        Real intBz = 0.5*(b.x3f(ks,j,i)+b.x3f(ks,j-1,i));

        Real Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        Real JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e1(ks  ,j,i) += eta_A * (J1(ks,j,i) - JdotB*intBx/Bsq);
        e1(ke+1,j,i)  = e1(ks,j,i);

        // emf.y
        eta_A = 0.5*(etaB(ambipolar,ks,j,i) + etaB(ambipolar,ks,j,i-1));

        intJx = 0.25*(J1(ks,j,i  ) + J1(ks,j+1,i  )
                      +J1(ks,j,i-1) + J1(ks,j+1,i-1));
        intJy = J2(ks,j,i);
        intJz = 0.5 *(J3(ks,j,i  ) + J3(ks,j+1,i));

        intBx = b.x1f(ks,j,i);
        intBy = 0.5*(bc(IB2,ks,j,i)+bc(IB2,ks,j,i-1));
        intBz = 0.5*(b.x3f(  ks,j,i)+b.x3f(  ks,j,i-1));

        Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e2(ks  ,j,i) += eta_A * (J2(ks,j,i) - JdotB*intBy/Bsq);
        e2(ke+1,j,i)  = e2(ks,j,i);

        // emf.z
        eta_A = 0.25*(etaB(ambipolar,ks,j  ,i) + etaB(ambipolar,ks,j  ,i-1)
                      + etaB(ambipolar,ks,j-1,i) + etaB(ambipolar,ks,j-1,i-1));

        intJx = 0.5*(J1(ks,j,i) + J1(ks,j,i-1));
        intJy = 0.5*(J2(ks,j,i) + J2(ks,j-1,i));
        intJz = J3(ks,j,i);

        intBx = 0.5*(b.x1f(ks,j,i) + b.x1f(ks,j-1,i));
        intBy = 0.5*(b.x2f(ks,j,i) + b.x2f(ks,j,i-1));
        intBz = 0.25*(b.x3f(ks,j  ,i) + b.x3f(ks,j  ,i-1)
                      +b.x3f(ks,j-1,i) + b.x3f(ks,j-1,i-1));

        Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e3(ks,  j,i) += eta_A * (J3(ks,j,i) - JdotB*intBz/Bsq);
      }
    }
    return;
  }

  // 3D update:
  for (int k=ks; k<=ke+1; ++k) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        // emf.x
        Real eta_A = 0.25*(etaB(ambipolar,k  ,j,i) + etaB(ambipolar,k  ,j-1,i)
                           + etaB(ambipolar,k-1,j,i) + etaB(ambipolar,k-1,j-1,i));

        Real intJx = J1(k,j,i);
        Real intJy = 0.25*(J2(k,j,  i) + J2(k,j,  i+1)
                           +J2(k,j-1,i) + J2(k,j-1,i+1));
        Real intJz = 0.25*(J3(k  ,j,i)   + J3(k  ,j,i+1)
                           +J3(k-1,j,i)   + J3(k-1,j,i+1));

        Real intBx = 0.25*(bc(IB1,k  ,j,i)+bc(IB1,k  ,j-1,i)
                           +bc(IB1,k-1,j,i)+bc(IB1,k-1,j-1,i));
        Real intBy = 0.5*(b.x2f(k,j,i) + b.x2f(k-1,j,i));
        Real intBz = 0.5*(b.x3f(k,j,i) + b.x3f(k,j-1,i));

        Real Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        Real JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e1(k,j,i) += eta_A * (J1(k,j,i) - JdotB*intBx/Bsq);

        // emf.y
        eta_A = 0.25*(etaB(ambipolar,k  ,j,i) + etaB(ambipolar,k  ,j,i-1)
                      + etaB(ambipolar,k-1,j,i) + etaB(ambipolar,k-1,j,i-1));

        intJx = 0.25*(J1(k,j,  i) + J1(k,j,  i-1)
                      +J1(k,j+1,i) + J1(k,j+1,i-1));
        intJy = J2(k,j,i);
        intJz = 0.25*(J3(k  ,j,i)   + J3(k  ,j+1,i)
                      +J3(k-1,j,i)   + J3(k-1,j+1,i));

        intBx = 0.5*(b.x1f(k,j,i) + b.x1f(k-1,j,i));
        intBy = 0.25*(bc(IB2,k  ,j,i)+bc(IB2,k  ,j,i-1)
                      +bc(IB2,k-1,j,i)+bc(IB2,k-1,j,i-1));
        intBz = 0.5*(b.x3f(k,j,i) + b.x3f(k,j,i-1));

        Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e2(k,j,i) += eta_A * (J2(k,j,i) - JdotB*intBy/Bsq);

        // emf.z
        eta_A = 0.25*(etaB(ambipolar,k,j  ,i) + etaB(ambipolar,k,j  ,i-1)
                      + etaB(ambipolar,k,j-1,i) + etaB(ambipolar,k,j-1,i-1));

        intJx = 0.25*(J1(k  ,j,i) + J1(k  ,j,i-1)
                      +J1(k+1,j,i) + J1(k+1,j,i-1));
        intJy = 0.25*(J2(k  ,j,i) + J2(k  ,j-1,i)
                      +J2(k+1,j,i) + J2(k+1,j-1,i));
        intJz = J3(k,j,i);

        intBx = 0.5*(b.x1f(k,j,i) + b.x1f(k,j-1,i));
        intBy = 0.5*(b.x2f(k,j,i) + b.x2f(k,j,i-1));
        intBz = 0.25*(bc(IB3,k,j  ,i)+bc(IB3,k,j  ,i-1)
                      +bc(IB3,k,j-1,i)+bc(IB3,k,j-1,i-1));

        Bsq   = SQR(intBx) + SQR(intBy) + SQR(intBz) + TINY_NUMBER;
        JdotB = intJx*intBx + intJy*intBy + intJz*intBz;

        e3(k,j,i) += eta_A * (J3(k,j,i) - JdotB*intBz/Bsq);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::PoyntingFlux
//! \brief Poynting flux from non-ideal MHD

void FieldDiffusion::PoyntingFlux(EdgeField &e, const AthenaArray<Real> &bc) {
  MeshBlock *pmb = pmy_block;
  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;

  AthenaArray<Real> &e1 = e.x1e, &e2 = e.x2e, &e3 = e.x3e,
                    &f1 = pflux.x1f, &f2 = pflux.x2f, &f3 = pflux.x3f;

#if GENERAL_RELATIVITY
  // In GR, e{1,2,3} are covariant edge EMFs. Use S^i=(1/sqrt(gamma))[ijk]E_j B_k.
  if (pmb->block_size.nx2 == 1) {
    pmb->pcoord->Face1Metric(ks, js, is, ie + 1, g_, gi_);
#pragma omp simd
    for (int i = is; i <= ie + 1; ++i) {
      const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                              static_cast<Real>(TINY_NUMBER)));
      const Real b1u = 0.5 * (bc(IB1, ks, js, i) + bc(IB1, ks, js, i - 1));
      const Real b2u = 0.5 * (bc(IB2, ks, js, i) + bc(IB2, ks, js, i - 1));
      const Real b3u = 0.5 * (bc(IB3, ks, js, i) + bc(IB3, ks, js, i - 1));
      const Real b2d = g_(I12, i) * b1u + g_(I22, i) * b2u + g_(I23, i) * b3u;
      const Real b3d = g_(I13, i) * b1u + g_(I23, i) * b2u + g_(I33, i) * b3u;
      f1(ks, js, i) = (e2(ks, js, i) * b3d - e3(ks, js, i) * b2d) / sqrtgam;
    }
    return;
  }

  if (pmb->block_size.nx3 == 1) {
    for (int j = js; j <= je + 1; ++j) {
      pmb->pcoord->Face1Metric(ks, j, is, ie + 1, g_, gi_);
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
        const Real b1u = 0.5 * (bc(IB1, ks, j, i) + bc(IB1, ks, j, i - 1));
        const Real b2u = 0.5 * (bc(IB2, ks, j, i) + bc(IB2, ks, j, i - 1));
        const Real b3u = 0.5 * (bc(IB3, ks, j, i) + bc(IB3, ks, j, i - 1));
        const Real b2d = g_(I12, i) * b1u + g_(I22, i) * b2u + g_(I23, i) * b3u;
        const Real b3d = g_(I13, i) * b1u + g_(I23, i) * b2u + g_(I33, i) * b3u;
        const Real e2f = e2(ks, j, i);
        const Real e3f = 0.5 * (e3(ks, j, i) + e3(ks, j + 1, i));
        f1(ks, j, i) = (e2f * b3d - e3f * b2d) / sqrtgam;
      }

      pmb->pcoord->Face2Metric(ks, j, is, ie + 1, g_, gi_);
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
        const Real b1u = 0.5 * (bc(IB1, ks, j, i) + bc(IB1, ks, j - 1, i));
        const Real b2u = 0.5 * (bc(IB2, ks, j, i) + bc(IB2, ks, j - 1, i));
        const Real b3u = 0.5 * (bc(IB3, ks, j, i) + bc(IB3, ks, j - 1, i));
        const Real b1d = g_(I11, i) * b1u + g_(I12, i) * b2u + g_(I13, i) * b3u;
        const Real b3d = g_(I13, i) * b1u + g_(I23, i) * b2u + g_(I33, i) * b3u;
        const Real e1f = e1(ks, j, i);
        const Real e3f = 0.5 * (e3(ks, j, i) + e3(ks, j, i + 1));
        f2(ks, j, i) = (e3f * b1d - e1f * b3d) / sqrtgam;
      }
    }
    return;
  }

  for (int k = ks; k <= ke + 1; ++k) {
    for (int j = js; j <= je + 1; ++j) {
      pmb->pcoord->Face1Metric(k, j, is, ie + 1, g_, gi_);
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
        const Real b1u = 0.5 * (bc(IB1, k, j, i) + bc(IB1, k, j, i - 1));
        const Real b2u = 0.5 * (bc(IB2, k, j, i) + bc(IB2, k, j, i - 1));
        const Real b3u = 0.5 * (bc(IB3, k, j, i) + bc(IB3, k, j, i - 1));
        const Real b2d = g_(I12, i) * b1u + g_(I22, i) * b2u + g_(I23, i) * b3u;
        const Real b3d = g_(I13, i) * b1u + g_(I23, i) * b2u + g_(I33, i) * b3u;
        const Real e2f = 0.5 * (e2(k, j, i) + e2(k + 1, j, i));
        const Real e3f = 0.5 * (e3(k, j, i) + e3(k, j + 1, i));
        f1(k, j, i) = (e2f * b3d - e3f * b2d) / sqrtgam;
      }

      pmb->pcoord->Face2Metric(k, j, is, ie + 1, g_, gi_);
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
        const Real b1u = 0.5 * (bc(IB1, k, j, i) + bc(IB1, k, j - 1, i));
        const Real b2u = 0.5 * (bc(IB2, k, j, i) + bc(IB2, k, j - 1, i));
        const Real b3u = 0.5 * (bc(IB3, k, j, i) + bc(IB3, k, j - 1, i));
        const Real b1d = g_(I11, i) * b1u + g_(I12, i) * b2u + g_(I13, i) * b3u;
        const Real b3d = g_(I13, i) * b1u + g_(I23, i) * b2u + g_(I33, i) * b3u;
        const Real e1f = 0.5 * (e1(k, j, i) + e1(k + 1, j, i));
        const Real e3f = 0.5 * (e3(k, j, i) + e3(k, j, i + 1));
        f2(k, j, i) = (e3f * b1d - e1f * b3d) / sqrtgam;
      }

      pmb->pcoord->Face3Metric(k, j, is, ie + 1, g_, gi_);
#pragma omp simd
      for (int i = is; i <= ie + 1; ++i) {
        const Real sqrtgam = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
        const Real b1u = 0.5 * (bc(IB1, k, j, i) + bc(IB1, k - 1, j, i));
        const Real b2u = 0.5 * (bc(IB2, k, j, i) + bc(IB2, k - 1, j, i));
        const Real b3u = 0.5 * (bc(IB3, k, j, i) + bc(IB3, k - 1, j, i));
        const Real b1d = g_(I11, i) * b1u + g_(I12, i) * b2u + g_(I13, i) * b3u;
        const Real b2d = g_(I12, i) * b1u + g_(I22, i) * b2u + g_(I23, i) * b3u;
        const Real e1f = 0.5 * (e1(k, j, i) + e1(k, j + 1, i));
        const Real e2f = 0.5 * (e2(k, j, i) + e2(k, j, i + 1));
        f3(k, j, i) = (e1f * b2d - e2f * b1d) / sqrtgam;
      }
    }
  }
  return;
#endif  // GENERAL_RELATIVITY

  // 1D update:
  if (pmb->block_size.nx2 == 1) {
#pragma omp simd
    for (int i=is; i<=ie+1; ++i) {
      f1(ks,js,i) = -0.5*(bc(IB2,ks,js,i) + bc(IB2,ks,js,i-1))*e3(ks,js,i)
                    + 0.5*(bc(IB3,ks,js,i) + bc(IB3,ks,js,i-1))*e2(ks,js,i);
    }
    return;
  }

  // 2D update:
  if (pmb->block_size.nx3 == 1) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        f1(ks,j,i) = -0.25*(bc(IB2,ks,j,i) + bc(IB2,ks,j,i-1))
                     *(e3(ks,j,i) + e3(ks,j+1,i))
                     + 0.5*(bc(IB3,ks,j,i) + bc(IB3,ks,j,i-1))*e2(ks,j,i);

        f2(ks,j,i) = -0.5*(bc(IB3,ks,j,i) + bc(IB3,ks,j-1,i))*e1(ks,j,i)
                     + 0.25*(bc(IB1,ks,j,i) + bc(IB1,ks,j-1,i))
                     *(e3(ks,j,i) + e3(ks,j,i+1));
      }
    }
    return;
  }

  // 3D update:
  for (int k=ks; k<=ke+1; ++k) {
    for (int j=js; j<=je+1; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        f1(k,j,i) = -0.25*(bc(IB2,k,j,i) + bc(IB2,k,j,i-1))
                    *(e3(k,j,i) + e3(k,j+1,i))
                    + 0.25*(bc(IB3,k,j,i) + bc(IB3,k,j,i-1))
                    *(e2(k,j,i) + e2(k+1,j,i));

        f2(k,j,i) = -0.25*(bc(IB3,k,j,i) + bc(IB3,k,j-1,i))
                    *(e1(k,j,i) + e1(k+1,j,i))
                    + 0.25*(bc(IB1,k,j,i) + bc(IB1,k,j-1,i))
                    *(e3(k,j,i) + e3(k,j,i+1));

        f3(k,j,i) = -0.25*(bc(IB1,k,j,i) + bc(IB1,k-1,j,i))
                    *(e2(k,j,i) + e2(k,j,i+1))
                    + 0.25*(bc(IB2,k,j,i) + bc(IB2,k-1,j,i))
                    *(e1(k,j,i) + e1(k,j+1,i));
      }
    }
  }
  return;
}
