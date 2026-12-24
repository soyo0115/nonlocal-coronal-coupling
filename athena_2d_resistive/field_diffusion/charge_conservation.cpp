//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file charge_conservation.cpp
//! \brief evolve densitized charge density alongside the diffusion operator

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

// Athena++ headers
#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../bvals/bvals.hpp"
#include "../../coordinates/coordinates.hpp"
#include "../../field/field.hpp"
#include "../../hydro/hydro.hpp"
#include "../../mesh/mesh.hpp"
#include "field_diffusion.hpp"

namespace {

void GetChargeBounds(MeshBlock *pmb, int *il, int *iu, int *jl, int *ju,
                     int *kl, int *ku) {
  *il = pmb->is;
  *iu = pmb->ie;
  *jl = pmb->js;
  *ju = pmb->je;
  *kl = pmb->ks;
  *ku = pmb->ke;
}

inline bool UseFlatMetricShortcut() {
  return (std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
}

inline bool UseSimplifiedFlatCharge(const FieldDiffusion *pfdif) {
  return UseFlatMetricShortcut() && !(pfdif->electric_hydro_coupling);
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

inline Real InterpolateToFace(const Real ql, const Real qr,
                              const Real xl, const Real xr,
                              const Real xf) {
  const Real dx = xr - xl;
  if (std::abs(dx) <= static_cast<Real>(TINY_NUMBER)) return 0.5 * (ql + qr);
  const Real wr = (xf - xl) / dx;
  return (static_cast<Real>(1.0) - wr) * ql + wr * qr;
}

}  // namespace

void FieldDiffusion::StartupChargeState(const bool ssprk5_4) {
  if (!field_diffusion_defined) return;
  rhoe_evolved1_.ZeroClear();
  rhoe_fl_div_.ZeroClear();
  psi1_.ZeroClear();
  psi_fl_div_.ZeroClear();
  electric_clean_fl_div_.ZeroClear();
  electric_stage_resistive_update_done_ = false;
  electric_stage_state_valid_ = false;
  if (ssprk5_4) {
    rhoe_evolved2_ = rhoe_evolved_;
    psi2_ = psi_cc_;
  }
}

void FieldDiffusion::WeightedAveCharge(AthenaArray<Real> &u_out,
                                       const AthenaArray<Real> &u_in1,
                                       const AthenaArray<Real> &u_in2,
                                       const AthenaArray<Real> &u_in3,
                                       const AthenaArray<Real> &u_in4,
                                       const Real wght[5]) {
  if (!field_diffusion_defined) return;
  int il, iu, jl, ju, kl, ku;
  GetChargeBounds(pmy_block, &il, &iu, &jl, &ju, &kl, &ku);
  if (UseSimplifiedFlatCharge(this)) {
    for (int k = kl; k <= ku; ++k) for (int j = jl; j <= ju; ++j)
#pragma omp simd
      for (int i = il; i <= iu; ++i) u_out(0, k, j, i) = 0.0;
    return;
  }

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        Real val = 0.0;
        if (wght[0] != 0.0) val += wght[0] * u_out(0, k, j, i);
        if (wght[1] != 0.0) val += wght[1] * u_in1(0, k, j, i);
        if (wght[2] != 0.0) val += wght[2] * u_in2(0, k, j, i);
        if (wght[3] != 0.0) val += wght[3] * u_in3(0, k, j, i);
        if (wght[4] != 0.0) val += wght[4] * u_in4(0, k, j, i);
        u_out(0, k, j, i) = val;
      }
    }
  }
}

void FieldDiffusion::CalculateChargeFluxes() {
  if (!field_diffusion_defined) return;
  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  int il, iu, jl, ju, kl, ku;
  GetChargeBounds(pmb, &il, &iu, &jl, &ju, &kl, &ku);
  if (UseSimplifiedFlatCharge(this)) {
    charge_flux_[X1DIR].ZeroClear();
    charge_flux_[X2DIR].ZeroClear();
    charge_flux_[X3DIR].ZeroClear();
    return;
  }

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#if GENERAL_RELATIVITY
      if (UseFlatMetricShortcut()) {
        LoadFlatMetric(il, iu + 1, g_, gi_);
      } else {
        pco->Face1Metric(k, j, il, iu + 1, g_, gi_);
      }
#endif
      for (int i = il; i <= iu + 1; ++i) {
        const int ilc = (i == il ? il : i - 1);
        const int irc = (i > iu ? iu : i);
        const Real jface =
            0.5 * (jcc(IB1, k, j, ilc) + jcc(IB1, k, j, irc));
#if GENERAL_RELATIVITY
        const Real sqrtg = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                              static_cast<Real>(TINY_NUMBER)));
#else
        const Real sqrtg = 1.0;
#endif
        charge_flux_[X1DIR](k, j, i) = sqrtg * jface;
      }
    }
  }

  if (pmb->block_size.nx2 > 1) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju + 1; ++j) {
#if GENERAL_RELATIVITY
        if (UseFlatMetricShortcut()) {
          LoadFlatMetric(il, iu, g_, gi_);
        } else {
          pco->Face2Metric(k, j, il, iu, g_, gi_);
        }
#endif
        for (int i = il; i <= iu; ++i) {
          const int jlc = (j == jl ? jl : j - 1);
          const int jrc = (j > ju ? ju : j);
          const Real jface =
              0.5 * (jcc(IB2, k, jlc, i) + jcc(IB2, k, jrc, i));
#if GENERAL_RELATIVITY
          const Real sqrtg = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
#else
          const Real sqrtg = 1.0;
#endif
          charge_flux_[X2DIR](k, j, i) = sqrtg * jface;
        }
      }
    }
  } else {
    charge_flux_[X2DIR].ZeroClear();
  }

  if (pmb->block_size.nx3 > 1) {
    for (int k = kl; k <= ku + 1; ++k) {
      for (int j = jl; j <= ju; ++j) {
#if GENERAL_RELATIVITY
        if (UseFlatMetricShortcut()) {
          LoadFlatMetric(il, iu, g_, gi_);
        } else {
          pco->Face3Metric(k, j, il, iu, g_, gi_);
        }
#endif
        for (int i = il; i <= iu; ++i) {
          const int klc = (k == kl ? kl : k - 1);
          const int krc = (k > ku ? ku : k);
          const Real jface =
              0.5 * (jcc(IB3, klc, j, i) + jcc(IB3, krc, j, i));
#if GENERAL_RELATIVITY
          const Real sqrtg = std::sqrt(std::max(SpatialMetricDeterminant(g_, i),
                                                static_cast<Real>(TINY_NUMBER)));
#else
          const Real sqrtg = 1.0;
#endif
          charge_flux_[X3DIR](k, j, i) = sqrtg * jface;
        }
      }
    }
  } else {
    charge_flux_[X3DIR].ZeroClear();
  }
}

void FieldDiffusion::AddChargeFluxDivergence(const Real wght) {
  if (!field_diffusion_defined) return;
  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  int il, iu, jl, ju, kl, ku;
  GetChargeBounds(pmb, &il, &iu, &jl, &ju, &kl, &ku);
  if (UseSimplifiedFlatCharge(this)) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          rhoe_fl_div_(0, k, j, i) = 0.0;
          rhoe_evolved_(0, k, j, i) = 0.0;
        }
      }
    }
    return;
  }

  // At exactly eta=0 the Maxwell-Ohm system is a constrained DAE: E is the
  // ideal algebraic field and charge is fixed by Gauss' law.  There is no
  // finite conductivity current that can be transported independently in
  // this singular limit.  Apply the matching AP constraint here, just as the
  // electric update constrains E=E_ideal.  Every finite eta, however small,
  // continues through the conservative charge equation below.
  if (ExactIdealOhmicLimit()) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          const Real charge = rhoe_gauss_cc(k, j, i);
          rhoe_cc(k, j, i) = charge;
          rhoe_evolved_(0, k, j, i) = sqrtg_cc_(k, j, i) * charge;
          rhoe_fl_div_(0, k, j, i) = 0.0;
        }
      }
    }
    return;
  }

  for (int k = kl; k <= ku; ++k) {
    const Real dx3 = (pmb->block_size.nx3 > 1)
        ? std::max(pco->x3f(k + 1) - pco->x3f(k), static_cast<Real>(TINY_NUMBER))
        : 1.0;
    for (int j = jl; j <= ju; ++j) {
      const Real dx2 = (pmb->block_size.nx2 > 1)
          ? std::max(pco->x2f(j + 1) - pco->x2f(j), static_cast<Real>(TINY_NUMBER))
          : 1.0;
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        const Real dx1 = std::max(pco->x1f(i + 1) - pco->x1f(i),
                                  static_cast<Real>(TINY_NUMBER));
        Real dflx = (charge_flux_[X1DIR](k, j, i + 1) - charge_flux_[X1DIR](k, j, i))
                  / dx1;
        if (pmb->block_size.nx2 > 1) {
          dflx += (charge_flux_[X2DIR](k, j + 1, i) - charge_flux_[X2DIR](k, j, i)) / dx2;
        }
        if (pmb->block_size.nx3 > 1) {
          dflx += (charge_flux_[X3DIR](k + 1, j, i) - charge_flux_[X3DIR](k, j, i)) / dx3;
        }
        rhoe_fl_div_(0, k, j, i) = -dflx;
        rhoe_evolved_(0, k, j, i) -= wght * dflx;
        const Real rhoe_target = sqrtg_cc_(k, j, i) * rhoe_gauss_cc(k, j, i);
        if (charge_gauss_projection) {
          if (charge_damp_kappa > static_cast<Real>(0.0)) {
            const Real eta = std::abs(
                etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
            const Real damp_fac = (eta <= static_cast<Real>(TINY_NUMBER))
                ? static_cast<Real>(1.0)
                : std::min(wght / std::max(charge_damp_kappa * eta,
                                            static_cast<Real>(TINY_NUMBER)),
                           static_cast<Real>(1.0));
            rhoe_evolved_(0, k, j, i) +=
                damp_fac * (rhoe_target - rhoe_evolved_(0, k, j, i));
          } else {
            rhoe_evolved_(0, k, j, i) = rhoe_target;
          }
        }

        // A locked electric cell may use the Maxwell-current fallback above,
        // but charge still obeys the same conservative face-flux update. Only
        // the explicitly requested legacy projection is allowed to replace it
        // with the instantaneous Gauss value.
        if (charge_gauss_projection
            && !UseResistiveEvolutionCell(pmb->pfield->bcc, k, j, i)) {
          rhoe_evolved_(0, k, j, i) = rhoe_target;
          rhoe_fl_div_(0, k, j, i) = 0.0;
        }
      }
    }
  }
}

void FieldDiffusion::UpdateChargeFromElectricIncrement() {
  if (!field_diffusion_defined || !FullResistiveGRMHDEnabled()) return;
  if (!electric_stage_state_valid_) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion::UpdateChargeFromElectricIncrement"
        << std::endl
        << "The compatible charge update requires the synchronized IMEX stage input."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  MeshBlock *pmb = pmy_block;
  Coordinates *pco = pmb->pcoord;
  const AthenaArray<Real> &ecc = pmb->pfield->ecc;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;
  auto densitized_delta_e = [&](const int n, const int k, const int j,
                                 const int i) {
    return lapse_cc_(k, j, i) * sqrtg_cc_(k, j, i)
        * (ecc(n, k, j, i) - electric_stage_state_prev_(n, k, j, i));
  };

  // Applying exactly the same finite-volume divergence used by Gauss' law to
  // the actual IMEX stage increment gives q_s-q_(s-1)=D(E_s-E_(s-1)).
  // This is a conservative charge update, not a post-step projection: every
  // explicit and diagonal implicit tableau contribution enters through Delta E.
  for (int k = kl; k <= ku; ++k) {
    const int km = pmb->pmy_mesh->f3 ? k - 1 : k;
    const int kp = pmb->pmy_mesh->f3 ? k + 1 : k;
    for (int j = jl; j <= ju; ++j) {
      const int jm = pmb->pmy_mesh->f2 ? j - 1 : j;
      const int jp = pmb->pmy_mesh->f2 ? j + 1 : j;
      for (int i = il; i <= iu; ++i) {
        const Real d1_lo = InterpolateToFace(
            densitized_delta_e(IB1, k, j, i - 1),
            densitized_delta_e(IB1, k, j, i),
            pco->x1v(i - 1), pco->x1v(i), pco->x1f(i));
        const Real d1_hi = InterpolateToFace(
            densitized_delta_e(IB1, k, j, i),
            densitized_delta_e(IB1, k, j, i + 1),
            pco->x1v(i), pco->x1v(i + 1), pco->x1f(i + 1));
        Real delta_charge = (d1_hi - d1_lo)
            / std::max(pco->x1f(i + 1) - pco->x1f(i),
                       static_cast<Real>(TINY_NUMBER));
        if (pmb->pmy_mesh->f2) {
          const Real d2_lo = InterpolateToFace(
              densitized_delta_e(IB2, k, jm, i),
              densitized_delta_e(IB2, k, j, i),
              pco->x2v(jm), pco->x2v(j), pco->x2f(j));
          const Real d2_hi = InterpolateToFace(
              densitized_delta_e(IB2, k, j, i),
              densitized_delta_e(IB2, k, jp, i),
              pco->x2v(j), pco->x2v(jp), pco->x2f(j + 1));
          delta_charge += (d2_hi - d2_lo)
              / std::max(pco->x2f(j + 1) - pco->x2f(j),
                         static_cast<Real>(TINY_NUMBER));
        }
        if (pmb->pmy_mesh->f3) {
          const Real d3_lo = InterpolateToFace(
              densitized_delta_e(IB3, km, j, i),
              densitized_delta_e(IB3, k, j, i),
              pco->x3v(km), pco->x3v(k), pco->x3f(k));
          const Real d3_hi = InterpolateToFace(
              densitized_delta_e(IB3, k, j, i),
              densitized_delta_e(IB3, kp, j, i),
              pco->x3v(k), pco->x3v(kp), pco->x3f(k + 1));
          delta_charge += (d3_hi - d3_lo)
              / std::max(pco->x3f(k + 1) - pco->x3f(k),
                         static_cast<Real>(TINY_NUMBER));
        }
        rhoe_evolved_(0, k, j, i) += delta_charge;
        // q was initialized with this Gauss operator and has received the
        // divergence of every subsequent E increment.  Therefore its updated
        // value is the same-stage Maxwell charge, up to roundoff.  Publish it
        // immediately so a completed IMEX stage never exposes a lagged rho_e.
        const Real charge = rhoe_evolved_(0, k, j, i)
            / std::max(sqrtg_cc_(k, j, i), static_cast<Real>(TINY_NUMBER));
        rhoe_gauss_cc(k, j, i) = charge;
        rhoe_cc(k, j, i) = charge;
        rhoe_fl_div_(0, k, j, i) = 0.0;
      }
    }
  }
}
