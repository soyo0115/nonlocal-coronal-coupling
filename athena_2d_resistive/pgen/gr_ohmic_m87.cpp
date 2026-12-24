//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file gr_ohmic_m87.cpp
//! \brief Problem generator for resistive GRMHD M87* production runs.
//!
//! Additional problem inputs:
//!   sweep_sphi0=0, sweep_eta=0, sweep_tstart=0, sweep_rmin=0, sweep_rmax=-1
//!   When sweep_eta != 0, set sweep_rmin <= sweep_rmax explicitly; the interval must
//!   intersect the outer x1 ghost zone so the injected A_phi has active/ghost support.
//!   pert_seed=0 preserves the legacy deterministic perturbation; nonzero values seed
//!   independent per-cell stochastic perturbations with pert_amp amplitude. Setting
//!   pert_mode>=1 instead selects an RMS-normalized azimuthal packet spanning
//!   pert_mode through pert_mode_max; pert_seed then selects its global phase.
//!   restart_perturb_amp=0 leaves restart payloads unchanged. A positive value seeds
//!   one smooth azimuthal velocity mode, or an opt-in deterministic low-m mode packet,
//!   in a zero-diffusion native ideal restart or during an explicit legacy-ideal to
//!   full-E handoff, with conserved state rebuilt. Opt-in polar and azimuthal power
//!   fractions change the seed direction while preserving total orthonormal RMS.
//!   restart_perturb_consumed is internal provenance that prevents reapplication.

// C headers

// C++ headers
#include <algorithm>  // max, min
#include <cmath>      // abs, acos, atan2, cos, exp, hypot, log, NAN, pow, sin, sqrt
#include <cstdint>    // uint32_t
#include <cstdlib>    // exit (needed for defs.hpp)
#include <cstring>    // strcmp
#include <fstream>    // ofstream
#include <iomanip>    // setprecision
#include <iostream>   // cout (needed for defs.hpp), endl
#include <limits>     // numeric_limits
#include <random>     // mt19937, uniform_real_distribution
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error (needed for defs.hpp)
#include <string>     // string (needed for defs.hpp)
#include <vector>     // vector

// Athena++ headers
#include "../athena.hpp"                   // macros, enums, FaceField
#include "../athena_arrays.hpp"            // AthenaArray
#include "../bvals/bvals_interfaces.hpp"   // BoundaryFace
#include "../coordinates/coordinates.hpp"  // Coordinates
#include "../eos/eos.hpp"                  // EquationOfState
#include "../field/field.hpp"              // Field
#include "../field/field_diffusion/electric_geometry.hpp"
#include "../hydro/hydro.hpp"              // Hydro
#include "../hydro/srcterms/coronal_cooling.hpp"
#include "../globals.hpp"                  // Globals
#include "../mesh/mesh.hpp"                // Mesh, MeshBlock
#include "../parameter_input.hpp"          // ParameterInput

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

// Configuration checking
#if !GENERAL_RELATIVITY
#error "This problem generator must be used with general relativity"
#endif

// Declarations
enum class MagneticFieldConfigs {density, loops};
void InflowBoundary(MeshBlock *pmb, Coordinates *pcoord, AthenaArray<Real> &prim,
    FaceField &bb, Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
    int ngh);
void OutflowBoundary(MeshBlock *pmb, Coordinates *pcoord, AthenaArray<Real> &prim,
    FaceField &bb, Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
    int ngh);
Real ThetaGrid(Real x, RegionSize rs);
Real HistorySum(MeshBlock *pmb, int iout);
Real HistoryMIn(MeshBlock *pmb, int iout);
Real HistoryDivBMaxNorm(MeshBlock *pmb, int iout);
Real HistoryInnerX1HotCount(MeshBlock *pmb, int iout);
Real HistoryInnerX1HotLooseCount(MeshBlock *pmb, int iout);
Real HistoryInnerX1HotMaxRatio(MeshBlock *pmb, int iout);
Real HistoryElectricResidualSum(MeshBlock *pmb, int iout);
Real HistoryElectricResidualMax(MeshBlock *pmb, int iout);
Real HistoryElectricResidualAbsMax(MeshBlock *pmb, int iout);
Real HistoryElectricResidualEnergy(MeshBlock *pmb, int iout);
Real HistoryMagneticEnergyNorm(MeshBlock *pmb, int iout);
Real HistoryElectricActiveCount(MeshBlock *pmb, int iout);
Real HistoryElectricRelaxMax(MeshBlock *pmb, int iout);
Real HistoryElectricRelaxMin(MeshBlock *pmb, int iout);
Real HistoryRecoveryTargetCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryIdealCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryNonconvergedCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryFailureCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityCellCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityMaterialCount(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityEulerianEnergy(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityRelativeMax(MeshBlock *pmb, int iout);
Real HistoryRecoveryAdmissibilityFloorRatioMax(MeshBlock *pmb, int iout);
Real HistoryIMEXCouplingIterationsMax(MeshBlock *pmb, int iout);
Real HistoryIMEXCouplingQuasiNewtonCount(MeshBlock *pmb, int iout);
Real HistoryIMEXCouplingStepRatioMax(MeshBlock *pmb, int iout);
Real HistoryIMEXCouplingRejectionCount(MeshBlock *pmb, int iout);
Real HistoryIMEXCouplingResidualMax(MeshBlock *pmb, int iout);
Real HistoryChargeTotal(MeshBlock *pmb, int iout);
Real HistoryChargeL1(MeshBlock *pmb, int iout);
Real HistoryChargeGaussTargetL1(MeshBlock *pmb, int iout);
Real HistoryChargeGaussL1(MeshBlock *pmb, int iout);
Real HistoryChargeGaussMax(MeshBlock *pmb, int iout);
Real HistoryChargeGaussBulkTargetL1(MeshBlock *pmb, int iout);
Real HistoryChargeGaussBulkL1(MeshBlock *pmb, int iout);
Real HistoryAGNHeating(MeshBlock *pmb, int iout);
void CoronalCooling(MeshBlock *pmb, const Real time, const Real dt,
    const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
    const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
    AthenaArray<Real> &cons_scalar);

// File declarations
namespace {
coronal_cooling::Table coronal_loss_table;
Real coronal_loss_strength = 0.0;
Real coronal_loss_origin = 0.0;
void GetKerrSchildCoordinates(Real x1, Real x2, Real x3, Real *p_r, Real *p_th,
    Real *p_ph);
void GetBoyerLindquistCoordinates(Real x1, Real x2, Real x3, Real *p_r, Real *p_th,
    Real *p_ph);
void TransformContravariantFromBoyerLindquist(Real at_bl, Real ar_bl, Real ath_bl,
    Real aph_bl, Real x1, Real x2, Real x3, Real *p_a0, Real *p_a1, Real *p_a2,
    Real *p_a3);
void TransformCovariantFromKerrSchild(Real a_r, Real a_th, Real a_ph, Real x1, Real x2,
    Real x3, Real *p_a_1, Real *p_a_2, Real *p_a_3);
Real CalculateLFromRPeak(Real r);
Real CalculateRPeakFromL(Real l_target);
Real LogHAux(Real r, Real sth);
void CalculateVelocityInTorus(Real r, Real sth, Real *p_ut, Real *p_uph);
void CalculateVelocityInTiltedTorus(Real r, Real th, Real ph, Real *p_ut, Real *p_ur,
    Real *p_uth, Real *p_uph);
Real IntegratedA1(Real x1_m, Real x1_p, Real x2, Real x3);
Real IntegratedA2(Real x1, Real x2_m, Real x2_p, Real x3);
Real IntegratedA3(Real x1, Real x2, Real x3_m, Real x3_p);
void VectorPotential(Real x1, Real x2, Real x3, Real *p_a_1, Real *p_a_2, Real *p_a_3);
Real CurrentSweepSphi(Real time);
Real ActiveSweepSphi(Real time);
Real InitialPerturbationAmplitude(MeshBlock *pmb, int k, int j, int i, Real rr_bl,
                                  Real z_bl, Real phi_bl);
Real SweepIntegratedA3ForSphi(Real x1, Real x2, Real x3_m, Real x3_p, Real s_phi);
Real SweepIntegratedA3(Real x1, Real x2, Real x3_m, Real x3_p, Real time);
void ApplySweepOuterX1(MeshBlock *pmb, Coordinates *pcoord, FaceField &bb, Real time,
                       int iu, int jl, int ju, int kl, int ku, int ngh);
Real BlockDivBMaxNorm(MeshBlock *pmb);
void ProjectSpatialContravariantToLocalOrthonormal(const AthenaArray<Real> &g, int i,
                                                   Real v1, Real v2, Real v3,
                                                   Real *p_vhat1, Real *p_vhat2,
                                                   Real *p_vhat3);
bool IsElectricBoundaryCornerCellLocal(MeshBlock *pmb, int i, int j, int buffer);
void BlockElectricResidualDiagnostics(MeshBlock *pmb, Real *res_sum, Real *res_max,
                                      Real *active_count, Real *relax_max,
                                      Real *relax_min);
void BlockElectricResidualEnergyDiagnostics(MeshBlock *pmb, Real *abs_max,
                                            Real *res_energy, Real *b_energy);
void ApplyMatureRestartVelocityPerturbation(MeshBlock *pmb, ParameterInput *pin);
} // namespace

// File variables
namespace {
Real m, a;                                    // black hole parameters
Real h_grid;                                  // grid compression parameter
Real gamma_adi;                               // adiabatic index
Real rho_min, rho_pow, pgas_min, pgas_pow;    // background parameters
bool prograde;                                // flag indicating disk is prograde
Real r_edge, r_peak, l, r_peak_max, rho_max;  // torus parameters
Real tilt;                                    // tilt angle
Real pert_amp, pert_kr, pert_kz;              // initial perturbations parameters
// A nonzero seed selects stochastic cells or the global packet phase.
int pert_seed;
Real pert_phase, pert_phase_stride, pert_spectral_index;
int pert_mode, pert_mode_max;
Real restart_perturb_amp, restart_perturb_phase, restart_perturb_phase_stride;
Real restart_perturb_spectral_index;
Real restart_perturb_polar_power_fraction;
Real restart_perturb_azimuthal_power_fraction;
Real restart_perturb_rmin, restart_perturb_rmax, restart_perturb_floor_factor;
Real restart_density_floor, restart_pressure_floor;
int restart_perturb_mode, restart_perturb_mode_max;
MagneticFieldConfigs field_config;            // type of magnetic field
Real pot_r_pow;                               // density vector potential parameters
Real pot_rho_pow, pot_rho_cutoff;             // density vector potential parameters
Real pot_r_min, pot_r_max, pot_r_num;         // loops vector potential parameters
Real pot_theta_min, pot_theta_num;            // loops vector potential parameters
Real pot_pgas_pow, pot_pgas_cutoff;           // loops vector potential parameters
Real pot_samples;                             // number of sample points for integrating
Real pot_amp;                                 // vector potential amplitude
Real log_h_edge, log_h_peak;                  // calculated torus parameters
Real pgas_over_rho_peak, rho_amp;             // calculated torus parameters
Real sin_tilt, cos_tilt;                      // calculated tilt parameters
int num_flux_radii;                           // number of spheres to use
Real *flux_radii;                             // locations to calculate fluxes
Real eta_ohm_input;                           // resistivity used for diagnostics
// Optional limiter diagnostics in history output.
bool resistive_history_diag;
bool agn_zone_history;
int agn_history_offset;
std::vector<Real> agn_history_edges;
// Optional plasmoid diagnostics in user output.
bool plasmoid_diag;
bool charge_audit_diag;                       // optional evolved-q/Gauss audit fields
Real sweep_sphi0, sweep_eta, sweep_tstart;    // outer-boundary flux sweep controls
Real sweep_rmin, sweep_rmax;                  // radial support for sweep A_phi
int sweep_state_slot;                         // ruser slot storing applied sweep state
Real bh_flux_radius;                          // radius used for BH diagnostics
int bh_flux_radius_slot;                      // location of BH radius in flux arrays
} // namespace

namespace {
std::uint32_t MixPerturbationSeed(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

Real AzimuthalModePacket(Real phi, int mode_min, int mode_max, Real phase,
                         Real phase_stride, Real spectral_index) {
  Real profile = 0.0;
  Real weight_sq_sum = 0.0;
  for (int mode = mode_min; mode <= mode_max; ++mode) {
    const Real mode_ratio = static_cast<Real>(mode)
                          / static_cast<Real>(mode_min);
    const Real weight = std::pow(mode_ratio, -spectral_index);
    const Real mode_phase = static_cast<Real>(mode) * phi + phase
                          + static_cast<Real>(mode - mode_min) * phase_stride;
    profile += weight * std::sin(mode_phase);
    weight_sq_sum += SQR(weight);
  }
  return profile / std::sqrt(weight_sq_sum);
}

Real InitialPerturbationAmplitude(MeshBlock *pmb, int k, int j, int i, Real rr_bl,
                                  Real z_bl, Real phi_bl) {
  if (pert_amp == 0.0) {
    return 0.0;
  }
  Real envelope = 1.0;
  if (pert_kr != 0.0) {
    envelope *= std::sin(pert_kr * rr_bl);
  }
  if (pert_kz != 0.0) {
    envelope *= std::cos(pert_kz * z_bl);
  }
  if (pert_mode > 0) {
    Real seed_phase = 0.0;
    if (pert_seed != 0) {
      const std::uint32_t mixed = MixPerturbationSeed(
          static_cast<std::uint32_t>(pert_seed));
      seed_phase = 2.0 * PI * static_cast<Real>(mixed)
                 / static_cast<Real>(4294967296.0);
    }
    return pert_amp * envelope * AzimuthalModePacket(
        phi_bl, pert_mode, pert_mode_max, pert_phase + seed_phase,
        pert_phase_stride, pert_spectral_index);
  }
  if (pert_seed == 0) {
    return pert_amp * std::sin(pert_kr * rr_bl) * std::cos(pert_kz * z_bl);
  }
  std::uint32_t seed = MixPerturbationSeed(static_cast<std::uint32_t>(pert_seed));
  seed ^= MixPerturbationSeed(static_cast<std::uint32_t>(pmb->gid) + 0x9e3779b9U);
  seed ^= MixPerturbationSeed(static_cast<std::uint32_t>(i) + 0x85ebca6bU);
  seed ^= MixPerturbationSeed(static_cast<std::uint32_t>(j) + 0xc2b2ae35U);
  seed ^= MixPerturbationSeed(static_cast<std::uint32_t>(k) + 0x27d4eb2fU);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<Real> dist(-1.0, 1.0);
  return pert_amp * envelope * dist(rng);
}

Real RestartPerturbationProfile(Real phi) {
  // Preserve the historical single-mode expression exactly. For a packet,
  // amplitudes scale as m^-p and L2 normalization preserves the azimuthal RMS
  // of one unit-amplitude sine on a complete periodic domain.
  if (restart_perturb_mode_max == restart_perturb_mode) {
    return std::sin(static_cast<Real>(restart_perturb_mode) * phi
                    + restart_perturb_phase);
  }
  return AzimuthalModePacket(phi, restart_perturb_mode,
                             restart_perturb_mode_max, restart_perturb_phase,
                             restart_perturb_phase_stride,
                             restart_perturb_spectral_index);
}

Real RestartPerturbationQuadratureProfile(Real phi) {
  // Cosine is orthogonal to the radial sine packet on the complete uniform
  // periodic domain. Identical weights preserve each component's RMS.
  if (restart_perturb_mode_max == restart_perturb_mode) {
    return std::cos(static_cast<Real>(restart_perturb_mode) * phi
                    + restart_perturb_phase);
  }
  Real profile = 0.0;
  Real weight_sq_sum = 0.0;
  for (int mode = restart_perturb_mode;
       mode <= restart_perturb_mode_max; ++mode) {
    const Real mode_ratio = static_cast<Real>(mode)
                          / static_cast<Real>(restart_perturb_mode);
    const Real weight = std::pow(mode_ratio, -restart_perturb_spectral_index);
    const Real phase = static_cast<Real>(mode) * phi + restart_perturb_phase
                     + static_cast<Real>(mode - restart_perturb_mode)
                     * restart_perturb_phase_stride;
    profile += weight * std::cos(phase);
    weight_sq_sum += SQR(weight);
  }
  return profile / std::sqrt(weight_sq_sum);
}

void ApplyMatureRestartVelocityPerturbation(MeshBlock *pmb, ParameterInput *pin) {
  (void)pin;
  const bool legacy_full_e_import =
      pmb->pfield->fdif.LegacyIdealRestartImported();
  const bool native_ideal_restart =
      !legacy_full_e_import && !pmb->pfield->fdif.field_diffusion_defined;
  if (!legacy_full_e_import && !native_ideal_restart) {
    std::stringstream msg;
    msg << "### FATAL ERROR in ApplyMatureRestartVelocityPerturbation\n"
        << "restart_perturb_amp is valid only for a zero-diffusion native ideal "
        << "restart or while importing a legacy ideal restart into full-E."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  const int il = pmb->is - NGHOST;
  const int iu = pmb->ie + NGHOST;
  const int jl = pmb->block_size.nx2 > 1 ? pmb->js - NGHOST : pmb->js;
  const int ju = pmb->block_size.nx2 > 1 ? pmb->je + NGHOST : pmb->je;
  const int kl = pmb->block_size.nx3 > 1 ? pmb->ks - NGHOST : pmb->ks;
  const int ku = pmb->block_size.nx3 > 1 ? pmb->ke + NGHOST : pmb->ke;
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];
  AthenaArray<Real> &w = pmb->phydro->w;

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      pmb->pcoord->CellMetric(k, j, il, iu, g, gi);
      for (int i = il; i <= iu; ++i) {
        Real r, theta, phi;
        GetKerrSchildCoordinates(pmb->pcoord->x1v(i), pmb->pcoord->x2v(j),
                                 pmb->pcoord->x3v(k), &r, &theta, &phi);
        if (r < restart_perturb_rmin || r > restart_perturb_rmax) continue;
        const Real rho_floor = std::max(
            restart_density_floor, rho_min * std::pow(r, rho_pow));
        const Real pgas_floor = std::max(
            restart_pressure_floor, pgas_min * std::pow(r, pgas_pow));
        if (w(IDN, k, j, i) < restart_perturb_floor_factor * rho_floor
            || w(IPR, k, j, i) < restart_perturb_floor_factor * pgas_floor) {
          continue;
        }

        const Real grr = g(I11, i);
        const Real gthetatheta = g(I22, i);
        const Real grphi = g(I13, i);
        const Real gphiphi = g(I33, i);
        if (!(grr > 0.0) || !(gthetatheta > 0.0)
            || !std::isfinite(grr) || !std::isfinite(gthetatheta)
            || !std::isfinite(grphi) || !std::isfinite(gphiphi)) {
          std::stringstream msg;
          msg << "### FATAL ERROR in ApplyMatureRestartVelocityPerturbation\n"
              << "Invalid Kerr-Schild spatial metric at r=" << r
              << " theta=" << theta << " phi=" << phi << std::endl;
          ATHENA_ERROR(msg);
        }
        const Real phi_projection = SQR(grphi) / grr;
        const Real phi_norm_raw = gphiphi - phi_projection;
        const Real metric_scale = std::max(
            std::max(std::abs(gphiphi), std::abs(phi_projection)),
            static_cast<Real>(1.0));
        const Real metric_tol = static_cast<Real>(64.0)
                              * std::numeric_limits<Real>::epsilon() * metric_scale;
        if (phi_norm_raw < -metric_tol || !std::isfinite(phi_norm_raw)) {
          std::stringstream msg;
          msg << "### FATAL ERROR in ApplyMatureRestartVelocityPerturbation\n"
              << "Invalid Kerr-Schild spatial metric at r=" << r
              << " theta=" << theta << " phi=" << phi << std::endl;
          ATHENA_ERROR(msg);
        }
        const Real phi_norm_sq = std::max(phi_norm_raw, static_cast<Real>(0.0));
        const Real phi_norm = std::sqrt(phi_norm_sq);
        // Perturb a local orthonormal velocity by a fixed fraction of the
        // azimuthal spatial four-velocity. Complete periodic packets have zero
        // discrete mean; directional fractions redistribute, but do not add,
        // seed variance. The azimuthal basis includes the KS r-phi cross term.
        const Real uphi_hat = phi_norm * w(IVZ, k, j, i);
        const Real radial_fraction =
            (r - restart_perturb_rmin) / (restart_perturb_rmax - restart_perturb_rmin);
        const Real radial_envelope = SQR(std::sin(PI * radial_fraction));
        const Real polar_envelope = SQR(std::sin(theta));
        Real delta_ur_hat;
        Real delta_utheta_hat = 0.0;
        Real delta_uphi_hat = 0.0;
        if (restart_perturb_polar_power_fraction == 0.0
            && restart_perturb_azimuthal_power_fraction == 0.0) {
          // Keep the accepted historical radial path bit-for-bit unchanged.
          delta_ur_hat = restart_perturb_amp * std::abs(uphi_hat)
                       * radial_envelope * polar_envelope
                       * RestartPerturbationProfile(phi);
        } else {
          const Real radial_power_fraction =
              1.0 - restart_perturb_polar_power_fraction
                  - restart_perturb_azimuthal_power_fraction;
          const Real seed_scale = restart_perturb_amp * std::abs(uphi_hat)
                                * radial_envelope * polar_envelope;
          delta_ur_hat = seed_scale * std::sqrt(radial_power_fraction)
                       * RestartPerturbationProfile(phi);
          delta_utheta_hat = seed_scale
                           * std::sqrt(restart_perturb_polar_power_fraction)
                           * RestartPerturbationQuadratureProfile(phi);
          delta_uphi_hat = seed_scale
                         * std::sqrt(restart_perturb_azimuthal_power_fraction)
                         * RestartPerturbationProfile(phi);
        }
        w(IVX, k, j, i) += delta_ur_hat / std::sqrt(grr);
        if (restart_perturb_polar_power_fraction > 0.0) {
          w(IVY, k, j, i) += delta_utheta_hat / std::sqrt(gthetatheta);
        }
        if (restart_perturb_azimuthal_power_fraction > 0.0
            && delta_uphi_hat != 0.0) {
          if (!(phi_norm > 0.0) || !std::isfinite(phi_norm)) {
            std::stringstream msg;
            msg << "### FATAL ERROR in ApplyMatureRestartVelocityPerturbation\n"
                << "Degenerate Kerr-Schild azimuthal basis at r=" << r
                << " theta=" << theta << " phi=" << phi << std::endl;
            ATHENA_ERROR(msg);
          }
          // e_phi^i=(-g_rphi/(g_rr N_phi),0,1/N_phi) is orthogonal to e_r.
          w(IVX, k, j, i) -= grphi * delta_uphi_hat / (grr * phi_norm);
          w(IVZ, k, j, i) += delta_uphi_hat / phi_norm;
        }
        if (!std::isfinite(w(IVX, k, j, i))
            || !std::isfinite(w(IVY, k, j, i))
            || !std::isfinite(w(IVZ, k, j, i))) {
          std::stringstream msg;
          msg << "### FATAL ERROR in ApplyMatureRestartVelocityPerturbation\n"
              << "Velocity perturbation produced a non-finite primitive."
              << std::endl;
          ATHENA_ERROR(msg);
        }
      }
    }
  }

  if (native_ideal_restart) {
    // Unlike the full-E import path, native restart initialization has no later
    // stress-energy rebuild. Reconstruct U from the transformed primitive state
    // now so the standard restart C2P pass preserves the one-time perturbation.
    pmb->pfield->CalculateCellCenteredField(
        pmb->pfield->b, pmb->pfield->bcc, pmb->pcoord,
        il, iu, jl, ju, kl, ku);
    pmb->phydro->w1 = pmb->phydro->w;
    pmb->peos->PrimitiveToConserved(
        pmb->phydro->w, pmb->pfield->bcc, pmb->phydro->u, pmb->pcoord,
        il, iu, jl, ju, kl, ku);
  }
}

Real CurrentSweepSphi(Real time) {
  if (sweep_eta == 0.0 || time < sweep_tstart) {
    return sweep_sphi0;
  }
  return sweep_sphi0 + sweep_eta * (time - sweep_tstart);
}

Real ActiveSweepSphi(Real time) {
  if (sweep_eta == 0.0 || time < sweep_tstart) {
    return 0.0;
  }
  return CurrentSweepSphi(time);
}

void ProjectSpatialContravariantToLocalOrthonormal(const AthenaArray<Real> &g, int i,
                                                   Real v1, Real v2, Real v3,
                                                   Real *p_vhat1, Real *p_vhat2,
                                                   Real *p_vhat3) {
  const Real g11 = g(I11,i);
  const Real g12 = g(I12,i);
  const Real g13 = g(I13,i);
  const Real g22 = g(I22,i);
  const Real g23 = g(I23,i);
  const Real g33 = g(I33,i);
  const auto dot = [=](Real a1, Real a2, Real a3, Real b1, Real b2, Real b3) {
    return g11 * a1 * b1 + g12 * (a1 * b2 + a2 * b1)
        + g13 * (a1 * b3 + a3 * b1) + g22 * a2 * b2
        + g23 * (a2 * b3 + a3 * b2) + g33 * a3 * b3;
  };

  const Real n1 = std::sqrt(std::max(g11, static_cast<Real>(TINY_NUMBER)));
  const Real e11 = 1.0 / n1;
  const Real e12 = 0.0;
  const Real e13 = 0.0;

  Real e21 = -g12 / std::max(g11, static_cast<Real>(TINY_NUMBER));
  Real e22 = 1.0;
  Real e23 = 0.0;
  const Real n2 =
      std::sqrt(std::max(dot(e21, e22, e23, e21, e22, e23),
                         static_cast<Real>(TINY_NUMBER)));
  e21 /= n2;
  e22 /= n2;
  e23 /= n2;

  const Real c1 = dot(0.0, 0.0, 1.0, e11, e12, e13);
  const Real c2 = dot(0.0, 0.0, 1.0, e21, e22, e23);
  Real e31 = -c1 * e11 - c2 * e21;
  Real e32 = -c1 * e12 - c2 * e22;
  Real e33 = 1.0 - c1 * e13 - c2 * e23;
  const Real n3 =
      std::sqrt(std::max(dot(e31, e32, e33, e31, e32, e33),
                         static_cast<Real>(TINY_NUMBER)));
  e31 /= n3;
  e32 /= n3;
  e33 /= n3;

  *p_vhat1 = dot(v1, v2, v3, e11, e12, e13);
  *p_vhat2 = dot(v1, v2, v3, e21, e22, e23);
  *p_vhat3 = dot(v1, v2, v3, e31, e32, e33);
}

Real SweepRadialWindow(Real r) {
  // Internal fallback for disabled sweep/default inputs. InitUserMeshData rejects this
  // no-window form when sweep_eta != 0, so production sweeps must be explicitly windowed.
  if (sweep_rmax < sweep_rmin) {
    return 1.0;
  }
  return (r >= sweep_rmin && r <= sweep_rmax) ? 1.0 : 0.0;
}

Real SweepIntegratedA3ForSphi(Real x1, Real x2, Real x3_m, Real x3_p, Real s_phi) {
  const Real sth = std::sin(x2);
  const Real a_phi = s_phi * SweepRadialWindow(x1) * SQR(sth);
  return a_phi * (x3_p - x3_m);
}

Real SweepIntegratedA3(Real x1, Real x2, Real x3_m, Real x3_p, Real time) {
  return SweepIntegratedA3ForSphi(x1, x2, x3_m, x3_p, ActiveSweepSphi(time));
}

void ApplySweepOuterX1(MeshBlock *pmb, Coordinates *pcoord, FaceField &bb, Real time,
                       int iu, int jl, int ju, int kl, int ku, int ngh) {
  if (sweep_eta == 0.0 || time < sweep_tstart) {
    return;
  }
  const Real current_sphi = ActiveSweepSphi(time);
  const Real last_sphi = pmb->ruser_meshblock_data[sweep_state_slot](0);
  const Real active_delta_sphi = current_sphi - last_sphi;
  if (current_sphi == 0.0 && active_delta_sphi == 0.0) {
    return;
  }

  // Apply the CT curl of the time-dependent A_phi only to face-centered fields.
  // OutflowBoundary has already made the outer active cell divergence-free with
  // its non-sweep field, so the active cell must receive only the ramp increment.
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      const int i = iu + 1;
      const Real x1 = pcoord->x1f(i);
      const Real x2_m = pcoord->x2f(j);
      const Real x2_p = pcoord->x2f(j + 1);
      const Real x3_m = pcoord->x3f(k);
      const Real x3_p = pcoord->x3f(k + 1);
      const Real area = pcoord->GetFace1Area(k, j, i);
      if (area > 0.0) {
        const Real a_3_2m =
            SweepIntegratedA3ForSphi(x1, x2_m, x3_m, x3_p, active_delta_sphi);
        const Real a_3_2p =
            SweepIntegratedA3ForSphi(x1, x2_p, x3_m, x3_p, active_delta_sphi);
        bb.x1f(k, j, i) += (a_3_2p - a_3_2m) / area;
      }
    }
  }

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju + 1; ++j) {
      for (int i = iu; i <= iu + ngh; ++i) {
        const Real sphi_for_face = (i == iu) ? active_delta_sphi : current_sphi;
        if (sphi_for_face == 0.0) {
          continue;
        }
        const Real x1_m = pcoord->x1f(i);
        const Real x1_p = pcoord->x1f(i + 1);
        const Real x2 = pcoord->x2f(j);
        const Real x3_m = pcoord->x3f(k);
        const Real x3_p = pcoord->x3f(k + 1);
        const Real area = pcoord->GetFace2Area(k, j, i);
        if (area > 0.0) {
          const Real a_3_1m =
              SweepIntegratedA3ForSphi(x1_m, x2, x3_m, x3_p, sphi_for_face);
          const Real a_3_1p =
              SweepIntegratedA3ForSphi(x1_p, x2, x3_m, x3_p, sphi_for_face);
          bb.x2f(k, j, i) += -(a_3_1p - a_3_1m) / area;
        }
      }
    }
  }
  pmb->ruser_meshblock_data[sweep_state_slot](0) = current_sphi;
}

Real BlockDivBMaxNorm(MeshBlock *pmb) {
  if (!MAGNETIC_FIELDS_ENABLED) {
    return 0.0;
  }
  Coordinates *pcoord = pmb->pcoord;
  FaceField &bb = pmb->pfield->b;
  auto cell_fluxes = [&](const int k, const int j, const int i,
                         Real *net_flux, Real *flux_scale) {
    const Real f1_lo = pcoord->GetFace1Area(k, j, i) * bb.x1f(k, j, i);
    const Real f1_hi =
        pcoord->GetFace1Area(k, j, i + 1) * bb.x1f(k, j, i + 1);
    *net_flux = f1_hi - f1_lo;
    *flux_scale = std::abs(f1_hi) + std::abs(f1_lo);
    if (pmb->pmy_mesh->f2) {
      const Real f2_lo =
          pcoord->GetFace2Area(k, j, i) * bb.x2f(k, j, i);
      const Real f2_hi =
          pcoord->GetFace2Area(k, j + 1, i) * bb.x2f(k, j + 1, i);
      *net_flux += f2_hi - f2_lo;
      *flux_scale += std::abs(f2_hi) + std::abs(f2_lo);
    }
    if (pmb->pmy_mesh->f3) {
      const Real f3_lo =
          pcoord->GetFace3Area(k, j, i) * bb.x3f(k, j, i);
      const Real f3_hi =
          pcoord->GetFace3Area(k + 1, j, i) * bb.x3f(k + 1, j, i);
      *net_flux += f3_hi - f3_lo;
      *flux_scale += std::abs(f3_hi) + std::abs(f3_lo);
    }
  };

  Real block_flux_scale = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        Real net_flux = 0.0;
        Real flux_scale = 0.0;
        cell_fluxes(k, j, i, &net_flux, &flux_scale);
        block_flux_scale = std::max(block_flux_scale, flux_scale);
      }
    }
  }

  Real max_norm = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real vol = pcoord->GetCellVolume(k, j, i);
        if (vol <= 0.0) {
          continue;
        }
        Real net_flux = 0.0;
        Real flux_scale = 0.0;
        cell_fluxes(k, j, i, &net_flux, &flux_scale);
        // Normalize the net magnetic flux by one characteristic unsigned flux
        // per MeshBlock. This remains dimensionless and coordinate invariant,
        // while avoiding a singular local denominator at magnetic nulls.
        Real norm = std::abs(net_flux)
            / std::max(block_flux_scale, static_cast<Real>(TINY_NUMBER));
        if (!std::isfinite(norm)) {
          norm = 1.0e99;
        }
        max_norm = std::max(max_norm, norm);
      }
    }
  }
  return max_norm;
}

void BlockElectricResidualDiagnostics(MeshBlock *pmb, Real *res_sum, Real *res_max,
                                      Real *active_count, Real *relax_max,
                                      Real *relax_min) {
  *res_sum = 0.0;
  *res_max = 0.0;
  *active_count = 0.0;
  *relax_max = 0.0;
  *relax_min = 1.0;
  if (!MAGNETIC_FIELDS_ENABLED || !pmb->pfield->fdif.field_diffusion_defined
      || !pmb->pfield->fdif.HasElectricState()) {
    return;
  }

  Coordinates *pcoord = pmb->pcoord;
  Field *pfield = pmb->pfield;
  FieldDiffusion &fdif = pfield->fdif;
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];

  pfield->CalculateCellCenteredField(pfield->b, pfield->bcc, pcoord,
                                     pmb->is, pmb->ie,
                                     pmb->js, pmb->je,
                                     pmb->ks, pmb->ke);
  const AthenaArray<Real> &ecc = pfield->ecc;

  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      pcoord->CellMetric(k, j, pmb->is, pmb->ie, g, gi);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        if (!fdif.UseResistiveEvolutionCell(pfield->bcc, k, j, i)) {
          continue;
        }
        const Real b1 = pfield->bcc(IB1, k, j, i);
        const Real b2 = pfield->bcc(IB2, k, j, i);
        const Real b3 = pfield->bcc(IB3, k, j, i);
        const Real db1 = ecc(IB1, k, j, i) - fdif.etarget_cc_(IB1, k, j, i);
        const Real db2 = ecc(IB2, k, j, i) - fdif.etarget_cc_(IB2, k, j, i);
        const Real db3 = ecc(IB3, k, j, i) - fdif.etarget_cc_(IB3, k, j, i);
        const Real bsq = g(I11, i) * SQR(b1) + 2.0 * g(I12, i) * b1 * b2
                       + 2.0 * g(I13, i) * b1 * b3 + g(I22, i) * SQR(b2)
                       + 2.0 * g(I23, i) * b2 * b3 + g(I33, i) * SQR(b3);
        const Real esq = g(I11, i) * SQR(db1) + 2.0 * g(I12, i) * db1 * db2
                       + 2.0 * g(I13, i) * db1 * db3 + g(I22, i) * SQR(db2)
                       + 2.0 * g(I23, i) * db2 * db3 + g(I33, i) * SQR(db3);
        Real ratio = std::sqrt(std::max(esq, static_cast<Real>(0.0)))
                   / std::max(std::sqrt(std::max(bsq, static_cast<Real>(0.0))),
                              static_cast<Real>(TINY_NUMBER));
        if (!std::isfinite(ratio)) {
          ratio = 1.0e99;
        }
        const Real relax = fdif.ElectricRelaxationWeight(k, j, i);
        *res_sum += ratio;
        *res_max = std::max(*res_max, ratio);
        *active_count += 1.0;
        *relax_max = std::max(*relax_max, relax);
        *relax_min = std::min(*relax_min, relax);
      }
    }
  }
}

void BlockElectricResidualEnergyDiagnostics(MeshBlock *pmb, Real *abs_max,
                                            Real *res_energy, Real *b_energy) {
  *abs_max = 0.0;
  *res_energy = 0.0;
  *b_energy = 0.0;
  if (!MAGNETIC_FIELDS_ENABLED || !pmb->pfield->fdif.field_diffusion_defined
      || !pmb->pfield->fdif.HasElectricState()) {
    return;
  }

  Coordinates *pcoord = pmb->pcoord;
  Field *pfield = pmb->pfield;
  FieldDiffusion &fdif = pfield->fdif;
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];

  pfield->CalculateCellCenteredField(pfield->b, pfield->bcc, pcoord,
                                     pmb->is, pmb->ie,
                                     pmb->js, pmb->je,
                                     pmb->ks, pmb->ke);
  const AthenaArray<Real> &ecc = pfield->ecc;

  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      pcoord->CellMetric(k, j, pmb->is, pmb->ie, g, gi);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        if (!fdif.UseResistiveEvolutionCell(pfield->bcc, k, j, i)) {
          continue;
        }
        const Real b1 = pfield->bcc(IB1, k, j, i);
        const Real b2 = pfield->bcc(IB2, k, j, i);
        const Real b3 = pfield->bcc(IB3, k, j, i);
        const Real de1 = ecc(IB1, k, j, i) - fdif.etarget_cc_(IB1, k, j, i);
        const Real de2 = ecc(IB2, k, j, i) - fdif.etarget_cc_(IB2, k, j, i);
        const Real de3 = ecc(IB3, k, j, i) - fdif.etarget_cc_(IB3, k, j, i);
        const Real alpha_sq = -1.0 / gi(I00, i);
        const Real de_sq_raw = alpha_sq
            * (g(I11, i) * SQR(de1) + 2.0 * g(I12, i) * de1 * de2
               + 2.0 * g(I13, i) * de1 * de3 + g(I22, i) * SQR(de2)
               + 2.0 * g(I23, i) * de2 * de3 + g(I33, i) * SQR(de3));
        const Real b_sq_raw = alpha_sq
            * (g(I11, i) * SQR(b1) + 2.0 * g(I12, i) * b1 * b2
               + 2.0 * g(I13, i) * b1 * b3 + g(I22, i) * SQR(b2)
               + 2.0 * g(I23, i) * b2 * b3 + g(I33, i) * SQR(b3));
        const Real alpha = std::sqrt(alpha_sq);
        const Real proper_volume = std::abs(pcoord->GetCellVolume(k, j, i)) / alpha;
        if (!std::isfinite(de_sq_raw) || !std::isfinite(b_sq_raw)
            || !std::isfinite(proper_volume)) {
          *abs_max = 1.0e99;
          *res_energy = 1.0e99;
          *b_energy = 1.0e99;
          return;
        }
        const Real de_sq = std::max(de_sq_raw, static_cast<Real>(0.0));
        const Real b_sq = std::max(b_sq_raw, static_cast<Real>(0.0));
        *abs_max = std::max(*abs_max, std::sqrt(de_sq));
        *res_energy += de_sq * proper_volume;
        *b_energy += b_sq * proper_volume;
      }
    }
  }
}

bool IsElectricBoundaryCornerCellLocal(MeshBlock *pmb, int i, int j, int buffer) {
  const bool user_inner_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x1] == BoundaryFlag::user);
  const bool user_outer_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user);
  const bool polar_inner_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::inner_x2] == BoundaryFlag::polar_wedge);
  const bool polar_outer_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::outer_x2] == BoundaryFlag::polar_wedge);
  const bool near_inner_x1 = user_inner_x1 && (i <= pmb->is + buffer);
  const bool near_outer_x1 = user_outer_x1 && (i >= pmb->ie - buffer);
  const bool near_inner_x2 = polar_inner_x2 && (j <= pmb->js + buffer);
  const bool near_outer_x2 = polar_outer_x2 && (j >= pmb->je - buffer);
  return (near_inner_x1 || near_outer_x1) && (near_inner_x2 || near_outer_x2);
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for preparing Mesh
// Inputs:
//   pin: input parameters (unused)
// Outputs: (none)

void Mesh::InitUserMeshData(ParameterInput *pin) {
  coronal_loss_strength = pin->GetOrAddReal("problem", "coronal_cooling_strength", 0.0);
  coronal_loss_origin = pin->GetOrAddReal("problem", "coronal_cooling_origin", 0.0);
  if (!std::isfinite(coronal_loss_strength) || coronal_loss_strength < 0.0
      || !std::isfinite(coronal_loss_origin)) {
    throw std::runtime_error("Invalid coronal cooling strength or clock");
  }
  if (coronal_loss_strength > 0.0) {
    coronal_loss_table.Load(pin->GetString("problem", "coronal_cooling_table"));
    EnrollUserExplicitSourceFunction(CoronalCooling);
  }
  // Check for Kerr-Schild coordinates
  if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") != 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in Problem Generator\n"
        << "GR torus only supports Kerr-Schild coordinates" << std::endl;
    ATHENA_ERROR(msg);
    return;
  }

  // Read coordinate parameters from input file
  m = pin->GetReal("coord", "m");
  a = pin->GetReal("coord", "a");
  Real x2rat = pin->GetReal("mesh", "x2rat");
  if (x2rat < 0.0) {
    h_grid = pin->GetOrAddReal("coord", "h", 1.0);
  }

  // Read fluid parameters from input file
  gamma_adi = pin->GetReal("hydro", "gamma");
  eta_ohm_input = pin->GetOrAddReal("problem", "eta_ohm", 0.0);
  resistive_history_diag = pin->GetOrAddBoolean(
      "problem", "resistive_history_diag", false);
  agn_zone_history = pin->GetOrAddBoolean("problem", "agn_zone_history", false);
  agn_history_edges.clear();
  if (agn_zone_history) {
    std::string edges = pin->GetOrAddString(
        "problem", "agn_history_edges", "3,4,5,6,8,10,15,30");
    std::replace(edges.begin(), edges.end(), ',', ' ');
    std::istringstream values(edges);
    Real edge;
    while (values >> edge) agn_history_edges.push_back(edge);
    const bool full_e_current =
        pin->GetOrAddBoolean("diffusion", "strict_resistive_grmhd", false)
        && pin->GetOrAddBoolean("diffusion", "electric_stage_tableau_imex", false)
        && pin->GetOrAddBoolean("problem", "eta_anom_use_stage_conduction_current",
                                false);
    const bool ideal_current =
        pin->GetOrAddBoolean("diffusion", "ideal_ohmic_prescription", false);
    if (!values.eof() || agn_history_edges.size() < 2
        || !MAGNETIC_FIELDS_ENABLED || !(full_e_current || ideal_current)) {
      std::stringstream message;
      message << "AGN heating histories require ordered radial edges and either "
              << "strict Full-E tableau evolution with accepted stage current or "
              << "the ideal Ohmic prescription.\n";
      ATHENA_ERROR(message);
    }
    for (std::size_t n = 0; n < agn_history_edges.size(); ++n) {
      if (!std::isfinite(agn_history_edges[n]) || agn_history_edges[n] <= 0.0
          || (n > 0 && agn_history_edges[n] <= agn_history_edges[n-1])) {
        std::stringstream message;
        message << "AGN history edges must be finite, positive and increasing.\n";
        ATHENA_ERROR(message);
      }
    }
    if (agn_history_edges.front() < mesh_size.x1min
        || agn_history_edges.back() > mesh_size.x1max) {
      std::stringstream message;
      message << "AGN history edges must lie within the native radial domain.\n";
      ATHENA_ERROR(message);
    }
  }
  plasmoid_diag = pin->GetOrAddBoolean("problem", "plasmoid_diagnostics", false);
  charge_audit_diag = pin->GetOrAddBoolean("problem", "charge_audit_diagnostics", false);
  sweep_sphi0 = pin->GetOrAddReal("problem", "sweep_sphi0", 0.0);
  sweep_eta = pin->GetOrAddReal("problem", "sweep_eta", 0.0);
  sweep_tstart = pin->GetOrAddReal("problem", "sweep_tstart", 0.0);
  sweep_rmin = pin->GetOrAddReal("problem", "sweep_rmin", 0.0);
  sweep_rmax = pin->GetOrAddReal("problem", "sweep_rmax", -1.0);
  if (sweep_eta != 0.0) {
    const Real x1_outer_inner = (mesh_size.x1rat == 1.0)
        ? mesh_size.x1max - (mesh_size.x1max - mesh_size.x1min)
              / static_cast<Real>(mesh_size.nx1)
        : DefaultMeshGeneratorX1(1.0 - 1.0 / static_cast<Real>(mesh_size.nx1),
                                 mesh_size);
    const Real dx1_outer = mesh_size.x1max - x1_outer_inner;
    const Real ghost_rmin = mesh_size.x1max;
    const Real ghost_rmax = mesh_size.x1max + static_cast<Real>(NGHOST) * dx1_outer;
    if (sweep_rmax < sweep_rmin || sweep_rmax < ghost_rmin || sweep_rmin > ghost_rmax) {
      std::stringstream msg;
      msg << "### FATAL ERROR in Problem Generator\n"
          << "sweep_eta != 0 requires [sweep_rmin, sweep_rmax] to intersect "
          << "the outer x1 ghost interval [x1max, x1max+ngh*dx1].\n"
          << "Set sweep_rmin <= sweep_rmax explicitly when the sweep is enabled.\n"
          << "sweep interval = [" << sweep_rmin << ", " << sweep_rmax << "], "
          << "outer ghost interval = [" << ghost_rmin << ", " << ghost_rmax << "]"
          << std::endl;
      ATHENA_ERROR(msg);
    }
  }

  // Read torus parameters from input file
  prograde = pin->GetBoolean("problem", "prograde");
  r_edge = pin->GetReal("problem", "r_edge");
  r_peak = pin->GetReal("problem", "r_peak");
  if (r_peak < 0.0) {
    r_peak_max = pin->GetReal("problem", "r_peak_max");
    l = pin->GetReal("problem", "l");
  }
  rho_max = pin->GetReal("problem", "rho_max");

  // Read tilt parameter from input file
  tilt = pin->GetOrAddReal("problem", "tilt_angle", 0.0) * PI/180.0;

  // Read background parameters from input file
  rho_min = pin->GetReal("hydro", "rho_min");
  rho_pow = pin->GetReal("hydro", "rho_pow");
  pgas_min = pin->GetReal("hydro", "pgas_min");
  pgas_pow = pin->GetReal("hydro", "pgas_pow");

  // Read magnetic field parameters from input file
  if (MAGNETIC_FIELDS_ENABLED) {
    std::string field_config_str = pin->GetString("problem", "field_config");
    if (field_config_str == "density") {
      field_config = MagneticFieldConfigs::density;
      pot_r_pow = pin->GetReal("problem", "pot_r_pow");
      pot_rho_pow = pin->GetReal("problem", "pot_rho_pow");
      pot_rho_cutoff = pin->GetReal("problem", "pot_rho_cutoff");
      if (tilt != 0.0) {
        pot_samples = pin->GetReal("problem", "pot_samples");
      }
    } else if (field_config_str == "loops") {
      field_config = MagneticFieldConfigs::loops;
      pot_r_min = pin->GetReal("problem", "pot_r_min");
      pot_r_max = pin->GetReal("problem", "pot_r_max");
      pot_r_num = pin->GetReal("problem", "pot_r_num");
      pot_theta_min = pin->GetReal("problem", "pot_theta_min");
      pot_theta_num = pin->GetReal("problem", "pot_theta_num");
      pot_pgas_pow = pin->GetReal("problem", "pot_pgas_pow");
      pot_pgas_cutoff = pin->GetReal("problem", "pot_pgas_cutoff");
      if (tilt != 0.0) {
        pot_samples = pin->GetReal("problem", "pot_samples");
      }
    } else {
      std::stringstream msg;
      msg << "### FATAL ERROR in Problem Generator\n"
          << "unrecognized field_config input" << std::endl;
      ATHENA_ERROR(msg);
    }
    pot_amp = pin->GetReal("problem", "pot_amp");
    const auto is_integer_valued = [](const Real value) {
      if (!std::isfinite(value)) return false;
      const Real scale = std::max(std::abs(value), static_cast<Real>(1.0));
      const Real tolerance = static_cast<Real>(64.0)
          * std::numeric_limits<Real>::epsilon() * scale;
      return std::abs(value - std::round(value)) <= tolerance;
    };
    const bool valid_tilt_samples = tilt == 0.0
        || (is_integer_valued(pot_samples) && pot_samples >= 2.0);
    const bool valid_loop_geometry =
        field_config != MagneticFieldConfigs::loops
        || (std::isfinite(pot_r_min) && std::isfinite(pot_r_max)
            && pot_r_max > pot_r_min
            && is_integer_valued(pot_r_num) && pot_r_num >= 1.0
            && std::isfinite(pot_theta_min) && pot_theta_min >= 0.0
            && pot_theta_min < 0.5 * PI
            && is_integer_valued(pot_theta_num) && pot_theta_num >= 1.0
            && std::isfinite(pot_pgas_pow) && pot_pgas_pow > 0.0
            && std::isfinite(pot_pgas_cutoff) && pot_pgas_cutoff >= 0.0);
    if (!std::isfinite(pot_amp) || !valid_tilt_samples
        || !valid_loop_geometry) {
      std::stringstream msg;
      msg << "### FATAL ERROR in Problem Generator\n"
          << "magnetic-field controls must be finite; tilted fields require an "
          << "integer pot_samples>=2, and loops require r_max>r_min, positive "
          << "integer radial/polar loop counts, theta_min in [0,pi/2), "
          << "pot_pgas_pow>0, and pot_pgas_cutoff>=0." << std::endl;
      ATHENA_ERROR(msg);
    }
  }

  // Read perturbation parameters from input file
  pert_amp = pin->GetOrAddReal("problem", "pert_amp", 0.0);
  pert_kr = pin->GetOrAddReal("problem", "pert_kr", 0.0);
  pert_kz = pin->GetOrAddReal("problem", "pert_kz", 0.0);
  pert_seed = pin->GetOrAddInteger("problem", "pert_seed", 0);
  pert_mode = pin->GetOrAddInteger("problem", "pert_mode", 0);
  pert_mode_max = pin->GetOrAddInteger("problem", "pert_mode_max", pert_mode);
  pert_phase = pin->GetOrAddReal("problem", "pert_phase", 0.0);
  pert_phase_stride = pin->GetOrAddReal(
      "problem", "pert_phase_stride", 2.39996322972865332);
  pert_spectral_index = pin->GetOrAddReal(
      "problem", "pert_spectral_index", 0.0);
  const bool initial_mode_packet = pert_mode > 0;
  const Real initial_mode_turns = static_cast<Real>(pert_mode_max)
      * std::abs(mesh_size.x3max - mesh_size.x3min) / (2.0 * PI);
  bool initial_modes_periodic = initial_mode_packet;
  if (initial_mode_packet) {
    for (int mode = pert_mode; mode <= pert_mode_max; ++mode) {
      const Real turns = static_cast<Real>(mode)
          * (mesh_size.x3max - mesh_size.x3min) / (2.0 * PI);
      initial_modes_periodic = initial_modes_periodic
          && std::abs(turns - std::round(turns))
             <= 256.0 * std::numeric_limits<Real>::epsilon()
                * std::max(std::abs(turns), static_cast<Real>(1.0));
    }
  }
  if (!std::isfinite(pert_amp) || !std::isfinite(pert_kr)
      || !std::isfinite(pert_kz) || pert_seed < 0
      || !std::isfinite(pert_phase) || !std::isfinite(pert_phase_stride)
      || !std::isfinite(pert_spectral_index)
      || pert_spectral_index < 0.0 || pert_spectral_index > 4.0
      || pert_mode < 0 || pert_mode_max < pert_mode
      || (!initial_mode_packet && pert_mode_max != 0)
      || ((pert_seed != 0 || initial_mode_packet)
          && (pert_amp <= 0.0 || pert_amp > 0.1))
      || (initial_mode_packet
          && (!f3 || multilevel || mesh_size.x3rat != 1.0
              || mesh_bcs[BoundaryFace::inner_x3] != BoundaryFlag::periodic
              || mesh_bcs[BoundaryFace::outer_x3] != BoundaryFlag::periodic
              || 2.0 * initial_mode_turns >= mesh_size.nx3
              || !initial_modes_periodic))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in Problem Generator\n"
        << "perturbation controls must be finite, pert_seed non-negative, and "
        << "pert_amp in (0,0.1] for stochastic or mode-packet seeds. A mode "
        << "packet requires fixed-level 3D, uniform periodic x3, integral "
        << "periods, and modes below Nyquist." << std::endl;
    ATHENA_ERROR(msg);
  }

  // A mature ideal restart can otherwise remain effectively axisymmetric for many
  // dynamical times. This opt-in hook seeds either one resolved periodic low-m
  // mode, or a deterministic contiguous mode packet, in a zero-diffusion native
  // ideal restart or a legacy-to-full-E handoff. It is unavailable to fresh
  // starts, ordinary strict restarts, and AMR/SMR.
  restart_perturb_amp = pin->DoesParameterExist("problem", "restart_perturb_amp")
      ? pin->GetReal("problem", "restart_perturb_amp") : 0.0;
  if (!std::isfinite(restart_perturb_amp) || restart_perturb_amp < 0.0
      || restart_perturb_amp > 0.1) {
    std::stringstream msg;
    msg << "### FATAL ERROR in Problem Generator\n"
        << "restart_perturb_amp must be finite and in [0,0.1]." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (restart_perturb_amp > 0.0) {
    const bool perturb_consumed = pin->GetOrAddBoolean(
        "problem", "restart_perturb_consumed", false);
    bool import_legacy_ideal_restart = false;
    if (pin->DoesParameterExist("diffusion", "import_legacy_ideal_restart")) {
      import_legacy_ideal_restart =
          pin->GetBoolean("diffusion", "import_legacy_ideal_restart");
    } else if (pin->DoesParameterExist("problem", "import_legacy_ideal_restart")) {
      import_legacy_ideal_restart =
          pin->GetBoolean("problem", "import_legacy_ideal_restart");
    }

    if (perturb_consumed) {
      if (import_legacy_ideal_restart) {
        std::stringstream msg;
        msg << "### FATAL ERROR in Problem Generator\n"
            << "restart_perturb_consumed=true cannot be combined with another "
            << "legacy ideal restart import." << std::endl;
        ATHENA_ERROR(msg);
      }
    } else {
      restart_perturb_mode = pin->GetOrAddInteger(
          "problem", "restart_perturb_mode", 4);
      restart_perturb_mode_max = pin->GetOrAddInteger(
          "problem", "restart_perturb_mode_max", restart_perturb_mode);
      restart_perturb_phase = pin->GetOrAddReal(
          "problem", "restart_perturb_phase", 0.0);
      restart_perturb_phase_stride = pin->GetOrAddReal(
          "problem", "restart_perturb_phase_stride", 2.39996322972865332);
      restart_perturb_spectral_index = pin->GetOrAddReal(
          "problem", "restart_perturb_spectral_index", 0.0);
      restart_perturb_polar_power_fraction = pin->GetOrAddReal(
          "problem", "restart_perturb_polar_power_fraction", 0.0);
      restart_perturb_azimuthal_power_fraction = pin->GetOrAddReal(
          "problem", "restart_perturb_azimuthal_power_fraction", 0.0);
      restart_perturb_rmin = pin->GetOrAddReal(
          "problem", "restart_perturb_rmin", mesh_size.x1min);
      restart_perturb_rmax = pin->GetOrAddReal(
          "problem", "restart_perturb_rmax", mesh_size.x1max);
      restart_perturb_floor_factor = pin->GetOrAddReal(
          "problem", "restart_perturb_floor_factor", 10.0);
      restart_density_floor = pin->GetOrAddReal(
          "hydro", "dfloor", std::sqrt(1024 * std::numeric_limits<float>::min()));
      restart_pressure_floor = pin->GetOrAddReal(
          "hydro", "pfloor", std::sqrt(1024 * std::numeric_limits<float>::min()));

      const bool periodic_phi =
          mesh_bcs[BoundaryFace::inner_x3] == BoundaryFlag::periodic
          && mesh_bcs[BoundaryFace::outer_x3] == BoundaryFlag::periodic;
      const bool valid_mode_range = restart_perturb_mode >= 1
          && restart_perturb_mode_max >= restart_perturb_mode;
      const Real domain_turn_fraction = std::abs(
          mesh_size.x3max - mesh_size.x3min) / (2.0 * PI);
      const Real maximum_mode_turns = static_cast<Real>(restart_perturb_mode_max)
                                    * domain_turn_fraction;
      const bool packet_modes_resolved = valid_mode_range
          && (restart_perturb_mode_max == restart_perturb_mode
              || (std::isfinite(maximum_mode_turns)
                  && 2.0 * maximum_mode_turns < mesh_size.nx3));
      bool integral_mode_periods = false;
      if (packet_modes_resolved) {
        integral_mode_periods = true;
        for (int mode = restart_perturb_mode;
             mode <= restart_perturb_mode_max; ++mode) {
          const Real phase_turns = static_cast<Real>(mode)
              * (mesh_size.x3max - mesh_size.x3min) / (2.0 * PI);
          const Real periodic_tol = static_cast<Real>(256.0)
              * std::numeric_limits<Real>::epsilon()
              * std::max(std::abs(phase_turns), static_cast<Real>(1.0));
          integral_mode_periods = integral_mode_periods
              && std::abs(phase_turns - std::round(phase_turns)) <= periodic_tol;
        }
      }
      const bool valid_radial_window = std::isfinite(restart_perturb_rmin)
          && std::isfinite(restart_perturb_rmax)
          && restart_perturb_rmin >= mesh_size.x1min
          && restart_perturb_rmax <= mesh_size.x1max
          && restart_perturb_rmax > restart_perturb_rmin;
      if (!f3 || multilevel || !periodic_phi
          || mesh_size.x3rat != 1.0 || !valid_mode_range
          || !packet_modes_resolved || !integral_mode_periods
          || !std::isfinite(restart_perturb_phase)
          || !std::isfinite(restart_perturb_phase_stride)
          || !std::isfinite(restart_perturb_spectral_index)
          || restart_perturb_spectral_index < 0.0
          || restart_perturb_spectral_index > 4.0
          || !std::isfinite(restart_perturb_polar_power_fraction)
          || restart_perturb_polar_power_fraction < 0.0
          || restart_perturb_polar_power_fraction > 1.0
          || !std::isfinite(restart_perturb_azimuthal_power_fraction)
          || restart_perturb_azimuthal_power_fraction < 0.0
          || restart_perturb_azimuthal_power_fraction > 1.0
          || restart_perturb_polar_power_fraction
             + restart_perturb_azimuthal_power_fraction > 1.0
          || !valid_radial_window
          || !std::isfinite(restart_perturb_floor_factor)
          || restart_perturb_floor_factor < 1.0
          || !std::isfinite(restart_density_floor) || restart_density_floor <= 0.0
          || !std::isfinite(restart_pressure_floor) || restart_pressure_floor <= 0.0) {
        std::stringstream msg;
        msg << "### FATAL ERROR in Problem Generator\n"
            << "A pending restart velocity perturbation requires a zero-diffusion "
            << "native ideal restart or an explicit legacy ideal restart import, "
            << "fixed-level 3D, uniform periodic x3, integral mode periods, "
            << "1<=mode<=mode_max, packet modes below Nyquist, a spectral index "
            << "in [0,4], non-negative polar/azimuthal power fractions whose "
            << "sum is at most one, a finite radial "
            << "window contained in the mesh, "
            << "floor_factor>=1, and positive finite hydro floors."
            << std::endl;
        ATHENA_ERROR(msg);
      }
      EnrollUserRestartInitialization(ApplyMatureRestartVelocityPerturbation);
      // Preserve the applied amplitude and parameters in the converted restart while
      // making the transformation explicitly one-shot on every subsequent reload.
      pin->SetBoolean("problem", "restart_perturb_consumed", true);
      if (Globals::my_rank == 0) {
        std::cout << "M87 one-time restart perturbation: amp=" << restart_perturb_amp
                  << " modes=[" << restart_perturb_mode << ','
                  << restart_perturb_mode_max << ']'
                  << " phase=" << restart_perturb_phase
                  << " phase_stride=" << restart_perturb_phase_stride
                  << " spectral_index=" << restart_perturb_spectral_index
                  << " polar_power_fraction="
                  << restart_perturb_polar_power_fraction
                  << " azimuthal_power_fraction="
                  << restart_perturb_azimuthal_power_fraction
                  << " normalization=azimuthal-rms"
                  << " r=[" << restart_perturb_rmin << ',' << restart_perturb_rmax
                  << "] floor_factor=" << restart_perturb_floor_factor << std::endl;
      }
    }
  }

  // Read flux parameters from input file.
  // Always append one radius near the horizon for Phi_BH and mdot diagnostics.
  const int num_flux_radii_input = pin->GetOrAddInteger("problem", "num_flux_radii", 0);
  const Real r_h = m + std::sqrt(std::max(SQR(m) - SQR(a), static_cast<Real>(0.0)));
  bh_flux_radius = pin->GetOrAddReal("problem", "bh_flux_radius", 1.02 * r_h);
  num_flux_radii = num_flux_radii_input + 1;
  bh_flux_radius_slot = num_flux_radii - 1;
  sweep_state_slot = (num_flux_radii > 0) ? 5 : 2;
  flux_radii = new Real[num_flux_radii];
  for (int n = 0; n < num_flux_radii_input; ++n) {
    std::stringstream flux_name;
    flux_name << "flux_radius_" << n + 1;
    flux_radii[n] = pin->GetReal("problem", flux_name.str().c_str());
  }
  flux_radii[bh_flux_radius_slot] = bh_flux_radius;

  // Read boundary conditions from file
  std::string inner_boundary = pin->GetString("mesh", "ix1_bc");
  std::string outer_boundary = pin->GetString("mesh", "ox1_bc");

  // Enroll user-defined functions
  if (inner_boundary == "user") {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, InflowBoundary);
  }
  if (outer_boundary == "user") {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, OutflowBoundary);
  }
  if (x2rat < 0.0) {
    EnrollUserMeshGenerator(X2DIR, ThetaGrid);
  }
  if (num_flux_radii > 0) {
    const int nflux_history = num_flux_radii * 4;
    const int ndiag_history = resistive_history_diag ? 33 : 0;
    agn_history_offset = nflux_history + 2 + ndiag_history;
    const int nagn_history = agn_zone_history
        ? 1 + 12 * (static_cast<int>(agn_history_edges.size()) - 1) : 0;
    AllocateUserHistoryOutput(agn_history_offset + nagn_history);
    for (int n = 0; n < num_flux_radii; ++n) {
      std::stringstream mdot_name, edot_name, jdot_name, phi_name;
      if (n == bh_flux_radius_slot) {
        mdot_name << "mdot_bh";
        edot_name << "edot_bh";
        jdot_name << "jdot_bh";
        phi_name << "phi_bh";
      } else {
        mdot_name << "mdot_" << n + 1;
        edot_name << "edot_" << n + 1;
        jdot_name << "jdot_" << n + 1;
        phi_name << "phi_" << n + 1;
      }
      EnrollUserHistoryOutput(n * 4, HistorySum, mdot_name.str().c_str());
      EnrollUserHistoryOutput(n * 4 + 1, HistorySum, edot_name.str().c_str());
      EnrollUserHistoryOutput(n * 4 + 2, HistorySum, jdot_name.str().c_str());
      EnrollUserHistoryOutput(n * 4 + 3, HistorySum, phi_name.str().c_str());
    }
    EnrollUserHistoryOutput(nflux_history, HistoryMIn, "m_in");
    EnrollUserHistoryOutput(nflux_history + 1, HistoryDivBMaxNorm, "divb_max_norm",
                            UserHistoryOperation::max);
    if (resistive_history_diag) {
      EnrollUserHistoryOutput(
          nflux_history + 2, HistoryInnerX1HotCount, "innerx1_hot_tuned");
      EnrollUserHistoryOutput(
          nflux_history + 3, HistoryInnerX1HotLooseCount, "innerx1_hot_loose");
      EnrollUserHistoryOutput(
          nflux_history + 4, HistoryInnerX1HotMaxRatio,
          "innerx1_hot_maxratio", UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 5, HistoryElectricResidualSum,
                              "e_res_sum");
      EnrollUserHistoryOutput(nflux_history + 6, HistoryElectricResidualMax,
                              "e_res_max", UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 7, HistoryElectricActiveCount,
                              "e_active_cells");
      EnrollUserHistoryOutput(nflux_history + 8, HistoryElectricRelaxMax,
                              "e_relax_max", UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 9, HistoryElectricRelaxMin,
                              "e_relax_min", UserHistoryOperation::min);
      EnrollUserHistoryOutput(nflux_history + 10, HistoryRecoveryTargetCount,
                              "recovery_target_cells");
      EnrollUserHistoryOutput(nflux_history + 11, HistoryRecoveryIdealCount,
                              "recovery_ideal_cells");
      EnrollUserHistoryOutput(nflux_history + 12, HistoryRecoveryNonconvergedCount,
                              "recovery_nonconverged_cells");
      EnrollUserHistoryOutput(nflux_history + 13, HistoryRecoveryFailureCount,
                              "recovery_failed_cells");
      EnrollUserHistoryOutput(nflux_history + 14, HistoryChargeTotal,
                              "charge_total");
      EnrollUserHistoryOutput(nflux_history + 15, HistoryChargeGaussL1,
                              "charge_gauss_l1");
      EnrollUserHistoryOutput(nflux_history + 16, HistoryChargeGaussMax,
                              "charge_gauss_max", UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 17, HistoryElectricResidualAbsMax,
                              "e_res_abs_max", UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 18, HistoryElectricResidualEnergy,
                              "e_res_energy");
      EnrollUserHistoryOutput(nflux_history + 19, HistoryMagneticEnergyNorm,
                              "b_energy");
      EnrollUserHistoryOutput(nflux_history + 20, HistoryChargeL1,
                              "charge_l1");
      EnrollUserHistoryOutput(nflux_history + 21, HistoryChargeGaussTargetL1,
                              "charge_gauss_target_l1");
      EnrollUserHistoryOutput(nflux_history + 22, HistoryChargeGaussBulkL1,
                              "charge_gauss_bulk_l1");
      EnrollUserHistoryOutput(nflux_history + 23, HistoryChargeGaussBulkTargetL1,
                              "charge_gauss_bulk_target_l1");
      EnrollUserHistoryOutput(nflux_history + 24, HistoryIMEXCouplingIterationsMax,
                              "imex_coupling_iterations_max",
                              UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 25, HistoryRecoveryAdmissibilityCount,
                              "recovery_admissibility_repairs");
      EnrollUserHistoryOutput(nflux_history + 26, HistoryIMEXCouplingQuasiNewtonCount,
                              "imex_coupling_quasinewton_cells");
      EnrollUserHistoryOutput(nflux_history + 27, HistoryIMEXCouplingStepRatioMax,
                              "imex_coupling_step_ratio_max",
                              UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 28, HistoryIMEXCouplingRejectionCount,
                              "imex_coupling_rejected_trials");
      EnrollUserHistoryOutput(nflux_history + 29, HistoryIMEXCouplingResidualMax,
                              "imex_coupling_residual_max",
                              UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 30,
                              HistoryRecoveryAdmissibilityCellCount,
                              "recovery_admissibility_cell_updates");
      EnrollUserHistoryOutput(nflux_history + 31,
                              HistoryRecoveryAdmissibilityMaterialCount,
                              "recovery_admissibility_material_updates");
      EnrollUserHistoryOutput(nflux_history + 32,
                              HistoryRecoveryAdmissibilityEulerianEnergy,
                              "recovery_admissibility_eulerian_energy");
      EnrollUserHistoryOutput(nflux_history + 33,
                              HistoryRecoveryAdmissibilityRelativeMax,
                              "recovery_admissibility_relative_max",
                              UserHistoryOperation::max);
      EnrollUserHistoryOutput(nflux_history + 34,
                              HistoryRecoveryAdmissibilityFloorRatioMax,
                              "recovery_admissibility_floor_ratio_max",
                              UserHistoryOperation::max);
    }
    if (agn_zone_history) {
      EnrollUserHistoryOutput(agn_history_offset, HistoryAGNHeating, "agn_cycle",
                             UserHistoryOperation::max);
      const char *quantities[] = {"qp", "q4", "vp"};
      const char *regions[] = {"all", "equator", "sheath", "high_latitude"};
      int index = agn_history_offset + 1;
      for (int zone = 0; zone + 1 < static_cast<int>(agn_history_edges.size());
           ++zone) {
        for (int region = 0; region < 4; ++region) {
          for (int quantity = 0; quantity < 3; ++quantity) {
            std::stringstream name;
            name << "agn_" << quantities[quantity] << "_z" << zone
                 << "_" << regions[region];
            EnrollUserHistoryOutput(index++, HistoryAGNHeating, name.str().c_str());
          }
        }
      }
    }
  }

  // Calculate global constants describing torus and tilt
  if (r_peak >= 0.0) {
    l = CalculateLFromRPeak(r_peak);
  } else {
    r_peak = CalculateRPeakFromL(l);
  }
  log_h_edge = LogHAux(r_edge, 1.0);
  log_h_peak = LogHAux(r_peak, 1.0) - log_h_edge;
  pgas_over_rho_peak = (gamma_adi - 1.0) / gamma_adi * std::expm1(log_h_peak);
  rho_amp = rho_max / std::pow(pgas_over_rho_peak, 1.0 / (gamma_adi - 1.0));
  sin_tilt = std::sin(tilt);
  cos_tilt = std::cos(tilt);
  return;
}

//----------------------------------------------------------------------------------------
void CoronalCooling(MeshBlock *pmb, const Real time, const Real dt,
    const AthenaArray<Real> &prim, const AthenaArray<Real> &,
    const AthenaArray<Real> &, AthenaArray<Real> &cons, AthenaArray<Real> &) {
  if (coronal_loss_strength == 0.0) return;
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];
  auto &audit = pmb->phydro->conservation_audit;
  audit.SaveConserved(cons);
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real theta = pmb->pcoord->x2v(j);
      const Real latitude = std::abs(theta-0.5*PI);
      if (latitude < 0.35 || latitude >= 0.8) continue;
      pmb->pcoord->CellMetric(k, j, pmb->is, pmb->ie, g, gi);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real radius = pmb->pcoord->x1v(i);
        if (radius < 3.0 || radius >= 8.0) continue;
        const int node = radius < 5.0 ? 0 : (radius < 6.0 ? 1 : 2);
        const Real rate = coronal_loss_strength
            * coronal_loss_table.Rate(time-coronal_loss_origin, node);
        const Real pressure = prim(IPR, k, j, i);
        const Real internal = pressure/(gamma_adi-1.0);
        const Real uu1 = prim(IVX, k, j, i);
        const Real uu2 = prim(IVY, k, j, i);
        const Real uu3 = prim(IVZ, k, j, i);
        const Real gamma = std::sqrt(1.0+g(I11,i)*uu1*uu1
            +g(I22,i)*uu2*uu2+g(I33,i)*uu3*uu3
            +2.0*g(I12,i)*uu1*uu2+2.0*g(I13,i)*uu1*uu3
            +2.0*g(I23,i)*uu2*uu3);
        const Real alpha = std::sqrt(-1.0/gi(I00,i));
        const Real u0 = gamma/alpha;
        const Real u1 = uu1-alpha*gamma*gi(I01,i);
        const Real u2 = uu2-alpha*gamma*gi(I02,i);
        const Real u3 = uu3-alpha*gamma*gi(I03,i);
        Real uc0, uc1, uc2, uc3;
        pmb->pcoord->LowerVectorCell(u0, u1, u2, u3, k, j, i,
                                   &uc0, &uc1, &uc2, &uc3);
        if (!std::isfinite(internal) || internal <= 0.0
            || dt*rate/u0 > 0.05) {
          throw std::runtime_error("Coronal cooling requires a positive resolved thermal step");
        }
        const auto delta = coronal_cooling::Increment(rate*internal, dt,
            {{uc0, uc1, uc2, uc3}});
        cons(IEN,k,j,i) += delta[0];
        cons(IM1,k,j,i) += delta[1];
        cons(IM2,k,j,i) += delta[2];
        cons(IM3,k,j,i) += delta[3];
      }
    }
  }
  audit.RecordCorrection(cons, ConservationAudit::radiation);
}

void Mesh::UserWorkInLoop() {
  if (nblocal == 0 || !my_blocks(0)->phydro->conservation_audit.enabled) return;
  std::array<Real, ConservationAudit::nvalues> totals{};
  const bool exchange_enabled = my_blocks(0)->phydro->conservation_audit.em_exchange_enabled;
  std::array<Real, 4> exchange{};
  std::array<Real, ConservationAudit::nem_split> em_split{};
  std::array<Real, 4> em_recovery{};
  for (int b = 0; b < nblocal; ++b) {
    Hydro *ph = my_blocks(b)->phydro;
    ph->conservation_audit.EndStep(ph->u);
    for (int n = 0; n < ConservationAudit::nvalues; ++n) {
      totals[n] += ph->conservation_audit.values[n];
    }
    if (exchange_enabled) {
      for (int n = 0; n < 4; ++n) exchange[n] += ph->conservation_audit.em_exchange[n];
      for (int n = 0; n < 4; ++n) em_recovery[n] += ph->conservation_audit.em_recovery[n];
      for (int n = 0; n < ConservationAudit::nem_split; ++n) {
        em_split[n] += ph->conservation_audit.em_split[n];
      }
    }
  }
#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, totals.data(), ConservationAudit::nvalues,
                MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  if (exchange_enabled) {
    MPI_Allreduce(MPI_IN_PLACE, exchange.data(), 4,
                  MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, em_split.data(), ConservationAudit::nem_split,
                  MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, em_recovery.data(), 4,
                  MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  }
#endif
  if (Globals::my_rank != 0) return;
  static std::ofstream audit;
  if (!audit.is_open()) {
    audit.open("conservation_audit.csv", std::ios::app);
    if (!audit) {
      std::stringstream msg;
      msg << "Cannot open conservation_audit.csv\n";
      ATHENA_ERROR(msg);
    }
    if (audit.tellp() == 0) {
      audit << "cycle,time_start,time_end,energy_begin,mass_begin,energy_end,mass_end,"
            << "energy_inner,mass_inner,energy_outer,mass_outer,"
            << "energy_transverse,mass_transverse,energy_interface,mass_interface,"
            << "energy_coupled,mass_coupled,"
            << "energy_recovery,mass_recovery,energy_radiation,mass_radiation\n";
    }
    audit << std::scientific << std::setprecision(17);
  }
  audit << ncycle+1 << ',' << time << ',' << time+dt;
  for (Real value : totals) audit << ',' << value;
  audit << '\n';
  audit.flush();
  if (exchange_enabled) {
    static std::ofstream exchange_file;
    if (!exchange_file.is_open()) {
      exchange_file.open("em_exchange_stages.csv", std::ios::app);
      if (!exchange_file) {
        std::stringstream msg;
        msg << "Cannot open em_exchange_stages.csv\n";
        ATHENA_ERROR(msg);
      }
      if (exchange_file.tellp() == 0) {
        exchange_file << "cycle,time_start,time_end,stage1_conduction_power,"
                      << "stage1_advection_power,stage2_conduction_power,"
                      << "stage2_advection_power\n";
      }
      exchange_file << std::scientific << std::setprecision(17);
    }
    exchange_file << ncycle+1 << ',' << time << ',' << time+dt;
    for (Real value : exchange) exchange_file << ',' << value;
    exchange_file << '\n';
    exchange_file.flush();
    static std::ofstream split_file;
    if (!split_file.is_open()) {
      split_file.open("em_increment_split.csv", std::ios::app);
      if (!split_file) {
        std::stringstream msg;
        msg << "Cannot open em_increment_split.csv\n";
        ATHENA_ERROR(msg);
      }
      if (split_file.tellp() == 0) {
        split_file << "cycle,time_start,time_end,em_begin,em_end,magnetic_increment,"
                   << "electric_transport_increment,electric_charge_increment,"
                   << "electric_stiff_increment,electric_update_defect,"
                   << "quadratic_identity_error,electric_defect_norm2,electric_delta_norm2,"
                   << "electric_cleaning_increment\n";
      }
      split_file << std::scientific << std::setprecision(17);
    }
    split_file << ncycle+1 << ',' << time << ',' << time+dt;
    for (Real value : em_split) split_file << ',' << value;
    split_file << '\n';
    split_file.flush();
    static std::ofstream recovery_file;
    if (!recovery_file.is_open()) {
      recovery_file.open("em_recovery_changes.csv", std::ios::app);
      if (!recovery_file) {
        std::stringstream msg;
        msg << "Cannot open em_recovery_changes.csv";
        ATHENA_ERROR(msg);
      }
      if (recovery_file.tellp() == 0) {
        recovery_file << "cycle,time_start,time_end,bcc_refresh_stage_weighted,"
                      << "fluid_recovery_stage_weighted,bcc_refresh_field_norm2,"
                      << "fluid_recovery_field_norm2\n";
      }
      recovery_file << std::scientific << std::setprecision(17);
    }
    recovery_file << ncycle+1 << ',' << time << ',' << time+dt;
    for (Real value : em_recovery) recovery_file << ',' << value;
    recovery_file << '\n';
    recovery_file.flush();
  }
}

//----------------------------------------------------------------------------------------
// Function for cleaning up Mesh
// Inputs:
//   pin: input parameters (unused)
// Outputs: (none)

void Mesh::UserWorkAfterLoop(ParameterInput *pin) {
  if (num_flux_radii > 0) {
    delete[] flux_radii;
  }
  return;
}

//----------------------------------------------------------------------------------------
// Function for preparing MeshBlock
// Inputs:
//   pin: input parameters (unused)
// Outputs: (none)
// Notes:
//   User arrays are metric and its inverse.

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  plasmoid_diag = pin->GetOrAddBoolean("problem", "plasmoid_diagnostics", false);
  charge_audit_diag = pin->GetOrAddBoolean("problem", "charge_audit_diagnostics", false);

  // Allocate space for user output variables
  if (MAGNETIC_FIELDS_ENABLED) {
    const int charge_audit_offset = plasmoid_diag ? 22 : 4;
    AllocateUserOutputVariables(charge_audit_offset + (charge_audit_diag ? 2 : 0));
    SetUserOutputVariableName(0, "gamma");
    SetUserOutputVariableName(1, "pmag");
    SetUserOutputVariableName(2, "Jsq");
    SetUserOutputVariableName(3, "Qohm");
    if (plasmoid_diag) {
      SetUserOutputVariableName(4, "eta_ohm");
      SetUserOutputVariableName(5, "Jperp1");
      SetUserOutputVariableName(6, "Jperp2");
      SetUserOutputVariableName(7, "Jperp3");
      SetUserOutputVariableName(8, "E1");
      SetUserOutputVariableName(9, "E2");
      SetUserOutputVariableName(10, "E3");
      SetUserOutputVariableName(11, "rho_e");
      SetUserOutputVariableName(12, "sigma");
      SetUserOutputVariableName(13, "beta_inv");
      SetUserOutputVariableName(14, "active_eta");
      SetUserOutputVariableName(15, "E_dot_B");
      SetUserOutputVariableName(16, "vhat_r");
      SetUserOutputVariableName(17, "vhat_th");
      SetUserOutputVariableName(18, "vhat_phi");
      SetUserOutputVariableName(19, "eta_trig_alpha");
      SetUserOutputVariableName(20, "eta_trig_smooth");
      SetUserOutputVariableName(21, "eta_cap_ratio");
    }
    if (charge_audit_diag) {
      SetUserOutputVariableName(charge_audit_offset, "rho_evolved");
      SetUserOutputVariableName(charge_audit_offset + 1, "gauss_error");
    }
  } else {
    AllocateUserOutputVariables(1);
    SetUserOutputVariableName(0, "gamma");
  }

  // Allocate space for scratch arrays
  AllocateRealUserMeshBlockDataField(num_flux_radii > 0 ? 6 : 3);
  ruser_meshblock_data[0].NewAthenaArray(NMETRIC, ie + NGHOST + 1);
  ruser_meshblock_data[1].NewAthenaArray(NMETRIC, ie + NGHOST + 1);
  ruser_meshblock_data[sweep_state_slot].NewAthenaArray(1);
  ruser_meshblock_data[sweep_state_slot](0) = 0.0;

  // Allocate space for history variable computation
  if (num_flux_radii > 0) {
    ruser_meshblock_data[2].NewAthenaArray(num_flux_radii);
    ruser_meshblock_data[3].NewAthenaArray(num_flux_radii, je + 1);
    ruser_meshblock_data[4].NewAthenaArray(num_flux_radii, 5);
    AllocateIntUserMeshBlockDataField(1);
    iuser_meshblock_data[0].NewAthenaArray(num_flux_radii);
    // These arrays are derived history geometry/accumulators. Deterministic
    // initialization is required when a converted restart is written before
    // the first UserWorkInLoop call.
    ruser_meshblock_data[2].ZeroClear();
    ruser_meshblock_data[3].ZeroClear();
    ruser_meshblock_data[4].ZeroClear();
    iuser_meshblock_data[0].ZeroClear();
    for (int n = 0; n < num_flux_radii; ++n) {
      if (flux_radii[n] >= pcoord->x1f(is) && flux_radii[n] < pcoord->x1f(ie+1)) {
        int i;
        for (i = is; i <= ie + 1; ++i) {
          if (pcoord->x1v(i) > flux_radii[n]) {
            break;
          }
        }
        iuser_meshblock_data[0](n) = i - 1;
        ruser_meshblock_data[2](n) =
            (flux_radii[n] - pcoord->x1v(i-1)) / pcoord->dx1v(i-1);
        for (int j = js; j <= je; ++j) {
          Real cos_theta_m = std::cos(pcoord->x2f(j));
          Real cos_theta_p = std::cos(pcoord->x2f(j+1));
          ruser_meshblock_data[3](n,j) =
              1.0/3.0 * std::abs(cos_theta_m - cos_theta_p) * pcoord->dx3f(ks)
              * (3.0 * SQR(flux_radii[n]) + SQR(a) * (SQR(cos_theta_m)
              + cos_theta_m * cos_theta_p + SQR(cos_theta_p)));
        }
      } else {
        iuser_meshblock_data[0](n) = -1;
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
// Function for setting initial conditions
// Inputs:
//   pin: parameters
// Outputs: (none)
// Notes:
//   Initializes Fishbone-Moncrief torus.
//     Sets both primitive and conserved variables.
//   Defines and enrolls fixed r- and theta-direction boundary conditions.
//   References:
//     Fishbone & Moncrief 1976, ApJ 207 962 (FM)
//     Fishbone 1977, ApJ 215 323 (F)
//   Assumes x3 is axisymmetric direction.

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  // Prepare index bounds
  int il = is - NGHOST;
  int iu = ie + NGHOST;
  int jl = js;
  int ju = je;
  if (block_size.nx2 > 1) {
    jl -= NGHOST;
    ju += NGHOST;
  }
  int kl = ks;
  int ku = ke;
  if (block_size.nx3 > 1) {
    kl -= NGHOST;
    ku += NGHOST;
  }

  // Prepare scratch arrays
  AthenaArray<Real> &g = ruser_meshblock_data[0];
  AthenaArray<Real> &gi = ruser_meshblock_data[1];

  // Initialize primitive values
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      pcoord->CellMetric(k, j, il, iu, g, gi);
      for (int i = il; i <= iu; ++i) {
        // Extract preferred coordinates of cell
        Real x1 = pcoord->x1v(i);
        Real x2 = pcoord->x2v(j);
        Real x3 = pcoord->x3v(k);

        // Calculate spherical Kerr-Schild coordinates of cell
        Real r, th, ph;
        GetKerrSchildCoordinates(x1, x2, x3, &r, &th, &ph);

        // Calculate Boyer-Lindquist coordinates of cell
        Real r_bl, th_bl, ph_bl;
        GetBoyerLindquistCoordinates(x1, x2, x3, &r_bl, &th_bl, &ph_bl);
        Real sth_bl = std::sin(th_bl);
        Real cth_bl = std::cos(th_bl);
        Real sph_bl = std::sin(ph_bl);
        Real cph_bl = std::cos(ph_bl);

        // Account for tilt
        Real sth_bl_t, cth_bl_t; // ph_bl_t;
        if (tilt == 0.0) {
          sth_bl_t = std::abs(sth_bl);
          cth_bl_t = cth_bl;
          //ph_bl_t = (sth_bl < 0.0) ? ph_bl - PI : ph_bl;
        } else {
          Real x_bl = sth_bl * cph_bl;
          Real y_bl = sth_bl * sph_bl;
          Real z_bl = cth_bl;
          Real x_bl_t = cos_tilt * x_bl - sin_tilt * z_bl;
          Real y_bl_t = y_bl;
          Real z_bl_t = sin_tilt * x_bl + cos_tilt * z_bl;
          sth_bl_t = std::hypot(x_bl_t, y_bl_t);
          cth_bl_t = z_bl_t;
          //ph_bl_t = std::atan2(y_bl_t, x_bl_t);
        }

        // Determine if we are in the torus
        Real log_h;
        bool in_torus = false;
        if (r_bl >= r_edge) {
          log_h = LogHAux(r_bl, sth_bl_t) - log_h_edge;  // (FM 3.6)
          if (log_h >= 0.0) {
            in_torus = true;
          }
        }

        // Calculate background primitives
        Real rho = rho_min * std::pow(r, rho_pow);
        Real pgas = pgas_min * std::pow(r, pgas_pow);
        Real uu1 = 0.0;
        Real uu2 = 0.0;
        Real uu3 = 0.0;

        // Overwrite primitives inside torus
        if (in_torus) {
          // Calculate thermodynamic variables
          Real pgas_over_rho = (gamma_adi - 1.0) / gamma_adi * std::expm1(log_h);
          rho = rho_amp * std::pow(pgas_over_rho, 1.0 / (gamma_adi - 1.0));
          pgas = pgas_over_rho * rho;

          // Calculate velocities in Boyer-Lindquist coordinates
          Real u0_bl, u1_bl, u2_bl, u3_bl;
          CalculateVelocityInTiltedTorus(r_bl, th_bl, ph_bl, &u0_bl, &u1_bl, &u2_bl,
              &u3_bl);

          // Transform to preferred coordinates
          Real u0, u1, u2, u3;
          TransformContravariantFromBoyerLindquist(u0_bl, 0.0, u2_bl, u3_bl, x1, x2, x3,
              &u0, &u1, &u2, &u3);
          uu1 = u1 - gi(I01,i) / gi(I00,i) * u0;
          uu2 = u2 - gi(I02,i) / gi(I00,i) * u0;
          uu3 = u3 - gi(I03,i) / gi(I00,i) * u0;
        }

        // Set primitives, including the optional radial velocity perturbation.
        Real rr_bl = r_bl * sth_bl_t;
        Real z_bl = r_bl * cth_bl_t;
        Real amp_rel = 0.0;
        if (in_torus) {
          amp_rel = InitialPerturbationAmplitude(this, k, j, i, rr_bl, z_bl, ph_bl);
        }
        Real amp_abs = amp_rel * uu3;
        Real pert_uur = rr_bl / r_bl * amp_abs;
        Real pert_uutheta = cth_bl / r_bl * amp_abs;
        phydro->w(IDN,k,j,i) = phydro->w1(IDN,k,j,i) = rho;
        phydro->w(IPR,k,j,i) = phydro->w1(IPR,k,j,i) = pgas;
        phydro->w(IVX,k,j,i) = phydro->w1(IVX,k,j,i) = uu1 + pert_uur;
        phydro->w(IVY,k,j,i) = phydro->w1(IVY,k,j,i) = uu2 + pert_uutheta;
        phydro->w(IVZ,k,j,i) = phydro->w1(IVZ,k,j,i) = uu3;
      }
    }
  }

  // Initialize magnetic fields
  if (MAGNETIC_FIELDS_ENABLED) {
    // Initialize B^1
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        for (int i = il; i <= iu + 1; ++i) {
          Real x1 = pcoord->x1f(i);
          Real x2_m = pcoord->x2f(j);
          Real x2_p = pcoord->x2f(j+1);
          Real x3_m = pcoord->x3f(k);
          Real x3_p = pcoord->x3f(k+1);
          Real a_2_3m = IntegratedA2(x1, x2_m, x2_p, x3_m);
          Real a_2_3p = IntegratedA2(x1, x2_m, x2_p, x3_p);
          Real a_3_2m = IntegratedA3(x1, x2_m, x3_m, x3_p);
          Real a_3_2p = IntegratedA3(x1, x2_p, x3_m, x3_p);
          Real area = pcoord->GetFace1Area(k,j,i);
          if (area > 0.0 && !(std::isnan(a_2_3m) || std::isnan(a_2_3p)
                || std::isnan(a_3_2m) || std::isnan(a_3_2p))) {
            pfield->b.x1f(k,j,i) = (a_3_2p - a_3_2m - a_2_3p + a_2_3m) / area;
          } else {
            pfield->b.x1f(k,j,i) = 0.0;
          }
        }
      }
    }

    // Initialize B^2
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju + 1; ++j) {
        for (int i = il; i <= iu; ++i) {
          Real x1_m = pcoord->x1f(i);
          Real x1_p = pcoord->x1f(i+1);
          Real x2 = pcoord->x2f(j);
          Real x3_m = pcoord->x3f(k);
          Real x3_p = pcoord->x3f(k+1);
          Real a_1_3m = IntegratedA1(x1_m, x1_p, x2, x3_m);
          Real a_1_3p = IntegratedA1(x1_m, x1_p, x2, x3_p);
          Real a_3_1m = IntegratedA3(x1_m, x2, x3_m, x3_p);
          Real a_3_1p = IntegratedA3(x1_p, x2, x3_m, x3_p);
          Real area = pcoord->GetFace2Area(k,j,i);
          if (area > 0.0 && !(std::isnan(a_1_3m) || std::isnan(a_1_3p)
                || std::isnan(a_3_1m) || std::isnan(a_3_1p))) {
            pfield->b.x2f(k,j,i) = (a_1_3p - a_1_3m - a_3_1p + a_3_1m) / area;
          } else {
            pfield->b.x2f(k,j,i) = 0.0;
          }
        }
      }
    }

    // Initialize B^3
    for (int k = kl; k <= ku + 1; ++k) {
      for (int j = jl; j <= ju; ++j) {
        for (int i = il; i <= iu; ++i) {
          Real x1_m = pcoord->x1f(i);
          Real x1_p = pcoord->x1f(i+1);
          Real x2_m = pcoord->x2f(j);
          Real x2_p = pcoord->x2f(j+1);
          Real x3 = pcoord->x3f(k);
          Real a_1_2m = IntegratedA1(x1_m, x1_p, x2_m, x3);
          Real a_1_2p = IntegratedA1(x1_m, x1_p, x2_p, x3);
          Real a_2_1m = IntegratedA2(x1_m, x2_m, x2_p, x3);
          Real a_2_1p = IntegratedA2(x1_p, x2_m, x2_p, x3);
          Real area = pcoord->GetFace3Area(k,j,i);
          if (area > 0.0 && !(std::isnan(a_1_2m) || std::isnan(a_1_2p)
                || std::isnan(a_2_1m) || std::isnan(a_2_1p))) {
            pfield->b.x3f(k,j,i) = (a_2_1p - a_2_1m - a_1_2p + a_1_2m) / area;
          } else {
            pfield->b.x3f(k,j,i) = 0.0;
          }
        }
      }
    }
    // Calculate cell-centered magnetic field
    pfield->CalculateCellCenteredField(pfield->b, pfield->bcc, pcoord, il, iu, jl, ju, kl,
                                       ku);
  }

  // Initialize conserved values
  peos->PrimitiveToConserved(phydro->w, pfield->bcc, phydro->u, pcoord, il, iu, jl, ju,
      kl, ku);

  // Call user work function to set output variables
  UserWorkInLoop();
  return;
}

//----------------------------------------------------------------------------------------
// Function responsible for storing history quantities for output
// Inputs: (none)
// Outputs: (none)
// Notes:
//   Writes to ruser_meshblock_data[4] array the following quantities:
//     n,0: mdot (mass flux across specified radius)
//     n,1: edot (energy flux across specified radius)
//     n,2: jdot (angular momentum flux across specified radius)
//     n,3: phi (magnetic flux through specified radius)
//     0,4: m_in (mass inside shell r_H <= r <= 10 r_g)

void MeshBlock::UserWorkInLoop() {
  // Prepare scratch arrays
  AthenaArray<Real> &g = ruser_meshblock_data[0];
  AthenaArray<Real> &gi = ruser_meshblock_data[1];

  if (num_flux_radii > 0) {
    const Real r_h = m + std::sqrt(std::max(SQR(m) - SQR(a), static_cast<Real>(0.0)));
    const Real m_in_rmax = 10.0 * m;

    // Clear storage for history output accumulation
    for (int n = 0; n < num_flux_radii; ++n) {
      for (int q = 0; q < 5; ++q) {
        ruser_meshblock_data[4](n,q) = 0.0;
      }
    }
    // Go through all cells
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        pcoord->CellMetric(k, j, is, ie, g, gi);
        for (int i = is; i <= ie; ++i) {
          // Calculate normal-frame Lorentz factor
          Real uu1 = phydro->w(IVX,k,j,i);
          Real uu2 = phydro->w(IVY,k,j,i);
          Real uu3 = phydro->w(IVZ,k,j,i);
          Real tmp = g(I11,i) * SQR(uu1) + 2.0 * g(I12,i) * uu1 * uu2
              + 2.0 * g(I13,i) * uu1 * uu3 + g(I22,i) * SQR(uu2)
              + 2.0 * g(I23,i) * uu2 * uu3 + g(I33,i) * SQR(uu3);
          Real gamma = std::sqrt(1.0 + tmp);

          // Calculate 4-velocity
          Real alpha = std::sqrt(-1.0 / gi(I00,i));
          Real u0 = gamma / alpha;
          Real u1 = uu1 - alpha * gamma * gi(I01,i);
          Real u2 = uu2 - alpha * gamma * gi(I02,i);
          Real u3 = uu3 - alpha * gamma * gi(I03,i);
          Real u_0, u_1, u_2, u_3;
          pcoord->LowerVectorCell(u0, u1, u2, u3, k, j, i, &u_0, &u_1, &u_2, &u_3);

          // Calculate 4-magnetic field
          Real bb1 = 0.0, bb2 = 0.0, bb3 = 0.0;
          Real b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;
          Real b_0 = 0.0, b_1 = 0.0, b_2 = 0.0, b_3 = 0.0;
          if (MAGNETIC_FIELDS_ENABLED) {
            bb1 = pfield->bcc(IB1,k,j,i);
            bb2 = pfield->bcc(IB2,k,j,i);
            bb3 = pfield->bcc(IB3,k,j,i);
            b0 = u_1 * bb1 + u_2 * bb2 + u_3 * bb3;
            b1 = (bb1 + b0 * u1) / u0;
            b2 = (bb2 + b0 * u2) / u0;
            b3 = (bb3 + b0 * u3) / u0;
            pcoord->LowerVectorCell(b0, b1, b2, b3, k, j, i, &b_0, &b_1, &b_2, &b_3);
          }

          // Calculate magnetic pressure
          Real b_sq = b0 * b_0 + b1 * b_1 + b2 * b_2 + b3 * b_3;
          const Real rho = phydro->w(IDN,k,j,i);

          Real r_ks, th_ks, ph_ks;
          GetKerrSchildCoordinates(pcoord->x1v(i), pcoord->x2v(j), pcoord->x3v(k),
                                   &r_ks, &th_ks, &ph_ks);
          if (r_ks >= r_h && r_ks <= m_in_rmax) {
            ruser_meshblock_data[4](0,4) += rho * u0 * pcoord->GetCellVolume(k,j,i);
          }

          // Check for contribution to history output
          for (int n = 0; n < num_flux_radii; ++n) {
            if (iuser_meshblock_data[0](n) == i || iuser_meshblock_data[0](n) + 1 == i) {
              Real factor = ruser_meshblock_data[2](n);
              if (iuser_meshblock_data[0](n) == i) {
                factor = 1.0 - ruser_meshblock_data[2](n);
              }
              const Real pgas = phydro->w(IPR,k,j,i);
              const Real wgas = rho + gamma_adi / (gamma_adi - 1.0) * pgas;
              Real t1_0 = (wgas + b_sq) * u1 * u_0 - b1 * b_0;
              Real t1_3 = (wgas + b_sq) * u1 * u_3 - b1 * b_3;
              if (pfield->fdif.FullResistiveGRMHDEnabled()
                  && pfield->fdif.HasElectricState()) {
                Real tem[4][4];
                electric_geometry::ComputeEMStressEnergyContravariant(
                    g(I11,i), g(I12,i), g(I13,i), g(I22,i), g(I23,i), g(I33,i),
                    gi(I00,i), gi(I01,i), gi(I02,i), gi(I03,i),
                    gi(I11,i), gi(I12,i), gi(I13,i), gi(I22,i), gi(I23,i), gi(I33,i),
                    pfield->ecc(IB1,k,j,i), pfield->ecc(IB2,k,j,i),
                    pfield->ecc(IB3,k,j,i), bb1, bb2, bb3, tem);
                const Real tem1_0 = tem[1][0] * g(I00,i) + tem[1][1] * g(I01,i)
                                  + tem[1][2] * g(I02,i) + tem[1][3] * g(I03,i);
                const Real tem1_3 = tem[1][0] * g(I03,i) + tem[1][1] * g(I13,i)
                                  + tem[1][2] * g(I23,i) + tem[1][3] * g(I33,i);
                t1_0 = wgas * u1 * u_0 + tem1_0;
                t1_3 = wgas * u1 * u_3 + tem1_3;
              }
              Real area = ruser_meshblock_data[3](n,j);
              ruser_meshblock_data[4](n,0) -= factor * rho * u1 * area;
              ruser_meshblock_data[4](n,1) += factor * t1_0 * area;
              ruser_meshblock_data[4](n,2) += factor * t1_3 * area;
              ruser_meshblock_data[4](n,3) +=
                  factor * 0.5 * std::sqrt(4.0*PI) * std::abs(bb1) * area;
            }
          }
        }
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
// Function responsible for storing cell quantities for output
// Inputs:
//   pin: input parameters (unused)
// Outputs: (none)
// Notes:
//   Writes to user_out_var array the following quantities:
//     0,k,j,i: gamma (normal-frame Lorentz factor)
//     1,k,j,i: pmag (fluid-frame magnetic pressure, if magnetic fields enabled)
//     2,k,j,i: Jsq = j_{perp,i} j_perp^i using the projected conduction current
//     3,k,j,i: Qohm = eta_local * Jsq
//     4-21,k,j,i: optional plasmoid diagnostics when plasmoid_diagnostics=true
//     final two slots: optional evolved charge and q_evolved-q_Gauss audit fields

void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin) {
  // Prepare scratch arrays
  AthenaArray<Real> &g = ruser_meshblock_data[0];
  AthenaArray<Real> &gi = ruser_meshblock_data[1];
  const bool have_electric =
      MAGNETIC_FIELDS_ENABLED && pfield->fdif.field_diffusion_defined
      && pfield->fdif.HasElectricState();
  const bool have_charge = have_electric && pfield->fdif.HasChargeState();
  // The ideal prescription has no evolved E or charge, but its ideal-E
  // closure (eta, J_cond, rho_e and trigger) is available for output.
  const bool have_current = have_charge
      || (MAGNETIC_FIELDS_ENABLED && pfield->fdif.IdealOhmicPrescriptionEnabled());
  const bool full_resistive = MAGNETIC_FIELDS_ENABLED
      && pfield->fdif.FullResistiveGRMHDEnabled();
  if (charge_audit_diag && have_charge) {
    pfield->fdif.RefreshGaussDiagnostic();
  }
  const int charge_audit_offset = plasmoid_diag ? 22 : 4;
  // Output must be observational. E, B, primitives, and the optional evolved
  // charge are the completed RK state. j_perp, rho_e, eta, and the trigger
  // diagnostics are the mutually consistent c=1 implicit-stage closure.
  // Recomputing either representation here would make subsequent evolution
  // depend on dump cadence.

  // Go through all cells
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      pcoord->CellMetric(k, j, is, ie, g, gi);
      for (int i = is; i <= ie; ++i) {
        // Calculate normal-frame Lorentz factor
        Real uu1 = phydro->w(IVX,k,j,i);
        Real uu2 = phydro->w(IVY,k,j,i);
        Real uu3 = phydro->w(IVZ,k,j,i);
        Real tmp = g(I11,i) * SQR(uu1) + 2.0 * g(I12,i) * uu1 * uu2
            + 2.0 * g(I13,i) * uu1 * uu3 + g(I22,i) * SQR(uu2)
            + 2.0 * g(I23,i) * uu2 * uu3 + g(I33,i) * SQR(uu3);
        Real gamma = std::sqrt(1.0 + tmp);
        user_out_var(0,k,j,i) = gamma;

        // Calculate 4-velocity
        Real alpha = std::sqrt(-1.0 / gi(I00,i));
        Real u0 = gamma / alpha;
        Real u1 = uu1 - alpha * gamma * gi(I01,i);
        Real u2 = uu2 - alpha * gamma * gi(I02,i);
        Real u3 = uu3 - alpha * gamma * gi(I03,i);
        Real u_0, u_1, u_2, u_3;
        pcoord->LowerVectorCell(u0, u1, u2, u3, k, j, i, &u_0, &u_1, &u_2, &u_3);

        // Calculate 4-magnetic field
        Real bb1 = 0.0, bb2 = 0.0, bb3 = 0.0;
        Real b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;
        Real b_0 = 0.0, b_1 = 0.0, b_2 = 0.0, b_3 = 0.0;
        if (MAGNETIC_FIELDS_ENABLED) {
          bb1 = pfield->bcc(IB1,k,j,i);
          bb2 = pfield->bcc(IB2,k,j,i);
          bb3 = pfield->bcc(IB3,k,j,i);
          b0 = u_1 * bb1 + u_2 * bb2 + u_3 * bb3;
          b1 = (bb1 + b0 * u1) / u0;
          b2 = (bb2 + b0 * u2) / u0;
          b3 = (bb3 + b0 * u3) / u0;
          pcoord->LowerVectorCell(b0, b1, b2, b3, k, j, i, &b_0, &b_1, &b_2, &b_3);
        }

        // Calculate magnetic pressure. The standard Athena++ expression above
        // assumes the ideal electric field. For an independently evolved E,
        // evaluate the same comoving invariant from the complete EM state.
        Real b_sq = b0 * b_0 + b1 * b_1 + b2 * b_2 + b3 * b_3;
        if (MAGNETIC_FIELDS_ENABLED) {
          Real e1_diag = 0.0;
          Real e2_diag = 0.0;
          Real e3_diag = 0.0;
          if (have_electric) {
            e1_diag = pfield->ecc(IB1, k, j, i);
            e2_diag = pfield->ecc(IB2, k, j, i);
            e3_diag = pfield->ecc(IB3, k, j, i);
          }
          const Real inv_gamma = static_cast<Real>(1.0)
              / std::max(gamma, static_cast<Real>(TINY_NUMBER));
          if (full_resistive && have_electric) {
            b_sq = electric_geometry::ComputeComovingMagneticInvariant(
                g(I11,i), g(I12,i), g(I13,i), g(I22,i), g(I23,i), g(I33,i),
                alpha, gamma, uu1 * inv_gamma, uu2 * inv_gamma,
                uu3 * inv_gamma, e1_diag, e2_diag, e3_diag, bb1, bb2, bb3);
          }
          user_out_var(1,k,j,i) = b_sq / 2.0;
          Real jsq = 0.0;
          if (have_current) {
            jsq = pfield->fdif.jcon_sq_cc(k, j, i);
          }
          user_out_var(2,k,j,i) = jsq;
          const Real eta_loc = have_current
              ? pfield->fdif.etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i)
              : eta_ohm_input;
          user_out_var(3,k,j,i) = eta_loc * jsq;
          if (plasmoid_diag) {
            user_out_var(4,k,j,i) = eta_loc;
            if (have_current) {
              user_out_var(5,k,j,i) = pfield->fdif.jcon_cc(IB1, k, j, i);
              user_out_var(6,k,j,i) = pfield->fdif.jcon_cc(IB2, k, j, i);
              user_out_var(7,k,j,i) = pfield->fdif.jcon_cc(IB3, k, j, i);
            } else {
              user_out_var(5,k,j,i) = 0.0;
              user_out_var(6,k,j,i) = 0.0;
              user_out_var(7,k,j,i) = 0.0;
            }
            if (have_electric) {
              user_out_var(8,k,j,i) = e1_diag;
              user_out_var(9,k,j,i) = e2_diag;
              user_out_var(10,k,j,i) = e3_diag;
            } else {
              user_out_var(8,k,j,i) = 0.0;
              user_out_var(9,k,j,i) = 0.0;
              user_out_var(10,k,j,i) = 0.0;
            }
            if (have_current) {
              user_out_var(11,k,j,i) = pfield->fdif.rhoe_cc(k, j, i);
            } else {
              user_out_var(11,k,j,i) = 0.0;
            }
            const Real rho_diag =
                std::max(phydro->w(IDN,k,j,i), static_cast<Real>(TINY_NUMBER));
            const Real pgas_diag =
                std::max(phydro->w(IPR,k,j,i), static_cast<Real>(TINY_NUMBER));
            Real active_eta_diag = 0.0;
            if (have_current
                && pfield->fdif.eta_ohm_anom
                   > static_cast<Real>(TINY_NUMBER)) {
              // active_eta is the normalized anomalous response. The finite
              // background and any cap remain available separately through
              // eta_ohm and eta_cap_ratio.
              active_eta_diag =
                  (eta_loc - pfield->fdif.eta_ohm)
                  / pfield->fdif.eta_ohm_anom;
            }
            active_eta_diag =
                std::max(static_cast<Real>(0.0), std::min(static_cast<Real>(1.0),
                                                          active_eta_diag));
            // ecc and bcc are E_normal/alpha and B_normal/alpha, hence
            // E_normal.B_normal=alpha^2 gamma_ij ecc^i bcc^j.
            const Real e_dot_b_scale = full_resistive
                ? SQR(alpha) : static_cast<Real>(1.0);
            const Real e_dot_b = e_dot_b_scale * (g(I11,i) * e1_diag * bb1
                + g(I12,i) * (e1_diag * bb2 + e2_diag * bb1)
                + g(I13,i) * (e1_diag * bb3 + e3_diag * bb1)
                + g(I22,i) * e2_diag * bb2
                + g(I23,i) * (e2_diag * bb3 + e3_diag * bb2)
                + g(I33,i) * e3_diag * bb3);
            Real vhat1 = 0.0;
            Real vhat2 = 0.0;
            Real vhat3 = 0.0;
            ProjectSpatialContravariantToLocalOrthonormal(g, i, uu1 * inv_gamma,
                                                          uu2 * inv_gamma,
                                                          uu3 * inv_gamma,
                                                          &vhat1, &vhat2, &vhat3);
            user_out_var(12,k,j,i) = b_sq / rho_diag;
            user_out_var(13,k,j,i) = b_sq / (2.0 * pgas_diag);
            user_out_var(14,k,j,i) = active_eta_diag;
            user_out_var(15,k,j,i) = e_dot_b;
            user_out_var(16,k,j,i) = vhat1;
            user_out_var(17,k,j,i) = vhat2;
            user_out_var(18,k,j,i) = vhat3;
            user_out_var(19,k,j,i) = have_current
                ? pfield->fdif.eta_trigger_alpha_cc(k, j, i) : 0.0;
            user_out_var(20,k,j,i) = have_current
                ? pfield->fdif.eta_trigger_smooth_cc(k, j, i) : 0.0;
            user_out_var(21,k,j,i) = have_current
                ? pfield->fdif.eta_cap_ratio_cc(k, j, i) : 1.0;
          }
          if (charge_audit_diag) {
            const Real evolved_charge = have_charge
                ? pfield->fdif.EvolvedChargeDensity(k, j, i) : 0.0;
            const Real gauss_charge = have_charge
                ? pfield->fdif.DiagnosticGaussChargeDensity(k, j, i) : 0.0;
            user_out_var(charge_audit_offset, k, j, i) = evolved_charge;
            user_out_var(charge_audit_offset + 1, k, j, i) =
                evolved_charge - gauss_charge;
          }
        }
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
// Inflow boundary condition
// Inputs:
//   pmb: pointer to MeshBlock
//   pcoord: pointer to Coordinates
//   is,ie,js,je,ks,ke: indices demarkating active region
// Outputs:
//   prim: primitives set in ghost zones
//   bb: face-centered magnetic field set in ghost zones
// Notes:
//   Density and pressure are copied from last active cell into ghost cells.
//   Velocity is copied in the same way, except any primitive radial velocity (u^1 in the
//       normal observer frame) is made 0 if it is positive. This limiter is more
//       aggressive than acting on u^1 in the coordinate frame, but it is much simpler and
//       it guarantees a valid extrapolated state.
//   Magnetic field in the 2- and 3-directions is copied so as to preserve (exactly using
//       pointwise formulas, approximately in a finite-area sense) flux per unit area. For
//       example, 1-flux per unit area is
//           B^1 \sqrt{-det(g)} / \sqrt{g_{22} g_{33} - g_{23} g_{23}},
//       which is equal to
//           B^1 (g^{01} g^{01} - g^{00} g^{11})^{-1/2}
//       by Cramer's rule.
//   Magnetic field in the 1-direction is set so as to make the finite-volume
//       representation of divergence exactly 0 in each ghost cell.

void InflowBoundary(MeshBlock *pmb, Coordinates *pcoord, AthenaArray<Real> &prim,
    FaceField &bb, Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
    int ngh) {
  // Set hydro variables
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il - ngh; i <= il - 1; ++i) {
        prim(IDN,k,j,i) = prim(IDN,k,j,il);
        prim(IPR,k,j,i) = prim(IPR,k,j,il);
        prim(IVX,k,j,i) = std::min(prim(IVX,k,j,il), static_cast<Real>(0.0));
        prim(IVY,k,j,i) = prim(IVY,k,j,il);
        prim(IVZ,k,j,i) = prim(IVZ,k,j,il);
      }
    }
  }
  if (!MAGNETIC_FIELDS_ENABLED) {
    return;
  }

  // Prepare scratch arrays
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];

  // Set B^2
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju + 1; ++j) {
      pcoord->Face2Metric(k, j, il - ngh, il, g, gi);
      Real factor_active = 1.0 / std::sqrt(SQR(gi(I02,il)) - gi(I00,il) * gi(I22,il));
      for (int i = il - ngh; i <= il - 1; ++i) {
        Real factor_ghost = 1.0 / std::sqrt(SQR(gi(I02,i)) - gi(I00,i) * gi(I22,i));
        bb.x2f(k,j,i) = bb.x2f(k,j,il) * factor_active / factor_ghost;
      }
    }
  }

  // Set B^3
  for (int k = kl; k <= ku + 1; ++k) {
    for (int j = jl; j <= ju; ++j) {
      pcoord->Face3Metric(k, j, il - ngh, il, g, gi);
      Real factor_active = 1.0 / std::sqrt(SQR(gi(I03,il)) - gi(I00,il) * gi(I33,il));
      for (int i = il - ngh; i <= il - 1; ++i) {
        Real factor_ghost = 1.0 / std::sqrt(SQR(gi(I03,i)) - gi(I00,i) * gi(I33,i));
        bb.x3f(k,j,i) = bb.x3f(k,j,il) * factor_active / factor_ghost;
      }
    }
  }

  // Set B^1
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il - 1; i >= il - ngh; --i) {
        bb.x1f(k,j,i) = (pcoord->GetFace1Area(k,j,i+1) * bb.x1f(k,j,i+1)
            - pcoord->GetFace2Area(k,j,i) * bb.x2f(k,j,i)
            + pcoord->GetFace2Area(k,j+1,i) * bb.x2f(k,j+1,i)
            - pcoord->GetFace3Area(k,j,i) * bb.x3f(k,j,i)
            + pcoord->GetFace3Area(k+1,j,i) * bb.x3f(k+1,j,i))
            / pcoord->GetFace1Area(k,j,i);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
// Outflow boundary condition
// Inputs:
//   pmb: pointer to MeshBlock
//   pcoord: pointer to Coordinates
//   is,ie,js,je,ks,ke: indices demarkating active region
// Outputs:
//   prim: primitives set in ghost zones
//   bb: face-centered magnetic field set in ghost zones
// Notes:
//   Density and pressure are copied from last active cell into ghost cells.
//   Velocity is copied in the same way, except any primitive radial velocity (u^1 in the
//       normal observer frame) is made 0 if it is negative. This limiter is more
//       aggressive than acting on u^1 in the coordinate frame, but it is much simpler and
//       it guarantees a valid extrapolated state.
//   Magnetic field in the 2- and 3-directions is copied so as to preserve (exactly using
//       pointwise formulas, approximately in a finite-area sense) flux per unit area. For
//       example, 1-flux per unit area is
//           B^1 \sqrt{-det(g)} / \sqrt{g_{22} g_{33} - g_{23} g_{23}},
//       which is equal to
//           B^1 (g^{01} g^{01} - g^{00} g^{11})^{-1/2}
//       by Cramer's rule.
//   Magnetic field in the 1-direction is set so as to make the finite-volume
//       representation of divergence exactly 0 in each ghost cell.
//   If sweep_eta is nonzero, a time-dependent A_phi contribution is added to
//       the outer face-centered field before the B^1 ghost recursion.

void OutflowBoundary(MeshBlock *pmb, Coordinates *pcoord, AthenaArray<Real> &prim,
    FaceField &bb, Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
    int ngh) {
  // Set hydro variables
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = iu + 1; i <= iu + ngh; ++i) {
        prim(IDN,k,j,i) = prim(IDN,k,j,iu);
        prim(IPR,k,j,i) = prim(IPR,k,j,iu);
        prim(IVX,k,j,i) = std::max(prim(IVX,k,j,iu), static_cast<Real>(0.0));
        prim(IVY,k,j,i) = prim(IVY,k,j,iu);
        prim(IVZ,k,j,i) = prim(IVZ,k,j,iu);
      }
    }
  }
  if (!MAGNETIC_FIELDS_ENABLED) {
    return;
  }

  // Prepare scratch arrays
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];

  // Set B^2
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju + 1; ++j) {
      pcoord->Face2Metric(k, j, iu, iu + ngh, g, gi);
      Real factor_active = 1.0 / std::sqrt(SQR(gi(I02,iu)) - gi(I00,iu) * gi(I22,iu));
      for (int i = iu + 1; i <= iu + ngh; ++i) {
        Real factor_ghost = 1.0 / std::sqrt(SQR(gi(I02,i)) - gi(I00,i) * gi(I22,i));
        bb.x2f(k,j,i) = bb.x2f(k,j,iu) * factor_active / factor_ghost;
      }
    }
  }

  // Set B^3
  for (int k = kl; k <= ku + 1; ++k) {
    for (int j = jl; j <= ju; ++j) {
      pcoord->Face3Metric(k, j, iu, iu + ngh, g, gi);
      Real factor_active = 1.0 / std::sqrt(SQR(gi(I03,iu)) - gi(I00,iu) * gi(I33,iu));
      for (int i = iu + 1; i <= iu + ngh; ++i) {
        Real factor_ghost = 1.0 / std::sqrt(SQR(gi(I03,i)) - gi(I00,i) * gi(I33,i));
        bb.x3f(k,j,i) = bb.x3f(k,j,iu) * factor_active / factor_ghost;
      }
    }
  }

  ApplySweepOuterX1(pmb, pcoord, bb, time, iu, jl, ju, kl, ku, ngh);

  // Set B^1
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = iu + 2; i <= iu + ngh + 1; ++i) {
        bb.x1f(k,j,i) = (pcoord->GetFace1Area(k,j,i-1) * bb.x1f(k,j,i-1)
            + pcoord->GetFace2Area(k,j,i-1) * bb.x2f(k,j,i-1)
            - pcoord->GetFace2Area(k,j+1,i-1) * bb.x2f(k,j+1,i-1)
            + pcoord->GetFace3Area(k,j,i-1) * bb.x3f(k,j,i-1)
            - pcoord->GetFace3Area(k+1,j,i-1) * bb.x3f(k+1,j,i-1))
            / pcoord->GetFace1Area(k,j,i);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
// Theta-spacing function
// Inputs:
//   x2: internal theta-like coordinate, scaled from 0 to 1
//   rs: region size struct
// Outputs:
//   returned value: corresponding theta-value
// Notes:
//   Implements remapping from Gammie, McKinney, & Toth 2003, ApJ 589 444.

Real ThetaGrid(Real x2, RegionSize rs) {
  return PI * x2 + (1.0 - h_grid) / 2.0 * std::sin(2.0*PI * x2);
}

//----------------------------------------------------------------------------------------
// History extraction
// Inputs:
//   pmb: pointer to MeshBlock
//   iout: index of history output
// Outputs:
//   returned value: block sum of corresponding variable

Real HistorySum(MeshBlock *pmb, int iout) {
  return pmb->ruser_meshblock_data[4](iout/4,iout%4);
}

Real HistoryAGNHeating(MeshBlock *pmb, int iout) {
  if (iout == agn_history_offset) return pmb->pmy_mesh->ncycle;
  FieldDiffusion &diffusion = pmb->pfield->fdif;
  // The ideal prescription rebuilds eta and J_cond in every diffusion call;
  // the sample is the closure of the last stage of the step.
  if (!diffusion.IdealOhmicPrescriptionEnabled()
      && !(diffusion.CovariantRestartFlags()
           & FieldDiffusion::kRestartStageCurrentValid)) {
    std::stringstream message;
    message << "AGN heating history requires an accepted native stage-current cache.\n";
    ATHENA_ERROR(message);
  }
  const int local = iout - agn_history_offset - 1;
  const int quantity = local % 3;
  const int region = (local / 3) % 4;
  const int zone = local / 12;
  AthenaArray<Real> &g = pmb->ruser_meshblock_data[0];
  AthenaArray<Real> &gi = pmb->ruser_meshblock_data[1];
  Coordinates *coordinates = pmb->pcoord;
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real latitude = std::abs(coordinates->x2v(j) - 0.5 * PI);
      if ((region == 1 && latitude >= 0.35)
          || (region == 2 && (latitude < 0.35 || latitude >= 0.8))
          || (region == 3 && latitude < 0.8)) continue;
      coordinates->CellMetric(k, j, pmb->is, pmb->ie, g, gi);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real radius = coordinates->x1v(i);
        if (radius < agn_history_edges[zone]
            || radius >= agn_history_edges[zone+1]) continue;
        const Real lapse = std::sqrt(-1.0 / gi(I00, i));
        const Real volume = coordinates->GetCellVolume(k, j, i);
        const Real heat = diffusion.etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i)
            * diffusion.jcon_sq_cc(k, j, i);
        if (!std::isfinite(heat) || heat < 0.0 || !std::isfinite(lapse)
            || lapse <= 0.0 || !std::isfinite(volume) || volume <= 0.0) {
          std::stringstream message;
          message << "Nonphysical accepted state in AGN heating history.\n";
          ATHENA_ERROR(message);
        }
        // CellVolume integrates sqrt(-g); q4 is scalar rest-frame heating per dt,
        // while qp uses the normal-slice proper volume. Neither is Killing power.
        sum += quantity == 2 ? volume / lapse
            : heat * volume / (quantity == 0 ? lapse : 1.0);
      }
    }
  }
  return sum;
}

Real HistoryMIn(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->ruser_meshblock_data[4](0,4);
}

Real HistoryDivBMaxNorm(MeshBlock *pmb, int iout) {
  (void)iout;
  return BlockDivBMaxNorm(pmb);
}

Real HistoryInnerX1HotCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_inner_x1_neighbor_trigger_count;
}

Real HistoryInnerX1HotLooseCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_inner_x1_neighbor_loose_count;
}

Real HistoryInnerX1HotMaxRatio(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_inner_x1_neighbor_max_ratio;
}

Real HistoryElectricResidualSum(MeshBlock *pmb, int iout) {
  (void)iout;
  Real res_sum = 0.0, res_max = 0.0, active_count = 0.0;
  Real relax_max = 0.0, relax_min = 1.0;
  BlockElectricResidualDiagnostics(pmb, &res_sum, &res_max, &active_count,
                                   &relax_max, &relax_min);
  return res_sum;
}

Real HistoryElectricResidualMax(MeshBlock *pmb, int iout) {
  (void)iout;
  Real res_sum = 0.0, res_max = 0.0, active_count = 0.0;
  Real relax_max = 0.0, relax_min = 1.0;
  BlockElectricResidualDiagnostics(pmb, &res_sum, &res_max, &active_count,
                                   &relax_max, &relax_min);
  return res_max;
}

Real HistoryElectricResidualAbsMax(MeshBlock *pmb, int iout) {
  (void)iout;
  Real abs_max = 0.0, res_energy = 0.0, b_energy = 0.0;
  BlockElectricResidualEnergyDiagnostics(pmb, &abs_max, &res_energy, &b_energy);
  return abs_max;
}

Real HistoryElectricResidualEnergy(MeshBlock *pmb, int iout) {
  (void)iout;
  Real abs_max = 0.0, res_energy = 0.0, b_energy = 0.0;
  BlockElectricResidualEnergyDiagnostics(pmb, &abs_max, &res_energy, &b_energy);
  return res_energy;
}

Real HistoryMagneticEnergyNorm(MeshBlock *pmb, int iout) {
  (void)iout;
  Real abs_max = 0.0, res_energy = 0.0, b_energy = 0.0;
  BlockElectricResidualEnergyDiagnostics(pmb, &abs_max, &res_energy, &b_energy);
  return b_energy;
}

Real HistoryElectricActiveCount(MeshBlock *pmb, int iout) {
  (void)iout;
  Real res_sum = 0.0, res_max = 0.0, active_count = 0.0;
  Real relax_max = 0.0, relax_min = 1.0;
  BlockElectricResidualDiagnostics(pmb, &res_sum, &res_max, &active_count,
                                   &relax_max, &relax_min);
  return active_count;
}

Real HistoryElectricRelaxMax(MeshBlock *pmb, int iout) {
  (void)iout;
  Real res_sum = 0.0, res_max = 0.0, active_count = 0.0;
  Real relax_max = 0.0, relax_min = 1.0;
  BlockElectricResidualDiagnostics(pmb, &res_sum, &res_max, &active_count,
                                   &relax_max, &relax_min);
  return relax_max;
}

Real HistoryElectricRelaxMin(MeshBlock *pmb, int iout) {
  (void)iout;
  Real res_sum = 0.0, res_max = 0.0, active_count = 0.0;
  Real relax_max = 0.0, relax_min = 1.0;
  BlockElectricResidualDiagnostics(pmb, &res_sum, &res_max, &active_count,
                                   &relax_max, &relax_min);
  return relax_min;
}

Real HistoryRecoveryTargetCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_target_count;
}

Real HistoryRecoveryIdealCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_ideal_count;
}

Real HistoryRecoveryNonconvergedCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_nonconverged_count;
}

Real HistoryRecoveryFailureCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_failure_count;
}

Real HistoryRecoveryAdmissibilityCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_count;
}

Real HistoryRecoveryAdmissibilityCellCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_cell_count;
}

Real HistoryRecoveryAdmissibilityMaterialCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_material_count;
}

Real HistoryRecoveryAdmissibilityEulerianEnergy(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_eulerian_energy_sum;
}

Real HistoryRecoveryAdmissibilityRelativeMax(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_relative_max;
}

Real HistoryRecoveryAdmissibilityFloorRatioMax(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_recovery_admissibility_floor_ratio_max;
}

Real HistoryIMEXCouplingIterationsMax(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_imex_coupling_iterations_max;
}

Real HistoryIMEXCouplingQuasiNewtonCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_imex_coupling_quasinewton_count;
}

Real HistoryIMEXCouplingStepRatioMax(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_imex_coupling_step_ratio_max;
}

Real HistoryIMEXCouplingRejectionCount(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_imex_coupling_rejection_count;
}

Real HistoryIMEXCouplingResidualMax(MeshBlock *pmb, int iout) {
  (void)iout;
  return pmb->pfield->fdif.diag_imex_coupling_residual_max;
}

Real HistoryChargeTotal(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  Real charge = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        charge += pmb->pfield->fdif.rhoe_evolved_(0,k,j,i) * dcoord;
      }
    }
  }
  return charge;
}

Real HistoryChargeL1(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  Real charge_l1 = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        charge_l1 += std::abs(
            pmb->pfield->fdif.rhoe_evolved_(0, k, j, i)) * dcoord;
      }
    }
  }
  return charge_l1;
}

namespace {

bool ChargeGaussStencilUsesPhysicalGhost(const BoundaryFlag flag) {
  return flag != BoundaryFlag::block && flag != BoundaryFlag::periodic
      && flag != BoundaryFlag::shear_periodic;
}

bool IsChargeGaussBulkCell(const MeshBlock *pmb, const int k, const int j,
                           const int i) {
  if (i == pmb->is && ChargeGaussStencilUsesPhysicalGhost(
          pmb->pbval->block_bcs[BoundaryFace::inner_x1])) return false;
  if (i == pmb->ie && ChargeGaussStencilUsesPhysicalGhost(
          pmb->pbval->block_bcs[BoundaryFace::outer_x1])) return false;
  if (pmb->block_size.nx2 > 1) {
    if (j == pmb->js && ChargeGaussStencilUsesPhysicalGhost(
            pmb->pbval->block_bcs[BoundaryFace::inner_x2])) return false;
    if (j == pmb->je && ChargeGaussStencilUsesPhysicalGhost(
            pmb->pbval->block_bcs[BoundaryFace::outer_x2])) return false;
  }
  if (pmb->block_size.nx3 > 1) {
    if (k == pmb->ks && ChargeGaussStencilUsesPhysicalGhost(
            pmb->pbval->block_bcs[BoundaryFace::inner_x3])) return false;
    if (k == pmb->ke && ChargeGaussStencilUsesPhysicalGhost(
            pmb->pbval->block_bcs[BoundaryFace::outer_x3])) return false;
  }
  return true;
}

} // namespace

Real HistoryChargeGaussTargetL1(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  pmb->pfield->fdif.RefreshGaussDiagnostic();
  Real target_l1 = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        target_l1 += std::abs(
            pmb->pfield->fdif.DiagnosticDensitizedGaussCharge(k, j, i)) * dcoord;
      }
    }
  }
  return target_l1;
}

Real HistoryChargeGaussL1(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  pmb->pfield->fdif.RefreshGaussDiagnostic();
  Real error = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        const Real gauss_dens =
            pmb->pfield->fdif.DiagnosticDensitizedGaussCharge(k,j,i);
        error += std::abs(pmb->pfield->fdif.rhoe_evolved_(0,k,j,i)
                        - gauss_dens) * dcoord;
      }
    }
  }
  return error;
}

Real HistoryChargeGaussMax(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  pmb->pfield->fdif.RefreshGaussDiagnostic();
  Real error = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        error = std::max(error,
            std::abs(pmb->pfield->fdif.EvolvedChargeDensity(k,j,i)
                   - pmb->pfield->fdif.DiagnosticGaussChargeDensity(k,j,i)));
      }
    }
  }
  return error;
}

Real HistoryChargeGaussBulkTargetL1(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  pmb->pfield->fdif.RefreshGaussDiagnostic();
  Real target_l1 = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        if (!IsChargeGaussBulkCell(pmb, k, j, i)) continue;
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        target_l1 += std::abs(
            pmb->pfield->fdif.DiagnosticDensitizedGaussCharge(k, j, i)) * dcoord;
      }
    }
  }
  return target_l1;
}

Real HistoryChargeGaussBulkL1(MeshBlock *pmb, int iout) {
  (void)iout;
  if (!pmb->pfield->fdif.HasChargeState()) return 0.0;
  pmb->pfield->fdif.RefreshGaussDiagnostic();
  Real error = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    const Real dx3 = pmb->pcoord->dx3f(k);
    for (int j = pmb->js; j <= pmb->je; ++j) {
      const Real dx2 = pmb->pcoord->dx2f(j);
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        if (!IsChargeGaussBulkCell(pmb, k, j, i)) continue;
        const Real dcoord = pmb->pcoord->dx1f(i) * dx2 * dx3;
        const Real gauss_dens =
            pmb->pfield->fdif.DiagnosticDensitizedGaussCharge(k, j, i);
        error += std::abs(pmb->pfield->fdif.rhoe_evolved_(0, k, j, i)
                        - gauss_dens) * dcoord;
      }
    }
  }
  return error;
}

//----------------------------------------------------------------------------------------
// Function for returning corresponding spherical Kerr-Schild coordinates of point
// Inputs:
//   x1,x2,x3: global coordinates to be converted
// Outputs:
//   p_r,p_th,p_ph: variables pointed to set to Kerr-Schild coordinates
// Notes:
//   Conversion is trivial in all currently implemented coordinate systems.

namespace {
void GetKerrSchildCoordinates(Real x1, Real x2, Real x3, Real *p_r, Real *p_th,
    Real *p_ph) {
  if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
    *p_r = x1;
    *p_th = x2;
    *p_ph = x3;
  } else {
    *p_r = NAN;
    *p_th = NAN;
    *p_ph = NAN;
  }
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for returning corresponding Boyer-Lindquist coordinates of point
// Inputs:
//   x1,x2,x3: global coordinates to be converted
// Outputs:
//   p_r,p_th,p_ph: variables pointed to set to Boyer-Lindquist coordinates
// Notes:
//   Conversion is trivial in all currently implemented coordinate systems.

namespace {
void GetBoyerLindquistCoordinates(Real x1, Real x2, Real x3, Real *p_r, Real *p_th,
    Real *p_ph) {
  if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
    *p_r = x1;
    *p_th = x2;
    *p_ph = x3;
  } else {
    *p_r = NAN;
    *p_th = NAN;
    *p_ph = NAN;
  }
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for transforming vector from Boyer-Lindquist to desired coordinates
// Inputs:
//   ar_bl,ar_bl,ath_bl,aph_bl: contravariant components in Boyer-Lindquist coordinates
//   x1,x2,x3: preferred coordinates of point
// Outputs:
//   p_a0,p_a1,p_a2,p_a3: contravariant components pointed to set in desired coordinates

namespace {
void TransformContravariantFromBoyerLindquist(Real at_bl, Real ar_bl, Real ath_bl,
    Real aph_bl, Real x1, Real x2, Real x3, Real *p_a0, Real *p_a1, Real *p_a2,
    Real *p_a3) {
  if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
    Real delta = SQR(x1) - 2.0 * m * x1 + SQR(a);
    *p_a0 = at_bl + 2.0 * m * x1 / delta * ar_bl;
    *p_a1 = ar_bl;
    *p_a2 = ath_bl;
    *p_a3 = aph_bl + a / delta * ar_bl;
  } else {
    *p_a0 = NAN;
    *p_a1 = NAN;
    *p_a2 = NAN;
    *p_a3 = NAN;
  }
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for transforming covector from Kerr-Schild to desired coordinates
// Inputs:
//   a_r,a_th,a_ph: covariant components in Kerr-Schild coordinates
//   x1,x2,x3: preferred coordinates of point
// Outputs:
//   p_a_1,p_a_2,p_a_3: covariant components pointed to set in desired coordinates
// Notes:
//   Ignores time components. This is only valid if dt/dx^i = 0.

namespace {
void TransformCovariantFromKerrSchild(Real a_r, Real a_th, Real a_ph, Real x1, Real x2,
    Real x3, Real *p_a_1, Real *p_a_2, Real *p_a_3) {
  if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
    // Real delta = SQR(x1) - 2.0 * m * x1 + SQR(a);
    *p_a_1 = a_r;
    *p_a_2 = a_th;
    *p_a_3 = a_ph;
  } else {
    *p_a_1 = NAN;
    *p_a_2 = NAN;
    *p_a_3 = NAN;
  }
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating angular momentum variable l
// Inputs:
//   r: desired radius of pressure maximum
// Outputs:
//   returned value: l = u^t u_\phi such that pressure maximum occurs at r_peak
// Notes:
//   Beware many different definitions of l abound; this is *not* -u_phi/u_t.
//   Harm has a similar function: lfish_calc() in init.c
//     Harm's function assumes M = 1 and that corotation is desired.
//     It is equivalent to this, though seeing this requires much manipulation.
//   Implements (3.8) from Fishbone & Moncrief 1976, ApJ 207 962.
//   Allows for retrograde torus.
//   See CalculateRPeakFromL().

namespace {
Real CalculateLFromRPeak(Real r) {
  Real num, denom;
  if (prograde) {
    num = SQR(SQR(r)) + SQR(a * r) - 2.0 * m * SQR(a) * r
        - a * (SQR(r) - SQR(a)) * std::sqrt(m * r);
    denom = SQR(r) - 3.0 * m * r + 2.0 * a * std::sqrt(m * r);
  } else {
    num = -SQR(SQR(r)) - SQR(a * r) + 2.0 * m * SQR(a) * r
        - a * (SQR(r) - SQR(a)) * std::sqrt(m * r);
    denom = SQR(r) - 3.0 * m * r - 2.0 * a * std::sqrt(m * r);
  }
  return 1.0 / r * std::sqrt(m / r) * num / denom;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating pressure maximum radius r_peak
// Inputs:
//   l_target: desired u^t u_\phi
// Outputs:
//   returned value: location of pressure maximum given l_target
// Notes:
//   Beware many different definitions of l abound; this is *not* -u_phi/u_t.
//   Uses (3.8) from Fishbone & Moncrief 1976, ApJ 207 962.
//   Allows for retrograde torus.
//   Uses bisection to find r such that formula for l agrees with given value.
//   Proceeds until either absolute tolerance is met.
//   Returns best value after max_iterations reached if tolerances not met.
//   Returns NAN in case of failure (e.g. root not bracketed).
//   See CalculateLFromRPeak().

namespace {
Real CalculateRPeakFromL(Real l_target) {
  // Parameters
  const Real tol_r = 1.0e-10;      // absolute tolerance on abscissa r_peak
  const Real tol_l = 1.0e-10;      // absolute tolerance on ordinate l
  const int max_iterations = 100;  // maximum number of iterations before best res

  // Prepare initial values
  Real r_a = r_edge;
  Real r_b = r_peak_max;
  Real r_c = 0.5 * (r_a + r_b);
  Real l_a = CalculateLFromRPeak(r_a);
  Real l_b = CalculateLFromRPeak(r_b);
  Real l_c = CalculateLFromRPeak(r_c);
  if (!((l_a < l_target && l_b > l_target) || (l_a > l_target && l_b < l_target))) {
    return NAN;
  }

  // Find root
  for (int n = 0; n < max_iterations; ++n) {
    if (std::abs(r_b - r_a) <= 2.0 * tol_r || std::abs(l_c - l_target) <= tol_l) {
      break;
    }
    if ((l_a < l_target && l_c < l_target) || (l_a > l_target && l_c > l_target)) {
      r_a = r_c;
      l_a = l_c;
    } else {
      r_b = r_c;
      //l_b = l_c;
    }
    r_c = 0.5 * (r_a + r_b);
    l_c = CalculateLFromRPeak(r_c);
  }
  return r_c;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for helping to calculate enthalpy
// Inputs:
//   r: radial Boyer-Lindquist coordinate
//   sth: sine of polar Boyer-Lindquist coordinate
// Outputs:
//   returned value: log(h)
// Notes:
//   Enthalpy defined here as h = p_gas/rho.
//   References Fishbone & Moncrief 1976, ApJ 207 962 (FM).
//   Implements first half of (FM 3.6).

namespace {
Real LogHAux(Real r, Real sth) {
  Real sth2 = SQR(sth);
  Real cth2 = 1.0 - sth2;
  Real delta = SQR(r) - 2.0 * m * r + SQR(a);                // \Delta
  Real sigma = SQR(r) + SQR(a) * cth2;                       // \Sigma
  Real aa = SQR(SQR(r) + SQR(a)) - delta * SQR(a) * sth2;    // A
  Real exp_2nu = sigma * delta / aa;                         // exp(2\nu) (FM 3.5)
  Real exp_2psi = aa / sigma * sth2;                         // exp(2\psi) (FM 3.5)
  Real exp_neg2chi = exp_2nu / exp_2psi;                     // exp(-2\chi) (cf. FM 2.15)
  Real omega = 2.0 * m * a * r / aa;                         // \omega (FM 3.5)
  Real var_a = std::sqrt(1.0 + 4.0 * SQR(l) * exp_neg2chi);
  Real var_b = 0.5 * std::log((1.0 + var_a)
                              / (sigma * delta / aa));
  Real var_c = -0.5 * var_a;
  Real var_d = -l * omega;
  return var_b + var_c + var_d;                              // (FM 3.4)
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for computing 4-velocity components at a given position inside untilted torus
// Inputs:
//   r: radial Boyer-Lindquist coordinate
//   sth: sine of polar Boyer-Lindquist coordinate
// Outputs:
//   p_ut: Boyer-Lindquist u^t set
//   p_uph: Boyer-Lindquist u^\phi set
// Notes:
//   The formula for u^3 as a function of u_{(\phi)} is tedious to derive, but this
//       matches the formula used in Harm (init.c).

namespace {
void CalculateVelocityInTorus(Real r, Real sth, Real *p_ut, Real *p_uph) {
  Real sth2 = SQR(sth);
  Real cth2 = 1.0 - sth2;
  Real delta = SQR(r) - 2.0 * m * r + SQR(a);                // \Delta
  Real sigma = SQR(r) + SQR(a) * cth2;                       // \Sigma
  Real aa = SQR(SQR(r) + SQR(a)) - delta * SQR(a) * sth2;    // A
  Real exp_2nu = sigma * delta / aa;                         // exp(2\nu) (FM 3.5)
  Real exp_2psi = aa / sigma * sth2;                         // exp(2\psi) (FM 3.5)
  Real exp_neg2chi = exp_2nu / exp_2psi;                     // exp(-2\chi) (cf. FM 2.15)
  Real u_phi_proj_a = 1.0 + 4.0 * SQR(l) * exp_neg2chi;
  Real u_phi_proj_b = -1.0 + std::sqrt(u_phi_proj_a);
  Real u_phi_proj = std::sqrt(0.5 * u_phi_proj_b);           // (FM 3.3)
  u_phi_proj *= prograde ? 1.0 : -1.0;
  Real u3_a =
      (1.0 + SQR(u_phi_proj)) / (aa * sigma * delta);
  Real u3_b = 2.0 * m * a * r * std::sqrt(u3_a);
  Real u3_c = std::sqrt(sigma / aa) / sth;
  Real u3 = u3_b + u3_c * u_phi_proj;
  Real g_00 = -(1.0 - 2.0 * m * r / sigma);
  Real g_03 = -2.0 * m * a * r / sigma * sth2;
  Real g_33 = (sigma + (1.0 + 2.0 * m * r / sigma) * SQR(a)
               * sth2) * sth2;
  Real u0_a = (SQR(g_03) - g_00 * g_33) * SQR(u3);
  Real u0_b = std::sqrt(u0_a - g_00);
  Real u0 = -1.0 / g_00 * (g_03 * u3 + u0_b);
  *p_ut = u0;
  *p_uph = u3;
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for computing 4-velocity components at a given position inside tilted torus
// Inputs:
//   r: radial Boyer-Lindquist coordinate
//   th,ph: polar and azimuthal Boyer-Lindquist coordinates aligned with black hole
// Outputs:
//   p_ut,p_ur,p_uth,p_uph: u^\mu set (Boyer-Lindquist coordinates)
// Notes:
//   First finds corresponding location in untilted torus.
//   Next calculates velocity at that point in untilted case.
//   Finally transforms that velocity into coordinates in which torus is tilted.

namespace {
void CalculateVelocityInTiltedTorus(Real r, Real th, Real ph, Real *p_ut, Real *p_ur,
    Real *p_uth, Real *p_uph) {
  // Calculate corresponding location
  Real sth = std::sin(th);
  Real cth = std::cos(th);
  Real sph = std::sin(ph);
  Real cph = std::cos(ph);
  Real sth_t, cth_t, ph_t;
  if (tilt == 0.0) {
    sth_t = std::abs(sth);
    cth_t = cth;
    ph_t = (sth < 0.0) ? ph - PI : ph;
  } else {
    Real x = sth * cph;
    Real y = sth * sph;
    Real z = cth;
    Real x_t = cos_tilt * x - sin_tilt * z;
    Real y_t = y;
    Real z_t = sin_tilt * x + cos_tilt * z;
    sth_t = std::hypot(x_t, y_t);
    cth_t = z_t;
    ph_t = std::atan2(y_t, x_t);
  }
  Real sph_t = std::sin(ph_t);
  Real cph_t = std::cos(ph_t);

  // Calculate untilted velocity
  Real u0_t, u3_t;
  CalculateVelocityInTorus(r, sth_t, &u0_t, &u3_t);
  Real u1_t = 0.0;
  Real u2_t = 0.0;

  // Account for tilt
  *p_ut = u0_t;
  *p_ur = u1_t;
  if (tilt == 0.0) {
    *p_uth = u2_t;
    *p_uph = u3_t;
  } else {
    Real dth_dth_t = (cos_tilt * sth_t + sin_tilt * cth_t * cph_t) / sth;
    Real dth_dph_t = -sin_tilt * sth_t * sph_t / sth;
    Real dph_dth_t = sin_tilt * sph_t / SQR(sth);
    Real dph_dph_t = sth_t / SQR(sth) * (cos_tilt * sth_t + sin_tilt * cth_t * cph_t);
    *p_uth = dth_dth_t * u2_t + dth_dph_t * u3_t;
    *p_uph = dph_dth_t * u2_t + dph_dph_t * u3_t;
  }
  if (sth < 0.0) {
    *p_uth *= -1.0;
    *p_uph *= -1.0;
  }
  return;
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating integrated 1-component of vector potential
// Inputs:
//   x1_m,x1_p: x^1 limits of integration
//   x2: x^2
//   x3: x^3
// Outputs:
//   returned value: integrated value
// Notes:
//   Evaluates \int A_1 dx^1.

namespace {
Real IntegratedA1(Real x1_m, Real x1_p, Real x2, Real x3) {
  // Multiple loops and density isocontour configurations
  if (field_config == MagneticFieldConfigs::density
      || field_config == MagneticFieldConfigs::loops) {
    // Closed form in spherical Kerr-Schild coordinates
    if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
      return 0.0;

    // General form for other coordinate systems
    } else {
      Real a_1_sum = 0.0;
      for (int n = 0; n < pot_samples; ++n) {
        Real x1 = x1_m
            + static_cast<Real>(n) / static_cast<Real>(pot_samples - 1) * (x1_p - x1_m);
        Real a_1, a_2, a_3;
        VectorPotential(x1, x2, x3, &a_1, &a_2, &a_3);
        a_1_sum += (n == 0 || n == pot_samples - 1) ? 0.5 * a_1 : a_1;
      }
      return a_1_sum * (x1_p - x1_m) / (pot_samples - 1);
    }

  // Unknown configuration
  } else {
    return NAN;
  }
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating integrated 2-component of vector potential
// Inputs:
//   x1: x^1
//   x2_m,x2_p: x^2 limits of integration
//   x3: x^3
// Outputs:
//   returned value: integrated value
// Notes:
//   Evaluates \int A_2 dx^2.

namespace {
Real IntegratedA2(Real x1, Real x2_m, Real x2_p, Real x3) {
  // Multiple loops and density isocontour configurations
  if (field_config == MagneticFieldConfigs::density
      || field_config == MagneticFieldConfigs::loops) {
    // Closed form for untilted disk in spherical Kerr-Schild coordinates
    if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0 && tilt == 0.0) {
      return 0.0;

    // General form for tilted disk or other coordinate systems
    } else {
      Real a_2_sum = 0.0;
      for (int n = 0; n < pot_samples; ++n) {
        Real x2 = x2_m
            + static_cast<Real>(n) / static_cast<Real>(pot_samples - 1) * (x2_p - x2_m);
        Real a_1, a_2, a_3;
        VectorPotential(x1, x2, x3, &a_1, &a_2, &a_3);
        a_2_sum += (n == 0 || n == pot_samples - 1) ? 0.5 * a_2 : a_2;
      }
      return a_2_sum * (x2_p - x2_m) / (pot_samples - 1);
    }

  // Unknown configuration
  } else {
    return NAN;
  }
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating integrated 3-component of vector potential
// Inputs:
//   x1: x^1
//   x2: x^2
//   x3_m,x3_p: x^3 limits of integration
// Outputs:
//   returned value: integrated value
// Notes:
//   Evaluates \int A_3 dx^3.

namespace {
Real IntegratedA3(Real x1, Real x2, Real x3_m, Real x3_p) {
  // Multiple loops and density isocontour configurations
  if (field_config == MagneticFieldConfigs::density
      || field_config == MagneticFieldConfigs::loops) {
    // Closed form for untilted disk in spherical Kerr-Schild coordinates
    if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0 && tilt == 0.0) {
      Real a_r, a_th, a_ph;
      VectorPotential(x1, x2, 0.5 * (x3_m + x3_p), &a_r, &a_th, &a_ph);
      return a_ph * (x3_p - x3_m);

    // General form for tilted disk or other coordinate systems
    } else {
      Real a_3_sum = 0.0;
      for (int n = 0; n < pot_samples; ++n) {
        Real x3 = x3_m
            + static_cast<Real>(n) / static_cast<Real>(pot_samples - 1) * (x3_p - x3_m);
        Real a_1, a_2, a_3;
        VectorPotential(x1, x2, x3, &a_1, &a_2, &a_3);
        a_3_sum += (n == 0 || n == pot_samples - 1) ? 0.5 * a_3 : a_3;
      }
      return a_3_sum * (x3_p - x3_m) / (pot_samples - 1);
    }

  // Unknown configuration
  } else {
    return NAN;
  }
}
} // namespace

//----------------------------------------------------------------------------------------
// Function for calculating covariant spatial components of vector potential
// Inputs:
//   x1,x2,x3: x^1, x^2, x^3
// Outputs:
//   p_a_1,p_a_2,p_a_3: values of A_1, A_2, and A_3 set
// Notes:
//   References Fishbone & Moncrief 1976, ApJ 207 962 (FM).
//   field_config == density: In Kerr-Schild coordinates aligned with the torus:
//     A_r = 0,
//     A_{\theta'} = 0,
//     A_{\phi'} = pot_amp * \max(\rho - pot_rho_cutoff, 0)^pot_rho_pow * r^pot_r_pow.
//   field_config == loops: In Kerr-Schild coordinates aligned with the torus:
//     A_r = 0,
//     A_{\theta'} = 0,
//     A_{\phi'} = pot_amp * \max(p_{gas} - pot_pgas_cutoff, 0)^pot_pgas_pow * r^2
//         * \sin(\theta') * \sin(\pi * pot_r_num * L(r; pot_r_min, pot_r_max))
//         * \sin(\pi * pot_theta_num * L(\theta'; pot_theta_min, \pi - pot_theta_min)),
//     L(x; x_{min}, x_{max}) = \min(\max((x - x_{\min}) / (x_{\max} - x_{min}), 0), 1).

namespace {
void VectorPotential(Real x1, Real x2, Real x3, Real *p_a_1, Real *p_a_2, Real *p_a_3) {
  // Calculate spherical Kerr-Schild coordinates of cell
  Real r, th, ph;
  GetKerrSchildCoordinates(x1, x2, x3, &r, &th, &ph);
  Real sth = std::sin(th);
  Real cth = std::cos(th);
  Real sph = std::sin(ph);
  Real cph = std::cos(ph);

  // Calculate Boyer-Lindquist coordinates of cell
  Real r_bl, th_bl, ph_bl;
  GetBoyerLindquistCoordinates(x1, x2, x3, &r_bl, &th_bl, &ph_bl);
  Real sth_bl = std::sin(th_bl);
  Real cth_bl = std::cos(th_bl);
  Real sph_bl = std::sin(ph_bl);
  Real cph_bl = std::cos(ph_bl);

  // Account for tilt
  Real th_t, sth_t, sth_bl_t;
  if (tilt == 0.0) {
    th_t = th;
    sth_t = std::abs(sth);
    sth_bl_t = std::abs(sth_bl);
  } else {
    Real x = sth * cph;
    Real y = sth * sph;
    Real z = cth;
    Real x_t = cos_tilt * x - sin_tilt * z;
    Real y_t = y;
    Real z_t = sin_tilt * x + cos_tilt * z;
    th_t = std::acos(z_t);
    sth_t = std::hypot(x_t, y_t);
    Real x_bl = sth_bl * cph_bl;
    Real y_bl = sth_bl * sph_bl;
    Real z_bl = cth_bl;
    Real x_bl_t = cos_tilt * x_bl - sin_tilt * z_bl;
    Real y_bl_t = y_bl;
    sth_bl_t = std::hypot(x_bl_t, y_bl_t);
  }

  // Determine if we are in the magnetized torus
  if (r_bl < r_edge) {
    *p_a_1 = 0.0;
    *p_a_2 = 0.0;
    *p_a_3 = 0.0;
    return;
  }
  Real log_h = LogHAux(r_bl, sth_bl_t) - log_h_edge;  // (FM 3.6)
  if (log_h < 0.0) {
    *p_a_1 = 0.0;
    *p_a_2 = 0.0;
    *p_a_3 = 0.0;
    return;
  }
  if (field_config == MagneticFieldConfigs::loops && (r <= pot_r_min || r >= pot_r_max
        || th_t <= pot_theta_min || th_t >= PI - pot_theta_min)) {
    *p_a_1 = 0.0;
    *p_a_2 = 0.0;
    *p_a_3 = 0.0;
    return;
  }

  // Calculate thermodynamic variables
  Real pgas_over_rho = (gamma_adi - 1.0) / gamma_adi * std::expm1(log_h);
  Real rho = rho_amp * std::pow(pgas_over_rho, 1.0 / (gamma_adi - 1.0));
  Real pgas = pgas_over_rho * rho;

  // Density isocontour configuration
  Real a_r, a_th_t, a_ph_t;
  if (field_config == MagneticFieldConfigs::density) {
    Real rho_cut = std::max(rho - pot_rho_cutoff, static_cast<Real>(0.0));
    a_r = 0.0;
    a_th_t = 0.0;
    a_ph_t = std::pow(rho_cut, pot_rho_pow) * std::pow(r, pot_r_pow);

  // Multiple loops configuration
  } else if (field_config == MagneticFieldConfigs::loops) {
    Real pgas_cut = std::max(pgas - pot_pgas_cutoff, static_cast<Real>(0.0));
    Real arg_r = PI * pot_r_num * (r - pot_r_min) / (pot_r_max - pot_r_min);
    Real arg_th =
        PI * pot_theta_num * (th_t - pot_theta_min) / (PI - 2.0 * pot_theta_min);
    a_r = 0.0;
    a_th_t = 0.0;
    a_ph_t = std::pow(pgas_cut, pot_pgas_pow) * SQR(r) * sth_t * std::sin(arg_r)
        * std::sin(arg_th);

  // Unknown configuration
  } else {
    *p_a_1 = NAN;
    *p_a_2 = NAN;
    *p_a_3 = NAN;
    return;
  }

  // Account for tilt
  Real a_th, a_ph;
  if (tilt == 0.0) {
    a_th = a_th_t;
    a_ph = a_ph_t;
  } else {
    Real x = sth * cph;
    Real y = sth * sph;
    Real z = cth;
    Real x_t = cos_tilt * x - sin_tilt * z;
    Real y_t = y;
    // Real z_t = sin_tilt * x + cos_tilt * z;
    Real sth_tilt = std::hypot(x_t, y_t);
    Real dth_t_dth = (-sin_tilt * cth * cph + cos_tilt * sth) / sth_tilt;
    Real dth_t_dph = sin_tilt * sth * sph / sth_tilt;
    Real dph_t_dth = -sin_tilt * sph / SQR(sth_tilt);
    Real dph_t_dph = (-sin_tilt * cth * sth * cph + cos_tilt * SQR(sth)) / SQR(sth_tilt);
    a_th = dth_t_dth * a_th_t + dph_t_dth * a_ph_t;
    a_ph = dth_t_dph * a_th_t + dph_t_dph * a_ph_t;
  }

  // Account for normalization
  a_r *= pot_amp;
  a_th *= pot_amp;
  a_ph *= pot_amp;

  // Transform to preferred coordinates
  TransformCovariantFromKerrSchild(a_r, a_th, a_ph, x1, x2, x3, p_a_1, p_a_2, p_a_3);
  return;
}
} // namespace
