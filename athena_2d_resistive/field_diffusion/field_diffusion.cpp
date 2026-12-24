//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file field_diffusion.cpp
//! \brief Class to implement diffusion processes in the induction equations

// C headers

// C++ headers
#include <algorithm>  // min()
#include <cmath>      // sqrt(), abs()
#include <cstring>    // strcmp()
#include <iostream>   // endl
#include <limits>
#include <sstream>    // sstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "../../coordinates/coordinates.hpp"
#include "../../eos/eos.hpp"
#include "../../hydro/hydro.hpp"
#include "../../mesh/mesh.hpp"
#include "../../parameter_input.hpp"
#include "../field.hpp"
#include "field_diffusion.hpp"
#include "resistivity_envelope.hpp"

//! FieldDiffusion constructor

FieldDiffusion::FieldDiffusion(MeshBlock *pmb, ParameterInput *pin) :
    pmy_block(pmb), field_diffusion_defined(false), ideal_ohmic_prescription_(false),
    import_legacy_ideal_restart(false),
    legacy_ideal_restart_discard_user_data(false),
    legacy_ideal_restart_user_data_bytes(0),
    native_ideal_restart_discard_user_data(false),
    native_ideal_restart_user_data_bytes(0),
    charge_initialized_(false),
    electric_initialized_(false), stage_conduction_current_initialized_(false),
    legacy_ideal_restart_imported_(false),
    native_ideal_restart_user_data_imported_(false),
    electric_stage_implicit_theta_(0.5),
    electric_stage_implicit_weight_(1.0), electric_stage_state_relax_weight_(0.0),
    electric_stage_beta_(0.0), electric_stage_total_weight_(0.0),
    electric_stage_index_(0), electric_stage_rhs_valid_(false),
    electric_stage_eta_valid_(false), electric_stage_prim_valid_(false),
    electric_stage_state_valid_(false),
    electric_stage_explicit_valid_(false), electric_stage_base_valid_(false),
    electric_stage_resistive_update_done_(false),
    electric_imex_nested_recovery_(false),
    electric_stage_tableau_imex_enabled_(false),
    electric_imex_ars222_enabled_(false),
    electric_stage_rhs_blend_enabled_(false),
    electric_stage_anom_conductivity_blend_enabled_(false),
    electric_ssp2_rhs_first_valid_(false), electric_ssp2_rhs_second_valid_(false),
    electric_ssp2_stiff_first_valid_(false), electric_ssp2_stiff_second_valid_(false),
    last_imex_velocity_residual_(0.0), last_imex_eta_residual_(0.0),
    last_imex_eta_equation_residual_(0.0),
    last_imex_electric_residual_(0.0), last_imex_current_residual_(0.0) {
  int nc1 = pmb->ncells1, nc2 = pmb->ncells2, nc3 = pmb->ncells3;

  // Check if field diffusion
  eta_ohm = pin->GetOrAddReal("problem", "eta_ohm", 0.0);
  eta_hall = pin->GetOrAddReal("problem", "eta_hall", 0.0);
  eta_ad = pin->GetOrAddReal("problem", "eta_ad", 0.0);
  eta_ohm_anom = pin->GetOrAddReal("problem", "eta_ohm_anom", 0.0);
  eta_sin2_pulse_ = pin->GetOrAddBoolean("problem", "eta_sin2_pulse", false);
  eta_pulse_shape_ = pin->GetOrAddString(
      "problem", "eta_pulse_shape", eta_sin2_pulse_ ? "sin2" : "rectangle");
  if (eta_pulse_shape_ != "rectangle" && eta_pulse_shape_ != "sin2"
      && eta_pulse_shape_ != "sawtooth_end"
      && eta_pulse_shape_ != "sawtooth_start") {
    std::stringstream msg;
    msg << "Unknown problem/eta_pulse_shape: " << eta_pulse_shape_;
    ATHENA_ERROR(msg);
  }
  eta_radial_probe_ = pin->GetOrAddBoolean("problem", "eta_radial_probe", false);
  ideal_ohmic_prescription_ = pin->GetOrAddBoolean(
      "diffusion", "ideal_ohmic_prescription", false);
  eta_probe_amplitude_ = 0.0;
  eta_probe_inner_ = 0.0;
  eta_probe_outer_ = 0.0;
  eta_pulse_start_ = 0.0;
  eta_pulse_end_ = 0.0;
  eta_probe2_enabled_ = pin->GetOrAddBoolean("problem", "eta_probe2_enabled", false);
  eta_probe2_amplitude_ = eta_probe2_inner_ = eta_probe2_outer_ = 0.0;
  eta_pulse2_start_ = eta_pulse2_end_ = eta_probe2_time_envelope_ = 0.0;
  if (eta_radial_probe_) {
    eta_probe_amplitude_ = pin->GetReal("problem", "eta_probe_amplitude");
    eta_probe_inner_ = pin->GetReal("problem", "eta_probe_inner");
    eta_probe_outer_ = pin->GetReal("problem", "eta_probe_outer");
    if (eta_sin2_pulse_ || !std::isfinite(eta_probe_amplitude_)
        || eta_probe_amplitude_ < 0.0 || !std::isfinite(eta_probe_inner_)
        || !std::isfinite(eta_probe_outer_) || eta_probe_inner_ <= 0.0
        || eta_probe_outer_ <= eta_probe_inner_ || !(eta_ohm_anom > 0.0)
        || !std::isfinite(eta_ohm + eta_ohm_anom + eta_probe_amplitude_)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "eta_radial_probe requires a positive persistent eta_ohm_anom, "
          << "finite nonnegative eta_probe_amplitude, finite 0 < eta_probe_inner "
          << "< eta_probe_outer, and eta_sin2_pulse=false." << std::endl;
      ATHENA_ERROR(msg);
    }
    eta_probe_weight_.NewAthenaArray(nc1);
    for (int i = 0; i < nc1; ++i) {
      eta_probe_weight_(i) = CompactRadialResistivityWindow(
          pmb->pcoord->x1v(i), eta_probe_inner_, eta_probe_outer_);
    }
  }
  if (eta_sin2_pulse_ || eta_radial_probe_ || eta_pulse_shape_ != "rectangle") {
    eta_pulse_start_ = pin->GetReal("problem", "eta_pulse_start");
    eta_pulse_end_ = pin->GetReal("problem", "eta_pulse_end");
    if (!std::isfinite(eta_pulse_start_) || !std::isfinite(eta_pulse_end_)
        || eta_pulse_end_ <= eta_pulse_start_) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Resistivity pulses require finite eta_pulse_start < eta_pulse_end."
          << std::endl;
      ATHENA_ERROR(msg);
    }
  }
  if (eta_probe2_enabled_) {
    if (!eta_radial_probe_) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "eta_probe2_enabled requires eta_radial_probe=true." << std::endl;
      ATHENA_ERROR(msg);
    }
    eta_probe2_amplitude_ = pin->GetReal("problem", "eta_probe2_amplitude");
    eta_probe2_inner_ = pin->GetReal("problem", "eta_probe2_inner");
    eta_probe2_outer_ = pin->GetReal("problem", "eta_probe2_outer");
    eta_pulse2_start_ = pin->GetReal("problem", "eta_pulse2_start");
    eta_pulse2_end_ = pin->GetReal("problem", "eta_pulse2_end");
    if (!std::isfinite(eta_probe2_amplitude_) || eta_probe2_amplitude_ < 0.0
        || !std::isfinite(eta_probe2_inner_) || !std::isfinite(eta_probe2_outer_)
        || eta_probe2_inner_ <= 0.0 || eta_probe2_outer_ <= eta_probe2_inner_
        || !std::isfinite(eta_pulse2_start_) || !std::isfinite(eta_pulse2_end_)
        || eta_pulse2_end_ <= eta_pulse2_start_ || eta_pulse2_start_ < eta_pulse_end_
        || !std::isfinite(eta_ohm + eta_ohm_anom + eta_probe_amplitude_
            + eta_probe2_amplitude_)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "The second radial pulse requires finite nonnegative amplitude, "
          << "finite 0 < inner < outer, and nonoverlapping ordered intervals "
          << "with eta_pulse_end <= eta_pulse2_start < eta_pulse2_end." << std::endl;
      ATHENA_ERROR(msg);
    }
    eta_probe2_weight_.NewAthenaArray(nc1);
    for (int i = 0; i < nc1; ++i) {
      eta_probe2_weight_(i) = CompactRadialResistivityWindow(
          pmb->pcoord->x1v(i), eta_probe2_inner_, eta_probe2_outer_);
    }
  }
  SetAnomalousEvaluationTime(pmb->pmy_mesh->time);
  eta_alpha_crit = pin->GetOrAddReal("problem", "eta_alpha_crit", 1.0);
  eta_alpha_width = pin->GetOrAddReal("problem", "eta_alpha_width", 0.1);
  eta_anom_rho_crit = 0.0;
  eta_anom_rho_width = 0.0;
  if (pin->DoesParameterExist("diffusion", "eta_anom_rho_crit")) {
    eta_anom_rho_crit = pin->GetReal("diffusion", "eta_anom_rho_crit");
  } else if (pin->DoesParameterExist("problem", "eta_anom_rho_crit")) {
    eta_anom_rho_crit = pin->GetReal("problem", "eta_anom_rho_crit");
  }
  if (pin->DoesParameterExist("diffusion", "eta_anom_rho_width")) {
    eta_anom_rho_width = pin->GetReal("diffusion", "eta_anom_rho_width");
  } else if (pin->DoesParameterExist("problem", "eta_anom_rho_width")) {
    eta_anom_rho_width = pin->GetReal("problem", "eta_anom_rho_width");
  }
  eta_anom_pgas_crit = 0.0;
  eta_anom_pgas_width = 0.0;
  if (pin->DoesParameterExist("diffusion", "eta_anom_pgas_crit")) {
    eta_anom_pgas_crit = pin->GetReal("diffusion", "eta_anom_pgas_crit");
  } else if (pin->DoesParameterExist("problem", "eta_anom_pgas_crit")) {
    eta_anom_pgas_crit = pin->GetReal("problem", "eta_anom_pgas_crit");
  }
  if (pin->DoesParameterExist("diffusion", "eta_anom_pgas_width")) {
    eta_anom_pgas_width = pin->GetReal("diffusion", "eta_anom_pgas_width");
  } else if (pin->DoesParameterExist("problem", "eta_anom_pgas_width")) {
    eta_anom_pgas_width = pin->GetReal("problem", "eta_anom_pgas_width");
  }
  if (pin->DoesParameterExist("diffusion", "eta_anom_use_conduction_current")) {
    eta_anom_use_conduction_current =
        pin->GetBoolean("diffusion", "eta_anom_use_conduction_current");
  } else if (pin->DoesParameterExist("problem", "eta_anom_use_conduction_current")) {
    eta_anom_use_conduction_current =
        pin->GetBoolean("problem", "eta_anom_use_conduction_current");
  } else {
    eta_anom_use_conduction_current = false;
  }
  if (pin->DoesParameterExist("diffusion", "eta_anom_use_stage_conduction_current")) {
    eta_anom_use_stage_conduction_current =
        pin->GetBoolean("diffusion", "eta_anom_use_stage_conduction_current");
  } else if (pin->DoesParameterExist(
                 "problem", "eta_anom_use_stage_conduction_current")) {
    eta_anom_use_stage_conduction_current =
        pin->GetBoolean("problem", "eta_anom_use_stage_conduction_current");
  } else {
    eta_anom_use_stage_conduction_current = false;
  }
  std::string eta_anom_trigger_normalization = "magnetic";
  if (pin->DoesParameterExist("diffusion", "eta_anom_trigger_normalization")) {
    eta_anom_trigger_normalization =
        pin->GetString("diffusion", "eta_anom_trigger_normalization");
  } else if (pin->DoesParameterExist("problem", "eta_anom_trigger_normalization")) {
    eta_anom_trigger_normalization =
        pin->GetString("problem", "eta_anom_trigger_normalization");
  }
  if (eta_anom_trigger_normalization == "magnetic") {
    eta_anom_use_total_inertia = false;
  } else if (eta_anom_trigger_normalization == "total_inertia") {
    eta_anom_use_total_inertia = true;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_trigger_normalization must be magnetic or total_inertia; got "
        << eta_anom_trigger_normalization << "." << std::endl;
    ATHENA_ERROR(msg);
  }
  std::string eta_anom_environment_gate_profile = "logistic";
  if (pin->DoesParameterExist("diffusion", "eta_anom_environment_gate_profile")) {
    eta_anom_environment_gate_profile =
        pin->GetString("diffusion", "eta_anom_environment_gate_profile");
  } else if (pin->DoesParameterExist(
                 "problem", "eta_anom_environment_gate_profile")) {
    eta_anom_environment_gate_profile =
        pin->GetString("problem", "eta_anom_environment_gate_profile");
  }
  if (eta_anom_environment_gate_profile == "logistic") {
    eta_anom_use_compact_environment_gate = false;
  } else if (eta_anom_environment_gate_profile == "compact_c2") {
    eta_anom_use_compact_environment_gate = true;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_environment_gate_profile must be logistic or compact_c2; got "
        << eta_anom_environment_gate_profile << "." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (pin->DoesParameterExist("diffusion", "covariant_restart_version")) {
    covariant_restart_version = pin->GetInteger("diffusion", "covariant_restart_version");
  } else if (pin->DoesParameterExist("problem", "covariant_restart_version")) {
    covariant_restart_version = pin->GetInteger("problem", "covariant_restart_version");
  } else {
    covariant_restart_version = 0;
  }
  if (covariant_restart_version < 0 || covariant_restart_version > 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "covariant_restart_version must be 0, 1, or 2." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (pin->DoesParameterExist("diffusion", "import_legacy_ideal_restart")) {
    import_legacy_ideal_restart =
        pin->GetBoolean("diffusion", "import_legacy_ideal_restart");
  } else if (pin->DoesParameterExist("problem", "import_legacy_ideal_restart")) {
    import_legacy_ideal_restart =
        pin->GetBoolean("problem", "import_legacy_ideal_restart");
  } else {
    import_legacy_ideal_restart = pin->GetOrAddBoolean(
        "diffusion", "import_legacy_ideal_restart", false);
  }
  if (pin->DoesParameterExist(
          "diffusion", "legacy_ideal_restart_discard_user_data")) {
    legacy_ideal_restart_discard_user_data = pin->GetBoolean(
        "diffusion", "legacy_ideal_restart_discard_user_data");
  } else if (pin->DoesParameterExist(
                 "problem", "legacy_ideal_restart_discard_user_data")) {
    legacy_ideal_restart_discard_user_data = pin->GetBoolean(
        "problem", "legacy_ideal_restart_discard_user_data");
  } else {
    legacy_ideal_restart_discard_user_data = pin->GetOrAddBoolean(
        "diffusion", "legacy_ideal_restart_discard_user_data", false);
  }
  if (pin->DoesParameterExist(
          "diffusion", "legacy_ideal_restart_user_data_bytes")) {
    legacy_ideal_restart_user_data_bytes = pin->GetInteger(
        "diffusion", "legacy_ideal_restart_user_data_bytes");
  } else if (pin->DoesParameterExist(
                 "problem", "legacy_ideal_restart_user_data_bytes")) {
    legacy_ideal_restart_user_data_bytes = pin->GetInteger(
        "problem", "legacy_ideal_restart_user_data_bytes");
  } else {
    legacy_ideal_restart_user_data_bytes = pin->GetOrAddInteger(
        "diffusion", "legacy_ideal_restart_user_data_bytes", 0);
  }
  native_ideal_restart_discard_user_data = pin->GetOrAddBoolean(
      "diffusion", "native_ideal_restart_discard_user_data", false);
  native_ideal_restart_user_data_bytes = pin->GetOrAddInteger(
      "diffusion", "native_ideal_restart_user_data_bytes", 0);
  const bool eta_qohm_cap_frac_user =
      pin->DoesParameterExist("problem", "eta_qohm_cap_frac");
  const bool eta_qohm_cap_abs_user =
      pin->DoesParameterExist("problem", "eta_qohm_cap_abs");
  eta_qohm_cap_frac = pin->GetOrAddReal("problem", "eta_qohm_cap_frac", 0.0);
  eta_qohm_cap_abs = pin->GetOrAddReal("problem", "eta_qohm_cap_abs", 0.0);
#if GENERAL_RELATIVITY
  if (!eta_qohm_cap_frac_user && !eta_qohm_cap_abs_user
      && (eta_qohm_cap_frac <= 0.0) && (eta_qohm_cap_abs <= 0.0)
      && ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
      && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0)) {
    eta_qohm_cap_frac = 0.1;
  }
#endif
  if (pin->DoesParameterExist("diffusion", "charge_damp_kappa")) {
    charge_damp_kappa = pin->GetReal("diffusion", "charge_damp_kappa");
  } else if (pin->DoesParameterExist("problem", "charge_damp_kappa")) {
    charge_damp_kappa = pin->GetReal("problem", "charge_damp_kappa");
  } else {
    charge_damp_kappa = pin->GetOrAddReal("diffusion", "charge_damp_kappa",
                                          static_cast<Real>(1.0));
  }
  if (pin->DoesParameterExist("diffusion", "electric_clean_kappa")) {
    electric_clean_kappa = pin->GetReal("diffusion", "electric_clean_kappa");
  } else if (pin->DoesParameterExist("problem", "electric_clean_kappa")) {
    electric_clean_kappa = pin->GetReal("problem", "electric_clean_kappa");
  } else {
    electric_clean_kappa = pin->GetOrAddReal("diffusion", "electric_clean_kappa",
                                             static_cast<Real>(1.0));
  }
  if (pin->DoesParameterExist("diffusion", "electric_clean_ch")) {
    electric_clean_ch = pin->GetReal("diffusion", "electric_clean_ch");
  } else if (pin->DoesParameterExist("problem", "electric_clean_ch")) {
    electric_clean_ch = pin->GetReal("problem", "electric_clean_ch");
  } else {
    electric_clean_ch = pin->GetOrAddReal("diffusion", "electric_clean_ch",
                                          static_cast<Real>(1.0));
  }
  if (pin->DoesParameterExist("diffusion", "electric_stage_tableau_imex")) {
    electric_stage_tableau_imex_enabled_ =
        pin->GetBoolean("diffusion", "electric_stage_tableau_imex");
  } else if (pin->DoesParameterExist("problem", "electric_stage_tableau_imex")) {
    electric_stage_tableau_imex_enabled_ =
        pin->GetBoolean("problem", "electric_stage_tableau_imex");
  } else {
    electric_stage_tableau_imex_enabled_ =
        pin->GetOrAddBoolean("diffusion", "electric_stage_tableau_imex", false);
  }
  const bool strict_tableau_imex = ElectricStageTableauIMEXEnabled();
  bool strict_contract_requested = false;
  if (pin->DoesParameterExist("diffusion", "strict_resistive_grmhd")) {
    strict_contract_requested =
        pin->GetBoolean("diffusion", "strict_resistive_grmhd");
  } else if (pin->DoesParameterExist("problem", "strict_resistive_grmhd")) {
    strict_contract_requested =
        pin->GetBoolean("problem", "strict_resistive_grmhd");
  }
  if (pin->DoesParameterExist("diffusion", "charge_gauss_projection")) {
    charge_gauss_projection =
        pin->GetBoolean("diffusion", "charge_gauss_projection");
  } else if (pin->DoesParameterExist("problem", "charge_gauss_projection")) {
    charge_gauss_projection =
        pin->GetBoolean("problem", "charge_gauss_projection");
  } else {
    // Strict Maxwell-Ohm evolution advances charge only through its
    // conservation law; GLM handles Gauss error. Preserve the historical
    // projection default only for the legacy non-tableau path.
    charge_gauss_projection = pin->GetOrAddBoolean(
        "diffusion", "charge_gauss_projection", !strict_tableau_imex);
  }
  if (pin->DoesParameterExist("diffusion", "electric_maxwell_upwind")) {
    electric_maxwell_upwind = pin->GetBoolean("diffusion", "electric_maxwell_upwind");
  } else if (pin->DoesParameterExist("problem", "electric_maxwell_upwind")) {
    electric_maxwell_upwind = pin->GetBoolean("problem", "electric_maxwell_upwind");
  } else {
    electric_maxwell_upwind = pin->GetOrAddBoolean(
        "diffusion", "electric_maxwell_upwind", false);
  }
  if (pin->DoesParameterExist("diffusion", "electric_maxwell_reconstruct")) {
    electric_maxwell_reconstruct =
        pin->GetBoolean("diffusion", "electric_maxwell_reconstruct");
  } else if (pin->DoesParameterExist("problem", "electric_maxwell_reconstruct")) {
    electric_maxwell_reconstruct =
        pin->GetBoolean("problem", "electric_maxwell_reconstruct");
  } else {
    electric_maxwell_reconstruct = pin->GetOrAddBoolean(
        "diffusion", "electric_maxwell_reconstruct", true);
  }
  if (strict_tableau_imex && !eta_qohm_cap_frac_user && !eta_qohm_cap_abs_user) {
    eta_qohm_cap_frac = 0.0;
    eta_qohm_cap_abs = 0.0;
  }
  if (pin->DoesParameterExist("diffusion", "electric_stage_rhs_blend")) {
    electric_stage_rhs_blend_enabled_ =
        pin->GetBoolean("diffusion", "electric_stage_rhs_blend");
  } else if (pin->DoesParameterExist("problem", "electric_stage_rhs_blend")) {
    electric_stage_rhs_blend_enabled_ =
        pin->GetBoolean("problem", "electric_stage_rhs_blend");
  } else {
    electric_stage_rhs_blend_enabled_ = pin->GetOrAddBoolean(
        "diffusion", "electric_stage_rhs_blend", false);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_stage_anom_conductivity_blend")) {
    electric_stage_anom_conductivity_blend_enabled_ =
        pin->GetBoolean("diffusion", "electric_stage_anom_conductivity_blend");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_stage_anom_conductivity_blend")) {
    electric_stage_anom_conductivity_blend_enabled_ =
        pin->GetBoolean("problem", "electric_stage_anom_conductivity_blend");
  } else {
    electric_stage_anom_conductivity_blend_enabled_ =
        pin->GetOrAddBoolean(
            "diffusion", "electric_stage_anom_conductivity_blend", false);
  }

  if (pin->DoesParameterExist("diffusion", "electric_bsq_limit")) {
    electric_bsq_limit = pin->GetReal("diffusion", "electric_bsq_limit");
  } else if (pin->DoesParameterExist("problem", "electric_bsq_limit")) {
    electric_bsq_limit = pin->GetReal("problem", "electric_bsq_limit");
  } else {
    const Real default_bsq_limit = strict_tableau_imex ? 0.0 : 0.99;
    electric_bsq_limit = pin->GetOrAddReal("diffusion", "electric_bsq_limit",
                                            default_bsq_limit);
  }
  if (electric_bsq_limit < 0.0 || electric_bsq_limit > 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_bsq_limit must lie in [0, 1]; zero disables the limiter."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  const Real hydro_sigma_max = pin->GetOrAddReal("hydro", "sigma_max", 0.0);
  const Real hydro_beta_min = pin->GetOrAddReal("hydro", "beta_min", 0.0);
  if (pin->DoesParameterExist("diffusion", "electric_sigma_lock")) {
    electric_sigma_lock = pin->GetReal("diffusion", "electric_sigma_lock");
  } else if (pin->DoesParameterExist("problem", "electric_sigma_lock")) {
    electric_sigma_lock = pin->GetReal("problem", "electric_sigma_lock");
  } else {
    Real default_sigma_lock = strict_tableau_imex
        ? static_cast<Real>(0.0) : hydro_sigma_max;
    if (!strict_tableau_imex
        && ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0)) {
      if (default_sigma_lock <= 0.0) {
        default_sigma_lock = 10.0;
      } else {
        default_sigma_lock = std::min(default_sigma_lock, static_cast<Real>(10.0));
      }
    }
    electric_sigma_lock = pin->GetOrAddReal("diffusion", "electric_sigma_lock",
                                            default_sigma_lock);
  }
  if (pin->DoesParameterExist("diffusion", "electric_beta_lock")) {
    electric_beta_lock = pin->GetReal("diffusion", "electric_beta_lock");
  } else if (pin->DoesParameterExist("problem", "electric_beta_lock")) {
    electric_beta_lock = pin->GetReal("problem", "electric_beta_lock");
  } else {
    Real default_beta_lock = strict_tableau_imex
        ? static_cast<Real>(0.0) : hydro_beta_min;
    if (!strict_tableau_imex
        && ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0)) {
      default_beta_lock = std::max(default_beta_lock, static_cast<Real>(1.0e-2));
    }
    electric_beta_lock = pin->GetOrAddReal("diffusion", "electric_beta_lock",
                                           default_beta_lock);
  }
  if (electric_sigma_lock < 0.0) electric_sigma_lock = 0.0;
  if (electric_beta_lock < 0.0) electric_beta_lock = 0.0;
  hydro_density_floor = pin->GetOrAddReal(
      "hydro", "dfloor",
      std::sqrt(1024*std::numeric_limits<float>::min()));
  hydro_rho_min = pin->GetOrAddReal("hydro", "rho_min", hydro_density_floor);
  hydro_rho_pow = pin->GetOrAddReal("hydro", "rho_pow", 0.0);
  hydro_pressure_floor = pin->GetOrAddReal(
      "hydro", "pfloor",
      std::sqrt(1024*std::numeric_limits<float>::min()));
  hydro_pgas_min = pin->GetOrAddReal("hydro", "pgas_min", hydro_pressure_floor);
  hydro_pgas_pow = pin->GetOrAddReal("hydro", "pgas_pow", 0.0);
  if (pin->DoesParameterExist("diffusion", "electric_rho_floor_factor")) {
    electric_rho_floor_factor = pin->GetReal("diffusion", "electric_rho_floor_factor");
  } else if (pin->DoesParameterExist("problem", "electric_rho_floor_factor")) {
    electric_rho_floor_factor = pin->GetReal("problem", "electric_rho_floor_factor");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const Real default_floor_factor =
        (!strict_tableau_imex && finite_curved_resistive) ? static_cast<Real>(50.0)
                                                          : static_cast<Real>(0.0);
    electric_rho_floor_factor = pin->GetOrAddReal(
        "diffusion", "electric_rho_floor_factor", default_floor_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_pgas_floor_factor")) {
    electric_pgas_floor_factor = pin->GetReal("diffusion", "electric_pgas_floor_factor");
  } else if (pin->DoesParameterExist("problem", "electric_pgas_floor_factor")) {
    electric_pgas_floor_factor = pin->GetReal("problem", "electric_pgas_floor_factor");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const Real default_pfloor_factor =
        (!strict_tableau_imex && finite_curved_resistive) ? static_cast<Real>(10.0)
                                                          : static_cast<Real>(0.0);
    electric_pgas_floor_factor = pin->GetOrAddReal(
        "diffusion", "electric_pgas_floor_factor", default_pfloor_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_partial_velocity_damp")) {
    electric_partial_velocity_damp =
        pin->GetReal("diffusion", "electric_partial_velocity_damp");
  } else if (pin->DoesParameterExist("problem", "electric_partial_velocity_damp")) {
    electric_partial_velocity_damp =
        pin->GetReal("problem", "electric_partial_velocity_damp");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const Real default_partial_damp =
        (!strict_tableau_imex && finite_curved_resistive) ? static_cast<Real>(0.1)
                                                          : static_cast<Real>(1.0);
    electric_partial_velocity_damp = pin->GetOrAddReal(
        "diffusion", "electric_partial_velocity_damp", default_partial_damp);
  }
  if (pin->DoesParameterExist("diffusion", "electric_partial_old_blend")) {
    electric_partial_old_blend = pin->GetReal("diffusion", "electric_partial_old_blend");
  } else if (pin->DoesParameterExist("problem", "electric_partial_old_blend")) {
    electric_partial_old_blend = pin->GetReal("problem", "electric_partial_old_blend");
  } else {
    const Real default_partial_old_blend = static_cast<Real>(0.0);
    electric_partial_old_blend = pin->GetOrAddReal(
        "diffusion", "electric_partial_old_blend", default_partial_old_blend);
  }
  if (pin->DoesParameterExist("diffusion", "electric_corner_rho_cap_factor")) {
    electric_corner_rho_cap_factor =
        pin->GetReal("diffusion", "electric_corner_rho_cap_factor");
  } else if (pin->DoesParameterExist("problem", "electric_corner_rho_cap_factor")) {
    electric_corner_rho_cap_factor =
        pin->GetReal("problem", "electric_corner_rho_cap_factor");
  } else {
    const Real default_corner_rho_cap_factor =
        strict_tableau_imex ? static_cast<Real>(1.0e20) : static_cast<Real>(2.0);
    electric_corner_rho_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_corner_rho_cap_factor",
        default_corner_rho_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_corner_pgas_cap_factor")) {
    electric_corner_pgas_cap_factor =
        pin->GetReal("diffusion", "electric_corner_pgas_cap_factor");
  } else if (pin->DoesParameterExist("problem", "electric_corner_pgas_cap_factor")) {
    electric_corner_pgas_cap_factor =
        pin->GetReal("problem", "electric_corner_pgas_cap_factor");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const Real default_corner_pgas_cap_factor =
        strict_tableau_imex ? static_cast<Real>(1.0e20)
        : (finite_curved_resistive ? static_cast<Real>(1.5) : static_cast<Real>(2.0));
    electric_corner_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_corner_pgas_cap_factor",
        default_corner_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_inner_x1_pgas_cap_factor")) {
    electric_inner_x1_pgas_cap_factor =
        pin->GetReal("diffusion", "electric_inner_x1_pgas_cap_factor");
  } else if (pin->DoesParameterExist("problem", "electric_inner_x1_pgas_cap_factor")) {
    electric_inner_x1_pgas_cap_factor =
        pin->GetReal("problem", "electric_inner_x1_pgas_cap_factor");
  } else {
    const Real default_inner_x1_pgas_cap_factor = static_cast<Real>(0.0);
    electric_inner_x1_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_inner_x1_pgas_cap_factor",
        default_inner_x1_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_corner_u12_damp_factor")) {
    electric_corner_u12_damp_factor =
        pin->GetReal("diffusion", "electric_corner_u12_damp_factor");
  } else if (pin->DoesParameterExist("problem", "electric_corner_u12_damp_factor")) {
    electric_corner_u12_damp_factor =
        pin->GetReal("problem", "electric_corner_u12_damp_factor");
  } else {
    const Real default_corner_u12_damp_factor =
        strict_tableau_imex ? static_cast<Real>(1.0) : static_cast<Real>(0.5);
    electric_corner_u12_damp_factor = pin->GetOrAddReal(
        "diffusion", "electric_corner_u12_damp_factor",
        default_corner_u12_damp_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_corner_u3_factor")) {
    electric_corner_u3_factor = pin->GetReal("diffusion", "electric_corner_u3_factor");
  } else if (pin->DoesParameterExist("problem", "electric_corner_u3_factor")) {
    electric_corner_u3_factor = pin->GetReal("problem", "electric_corner_u3_factor");
  } else {
    const Real default_corner_u3_factor = static_cast<Real>(1.0);
    electric_corner_u3_factor = pin->GetOrAddReal(
        "diffusion", "electric_corner_u3_factor", default_corner_u3_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_inner_x1_cap_buffer")) {
    electric_inner_x1_cap_buffer =
        pin->GetInteger("diffusion", "electric_inner_x1_cap_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_inner_x1_cap_buffer")) {
    electric_inner_x1_cap_buffer =
        pin->GetInteger("problem", "electric_inner_x1_cap_buffer");
  } else {
    const int default_inner_x1_cap_buffer = 0;
    electric_inner_x1_cap_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_inner_x1_cap_buffer",
        default_inner_x1_cap_buffer);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_inner_x1_neighbor_pgas_cap_factor")) {
    electric_inner_x1_neighbor_pgas_cap_factor = pin->GetReal(
        "diffusion", "electric_inner_x1_neighbor_pgas_cap_factor");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_inner_x1_neighbor_pgas_cap_factor")) {
    electric_inner_x1_neighbor_pgas_cap_factor = pin->GetReal(
        "problem", "electric_inner_x1_neighbor_pgas_cap_factor");
  } else {
    const Real default_inner_x1_neighbor_pgas_cap_factor = static_cast<Real>(0.0);
    electric_inner_x1_neighbor_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_inner_x1_neighbor_pgas_cap_factor",
        default_inner_x1_neighbor_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_inner_x1_neighbor_beta_min")) {
    electric_inner_x1_neighbor_beta_min =
        pin->GetReal("diffusion", "electric_inner_x1_neighbor_beta_min");
  } else if (pin->DoesParameterExist("problem", "electric_inner_x1_neighbor_beta_min")) {
    electric_inner_x1_neighbor_beta_min =
        pin->GetReal("problem", "electric_inner_x1_neighbor_beta_min");
  } else {
    const Real default_inner_x1_neighbor_beta_min = static_cast<Real>(0.0);
    electric_inner_x1_neighbor_beta_min = pin->GetOrAddReal(
        "diffusion", "electric_inner_x1_neighbor_beta_min",
        default_inner_x1_neighbor_beta_min);
  }
  if (pin->DoesParameterExist("diffusion", "electric_inner_x1_neighbor_buffer")) {
    electric_inner_x1_neighbor_buffer =
        pin->GetInteger("diffusion", "electric_inner_x1_neighbor_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_inner_x1_neighbor_buffer")) {
    electric_inner_x1_neighbor_buffer =
        pin->GetInteger("problem", "electric_inner_x1_neighbor_buffer");
  } else {
    const int default_inner_x1_neighbor_buffer = 0;
    electric_inner_x1_neighbor_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_inner_x1_neighbor_buffer",
        default_inner_x1_neighbor_buffer);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_inner_x1_neighbor_u12_damp_factor")) {
    electric_inner_x1_neighbor_u12_damp_factor = pin->GetReal(
        "diffusion", "electric_inner_x1_neighbor_u12_damp_factor");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_inner_x1_neighbor_u12_damp_factor")) {
    electric_inner_x1_neighbor_u12_damp_factor = pin->GetReal(
        "problem", "electric_inner_x1_neighbor_u12_damp_factor");
  } else {
    const Real default_inner_x1_neighbor_u12_damp_factor = static_cast<Real>(-1.0);
    electric_inner_x1_neighbor_u12_damp_factor = pin->GetOrAddReal(
        "diffusion", "electric_inner_x1_neighbor_u12_damp_factor",
        default_inner_x1_neighbor_u12_damp_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_inner_x1_neighbor_u3_factor")) {
    electric_inner_x1_neighbor_u3_factor =
        pin->GetReal("diffusion", "electric_inner_x1_neighbor_u3_factor");
  } else if (pin->DoesParameterExist("problem", "electric_inner_x1_neighbor_u3_factor")) {
    electric_inner_x1_neighbor_u3_factor =
        pin->GetReal("problem", "electric_inner_x1_neighbor_u3_factor");
  } else {
    const Real default_inner_x1_neighbor_u3_factor = static_cast<Real>(-1.0);
    electric_inner_x1_neighbor_u3_factor = pin->GetOrAddReal(
        "diffusion", "electric_inner_x1_neighbor_u3_factor",
        default_inner_x1_neighbor_u3_factor);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_active_x1_polar_pgas_cap_factor")) {
    electric_active_x1_polar_pgas_cap_factor = pin->GetReal(
        "diffusion", "electric_active_x1_polar_pgas_cap_factor");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_active_x1_polar_pgas_cap_factor")) {
    electric_active_x1_polar_pgas_cap_factor = pin->GetReal(
        "problem", "electric_active_x1_polar_pgas_cap_factor");
  } else {
    const Real default_active_x1_polar_pgas_cap_factor = static_cast<Real>(0.0);
    electric_active_x1_polar_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_active_x1_polar_pgas_cap_factor",
        default_active_x1_polar_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_active_x1_polar_buffer")) {
    electric_active_x1_polar_buffer =
        pin->GetInteger("diffusion", "electric_active_x1_polar_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_active_x1_polar_buffer")) {
    electric_active_x1_polar_buffer =
        pin->GetInteger("problem", "electric_active_x1_polar_buffer");
  } else {
    const int default_active_x1_polar_buffer = 0;
    electric_active_x1_polar_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_active_x1_polar_buffer",
        default_active_x1_polar_buffer);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_active_x1_highbeta_pgas_cap_factor")) {
    electric_active_x1_highbeta_pgas_cap_factor = pin->GetReal(
        "diffusion", "electric_active_x1_highbeta_pgas_cap_factor");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_active_x1_highbeta_pgas_cap_factor")) {
    electric_active_x1_highbeta_pgas_cap_factor = pin->GetReal(
        "problem", "electric_active_x1_highbeta_pgas_cap_factor");
  } else {
    const Real default_active_x1_highbeta_pgas_cap_factor = static_cast<Real>(0.0);
    electric_active_x1_highbeta_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_active_x1_highbeta_pgas_cap_factor",
        default_active_x1_highbeta_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_active_x1_highbeta_beta_min")) {
    electric_active_x1_highbeta_beta_min =
        pin->GetReal("diffusion", "electric_active_x1_highbeta_beta_min");
  } else if (pin->DoesParameterExist("problem", "electric_active_x1_highbeta_beta_min")) {
    electric_active_x1_highbeta_beta_min =
        pin->GetReal("problem", "electric_active_x1_highbeta_beta_min");
  } else {
    const Real default_active_x1_highbeta_beta_min = static_cast<Real>(0.0);
    electric_active_x1_highbeta_beta_min = pin->GetOrAddReal(
        "diffusion", "electric_active_x1_highbeta_beta_min",
        default_active_x1_highbeta_beta_min);
  }
  if (pin->DoesParameterExist("diffusion", "electric_active_x1_highbeta_buffer")) {
    electric_active_x1_highbeta_buffer =
        pin->GetInteger("diffusion", "electric_active_x1_highbeta_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_active_x1_highbeta_buffer")) {
    electric_active_x1_highbeta_buffer =
        pin->GetInteger("problem", "electric_active_x1_highbeta_buffer");
  } else {
    const int default_active_x1_highbeta_buffer = 0;
    electric_active_x1_highbeta_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_active_x1_highbeta_buffer",
        default_active_x1_highbeta_buffer);
  }
  if (pin->DoesParameterExist(
          "diffusion", "electric_active_x1_neighbor_pgas_cap_factor")) {
    electric_active_x1_neighbor_pgas_cap_factor = pin->GetReal(
        "diffusion", "electric_active_x1_neighbor_pgas_cap_factor");
  } else if (pin->DoesParameterExist(
                 "problem", "electric_active_x1_neighbor_pgas_cap_factor")) {
    electric_active_x1_neighbor_pgas_cap_factor = pin->GetReal(
        "problem", "electric_active_x1_neighbor_pgas_cap_factor");
  } else {
    const Real default_active_x1_neighbor_pgas_cap_factor = static_cast<Real>(0.0);
    electric_active_x1_neighbor_pgas_cap_factor = pin->GetOrAddReal(
        "diffusion", "electric_active_x1_neighbor_pgas_cap_factor",
        default_active_x1_neighbor_pgas_cap_factor);
  }
  if (pin->DoesParameterExist("diffusion", "electric_active_x1_neighbor_beta_min")) {
    electric_active_x1_neighbor_beta_min =
        pin->GetReal("diffusion", "electric_active_x1_neighbor_beta_min");
  } else if (pin->DoesParameterExist("problem", "electric_active_x1_neighbor_beta_min")) {
    electric_active_x1_neighbor_beta_min =
        pin->GetReal("problem", "electric_active_x1_neighbor_beta_min");
  } else {
    const Real default_active_x1_neighbor_beta_min = static_cast<Real>(0.0);
    electric_active_x1_neighbor_beta_min = pin->GetOrAddReal(
        "diffusion", "electric_active_x1_neighbor_beta_min",
        default_active_x1_neighbor_beta_min);
  }
  if (pin->DoesParameterExist("diffusion", "electric_active_x1_neighbor_buffer")) {
    electric_active_x1_neighbor_buffer =
        pin->GetInteger("diffusion", "electric_active_x1_neighbor_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_active_x1_neighbor_buffer")) {
    electric_active_x1_neighbor_buffer =
        pin->GetInteger("problem", "electric_active_x1_neighbor_buffer");
  } else {
    const int default_active_x1_neighbor_buffer = 0;
    electric_active_x1_neighbor_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_active_x1_neighbor_buffer",
        default_active_x1_neighbor_buffer);
  }
  if (pin->DoesParameterExist("diffusion", "electric_recovery_iterations")) {
    electric_recovery_iterations =
        pin->GetInteger("diffusion", "electric_recovery_iterations");
  } else if (pin->DoesParameterExist("problem", "electric_recovery_iterations")) {
    electric_recovery_iterations =
        pin->GetInteger("problem", "electric_recovery_iterations");
  } else {
    // The strict E-only Newton map repeatedly evaluates a nested GR C2P solve.
    // Difficult floor-adjacent states need enough iterations to resolve that
    // map below the outer Maxwell-Ohm tolerance. Keep legacy defaults unchanged.
    const int default_recovery_iterations = strict_contract_requested ? 12
        : ((((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
            && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0)) ? 4 : 2);
    electric_recovery_iterations = pin->GetOrAddInteger(
        "diffusion", "electric_recovery_iterations",
        default_recovery_iterations);
  }
  if (pin->DoesParameterExist("diffusion", "electric_recovery_tol")) {
    electric_recovery_tol = pin->GetReal("diffusion", "electric_recovery_tol");
  } else if (pin->DoesParameterExist("problem", "electric_recovery_tol")) {
    electric_recovery_tol = pin->GetReal("problem", "electric_recovery_tol");
  } else {
    const Real default_recovery_tol = strict_contract_requested
        ? static_cast<Real>(1.0e-11) : static_cast<Real>(1.0e-8);
    electric_recovery_tol = pin->GetOrAddReal("diffusion", "electric_recovery_tol",
                                              default_recovery_tol);
  }
  if (pin->DoesParameterExist("diffusion", "electric_imex_coupling_tol")) {
    electric_imex_coupling_tol =
        pin->GetReal("diffusion", "electric_imex_coupling_tol");
  } else if (pin->DoesParameterExist("problem", "electric_imex_coupling_tol")) {
    electric_imex_coupling_tol =
        pin->GetReal("problem", "electric_imex_coupling_tol");
  } else {
    // Preserve the historical tolerance outside the strict contract. The
    // strict default leaves three decades between the nested C2P solve and the
    // accepted Maxwell-Ohm residual; explicit test tolerances remain supported.
    const Real default_coupling_tol = strict_contract_requested
        ? static_cast<Real>(1.0e-8) : electric_recovery_tol;
    electric_imex_coupling_tol = pin->GetOrAddReal(
        "diffusion", "electric_imex_coupling_tol", default_coupling_tol);
  }
  if (pin->DoesParameterExist("diffusion", "electric_imex_coupling_iterations")) {
    electric_imex_coupling_iterations =
        pin->GetInteger("diffusion", "electric_imex_coupling_iterations");
  } else if (pin->DoesParameterExist("problem", "electric_imex_coupling_iterations")) {
    electric_imex_coupling_iterations =
        pin->GetInteger("problem", "electric_imex_coupling_iterations");
  } else {
    electric_imex_coupling_iterations = pin->GetOrAddInteger(
        "diffusion", "electric_imex_coupling_iterations",
        strict_contract_requested ? 512 : 8);
  }
  if (pin->DoesParameterExist("diffusion", "electric_boundary_buffer")) {
    electric_boundary_buffer =
        pin->GetInteger("diffusion", "electric_boundary_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_boundary_buffer")) {
    electric_boundary_buffer = pin->GetInteger("problem", "electric_boundary_buffer");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const int default_boundary_buffer =
        strict_tableau_imex ? 0
                            : (finite_curved_resistive ? 16 : 8);
    electric_boundary_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_boundary_buffer", default_boundary_buffer);
  }
  if (pin->DoesParameterExist("diffusion", "electric_corner_buffer")) {
    electric_corner_buffer = pin->GetInteger("diffusion", "electric_corner_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_corner_buffer")) {
    electric_corner_buffer = pin->GetInteger("problem", "electric_corner_buffer");
  } else {
    const bool finite_curved_resistive =
        ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0))
        && !(std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0);
    const int default_corner_buffer =
        strict_tableau_imex ? 0
                            : (finite_curved_resistive ? 16 : 8);
    electric_corner_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_corner_buffer", default_corner_buffer);
  }
  const bool has_common_emf_boundary_buffer =
      pin->DoesParameterExist("diffusion", "electric_emf_boundary_buffer") ||
      pin->DoesParameterExist("problem", "electric_emf_boundary_buffer");
  if (pin->DoesParameterExist("diffusion", "electric_emf_boundary_buffer")) {
    electric_emf_boundary_buffer =
        pin->GetInteger("diffusion", "electric_emf_boundary_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_emf_boundary_buffer")) {
    electric_emf_boundary_buffer =
        pin->GetInteger("problem", "electric_emf_boundary_buffer");
  } else {
    const int default_emf_boundary_buffer = 0;
    electric_emf_boundary_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_emf_boundary_buffer",
        default_emf_boundary_buffer);
  }
  if (pin->DoesParameterExist("diffusion", "electric_emf_x1_boundary_buffer")) {
    electric_emf_x1_boundary_buffer =
        pin->GetInteger("diffusion", "electric_emf_x1_boundary_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_emf_x1_boundary_buffer")) {
    electric_emf_x1_boundary_buffer =
        pin->GetInteger("problem", "electric_emf_x1_boundary_buffer");
  } else {
    const int default_emf_x1_boundary_buffer = has_common_emf_boundary_buffer
        ? electric_emf_boundary_buffer
        : 0;
    electric_emf_x1_boundary_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_emf_x1_boundary_buffer",
        default_emf_x1_boundary_buffer);
  }
  if (pin->DoesParameterExist("diffusion", "electric_emf_polar_buffer")) {
    electric_emf_polar_buffer = pin->GetInteger("diffusion", "electric_emf_polar_buffer");
  } else if (pin->DoesParameterExist("problem", "electric_emf_polar_buffer")) {
    electric_emf_polar_buffer = pin->GetInteger("problem", "electric_emf_polar_buffer");
  } else {
    const int default_emf_polar_buffer = has_common_emf_boundary_buffer
        ? electric_emf_boundary_buffer
        : 0;
    electric_emf_polar_buffer = pin->GetOrAddInteger(
        "diffusion", "electric_emf_polar_buffer", default_emf_polar_buffer);
  }
  if (pin->DoesParameterExist("diffusion", "electric_hydro_coupling")) {
    electric_hydro_coupling = pin->GetBoolean("diffusion", "electric_hydro_coupling");
  } else if (pin->DoesParameterExist("problem", "electric_hydro_coupling")) {
    electric_hydro_coupling = pin->GetBoolean("problem", "electric_hydro_coupling");
  } else {
    electric_hydro_coupling = true;
  }
  if (pin->DoesParameterExist("diffusion", "electric_hydro_use_target_field")) {
    electric_hydro_use_target_field =
        pin->GetBoolean("diffusion", "electric_hydro_use_target_field");
  } else if (pin->DoesParameterExist("problem", "electric_hydro_use_target_field")) {
    electric_hydro_use_target_field =
        pin->GetBoolean("problem", "electric_hydro_use_target_field");
  } else {
    electric_hydro_use_target_field = false;
  }
  // Opt in explicitly so historical stage-tableau experiments remain
  // reproducible while production inputs can demand the no-approximation
  // contract below.
  strict_resistive_grmhd = strict_contract_requested;
  if (FullResistiveGRMHDEnabled()
      && !pin->DoesParameterExist("diffusion", "eta_anom_trigger_normalization")
      && !pin->DoesParameterExist("problem", "eta_anom_trigger_normalization")) {
    // Persist the default in new full-E restarts without adding an unrelated
    // parameter to classic Athena++ or legacy diffusion-only configurations.
    pin->GetOrAddString("problem", "eta_anom_trigger_normalization", "magnetic");
  }

  if (eta_anom_use_total_inertia && !strict_resistive_grmhd
      && !ideal_ohmic_prescription_) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_trigger_normalization=total_inertia requires the strict "
        << "full-E resistive GRMHD contract or ideal_ohmic_prescription."
        << std::endl;
    ATHENA_ERROR(msg);
  }
#if !NON_BAROTROPIC_EOS || GENERAL_EOS
  if (eta_anom_use_total_inertia) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_trigger_normalization=total_inertia currently requires "
        << "the constant-gamma, non-barotropic EOS so rho*h is defined by the "
        << "same primitive recovery used by the IMEX solve." << std::endl;
    ATHENA_ERROR(msg);
  }
#else
  if (eta_anom_use_total_inertia) {
    // FieldDiffusion is constructed before MeshBlock::peos is available.
    // The constant-gamma EOS reads this same input value when it is built.
    const Real adiabatic_index = pin->GetReal("hydro", "gamma");
    if (!std::isfinite(adiabatic_index)
        || adiabatic_index <= static_cast<Real>(1.0)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "eta_anom_trigger_normalization=total_inertia requires a finite "
          << "adiabatic index greater than one; got " << adiabatic_index << "."
          << std::endl;
      ATHENA_ERROR(msg);
    }
  }
#endif

  if (eta_anom_use_stage_conduction_current && !FullResistiveGRMHDEnabled()) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_use_stage_conduction_current requires the full "
        << "stage-tableau resistive GRMHD path." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (FullResistiveGRMHDEnabled()
      && (eta_hall != static_cast<Real>(0.0)
          || eta_ad != static_cast<Real>(0.0))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "Full resistive GRMHD currently implements the scalar covariant "
        << "Ohmic law only; eta_hall and eta_ad must both be zero. The legacy "
        << "Hall/ambipolar EMFs are disabled on the independent-E path and "
        << "must not be silently mixed with Ampere evolution." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (FullResistiveGRMHDEnabled()
      && pmb->pmy_mesh->FieldDiffusivity_ != nullptr) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "Full resistive GRMHD cannot be combined with the legacy user "
        << "FieldDiffusivity callback. Its global ideal-limit decision and "
        << "same-stage anomalous root require the built-in scalar Ohmic model; "
        << "using a callback here would make the local coefficient ambiguous."
        << std::endl;
    ATHENA_ERROR(msg);
  }
  if (import_legacy_ideal_restart && !strict_resistive_grmhd) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "import_legacy_ideal_restart is a one-time handoff into the strict "
        << "full-E restart contract and therefore requires "
        << "strict_resistive_grmhd=true." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (legacy_ideal_restart_user_data_bytes < 0
      || (legacy_ideal_restart_discard_user_data
          && legacy_ideal_restart_user_data_bytes == 0)
      || (!legacy_ideal_restart_discard_user_data
          && legacy_ideal_restart_user_data_bytes != 0)
      || (legacy_ideal_restart_discard_user_data
          && !import_legacy_ideal_restart)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "legacy_ideal_restart_discard_user_data is an explicit one-time "
        << "migration assertion. It requires import_legacy_ideal_restart=true "
        << "and legacy_ideal_restart_user_data_bytes>0; otherwise both migration "
        << "settings must be false/0." << std::endl;
    ATHENA_ERROR(msg);
  }
  const bool native_ideal_restart_layout = !import_legacy_ideal_restart
      && covariant_restart_version == 0 && !strict_resistive_grmhd
      && !ElectricStageTableauIMEXEnabled()
      && eta_ohm == static_cast<Real>(0.0)
      && eta_ohm_anom == static_cast<Real>(0.0)
      && eta_hall == static_cast<Real>(0.0)
      && eta_ad == static_cast<Real>(0.0);
  if (native_ideal_restart_user_data_bytes < 0
      || (native_ideal_restart_discard_user_data
          && native_ideal_restart_user_data_bytes == 0)
      || (!native_ideal_restart_discard_user_data
          && native_ideal_restart_user_data_bytes != 0)
      || (native_ideal_restart_discard_user_data
          && !native_ideal_restart_layout)
      || (native_ideal_restart_discard_user_data
          && legacy_ideal_restart_discard_user_data)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "native_ideal_restart_discard_user_data is an explicit one-time "
        << "migration assertion. It requires a version-0, zero-diffusion "
        << "native ideal restart and native_ideal_restart_user_data_bytes>0; "
        << "it cannot be combined with the full-E legacy import."
        << std::endl;
    ATHENA_ERROR(msg);
  }
  if (strict_resistive_grmhd) {
#if SINGLE_PRECISION_ENABLED
    {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict_resistive_grmhd requires a double-precision build; "
          << "configure without -float." << std::endl;
      ATHENA_ERROR(msg);
    }
#endif
    if (!FullResistiveGRMHDEnabled()) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict_resistive_grmhd requires independent E evolution, "
          << "electric_hydro_coupling=true, and a supported stage-tableau IMEX method."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    if (covariant_restart_version < 1) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict_resistive_grmhd requires covariant_restart_version>=1 so "
          << "restart files preserve E, charge, cleaning, and the derived-current layout."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    const bool approximate_closure = charge_gauss_projection
        || electric_stage_rhs_blend_enabled_
        || electric_stage_anom_conductivity_blend_enabled_
        || electric_bsq_limit != 0.0
        || electric_sigma_lock != 0.0 || electric_beta_lock != 0.0
        || electric_rho_floor_factor != 0.0 || electric_pgas_floor_factor != 0.0
        || electric_partial_velocity_damp != 1.0
        || electric_partial_old_blend != 0.0
        || electric_boundary_buffer != 0 || electric_corner_buffer != 0
        || electric_emf_boundary_buffer != 0
        || electric_emf_x1_boundary_buffer != 0
        || electric_emf_polar_buffer != 0
        || electric_inner_x1_cap_buffer != 0
        || electric_inner_x1_neighbor_buffer != 0
        || electric_active_x1_polar_buffer != 0
        || electric_active_x1_highbeta_buffer != 0
        || electric_active_x1_neighbor_buffer != 0
        || electric_hydro_use_target_field
        || eta_qohm_cap_frac != 0.0 || eta_qohm_cap_abs != 0.0;
    if (approximate_closure) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict_resistive_grmhd forbids empirical projection, cap, limiter, "
          << "blend, damping, and boundary-lock parameters; use their strict "
          << "zero/identity defaults or disable the strict contract explicitly."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    if (!electric_maxwell_upwind || !electric_maxwell_reconstruct) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict_resistive_grmhd requires the upwind, reconstructed Maxwell "
          << "flux (electric_maxwell_upwind/reconstruct=true)." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (eta_ohm_anom > 0.0
        && (!eta_anom_use_stage_conduction_current
            || eta_anom_use_conduction_current)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "strict anomalous resistivity requires "
          << "eta_anom_use_stage_conduction_current=true and "
          << "eta_anom_use_conduction_current=false so the trigger is evaluated "
          << "from the same nonlinear stage state. The selected normalization is "
          << eta_anom_trigger_normalization << "." << std::endl;
      ATHENA_ERROR(msg);
    }
  }

  const auto require_finite = [](const char *name, Real value) {
    if (!std::isfinite(value)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << name << " must be finite." << std::endl;
      ATHENA_ERROR(msg);
    }
  };
  require_finite("eta_ohm", eta_ohm);
  require_finite("eta_hall", eta_hall);
  require_finite("eta_ad", eta_ad);
  require_finite("eta_ohm_anom", eta_ohm_anom);
  require_finite("eta_alpha_crit", eta_alpha_crit);
  require_finite("eta_alpha_width", eta_alpha_width);
  require_finite("eta_anom_rho_crit", eta_anom_rho_crit);
  require_finite("eta_anom_rho_width", eta_anom_rho_width);
  require_finite("eta_anom_pgas_crit", eta_anom_pgas_crit);
  require_finite("eta_anom_pgas_width", eta_anom_pgas_width);
  require_finite("eta_qohm_cap_frac", eta_qohm_cap_frac);
  require_finite("eta_qohm_cap_abs", eta_qohm_cap_abs);
  require_finite("charge_damp_kappa", charge_damp_kappa);
  require_finite("electric_clean_kappa", electric_clean_kappa);
  require_finite("electric_clean_ch", electric_clean_ch);
  require_finite("electric_bsq_limit", electric_bsq_limit);
  require_finite("electric_sigma_lock", electric_sigma_lock);
  require_finite("electric_beta_lock", electric_beta_lock);
  require_finite("electric_rho_floor_factor", electric_rho_floor_factor);
  require_finite("electric_pgas_floor_factor", electric_pgas_floor_factor);
  require_finite("electric_partial_velocity_damp", electric_partial_velocity_damp);
  require_finite("electric_partial_old_blend", electric_partial_old_blend);
  require_finite("electric_corner_rho_cap_factor", electric_corner_rho_cap_factor);
  require_finite("electric_corner_pgas_cap_factor", electric_corner_pgas_cap_factor);
  require_finite("electric_corner_u12_damp_factor", electric_corner_u12_damp_factor);
  require_finite("electric_corner_u3_factor", electric_corner_u3_factor);
  require_finite("electric_inner_x1_pgas_cap_factor",
                 electric_inner_x1_pgas_cap_factor);
  require_finite("electric_inner_x1_neighbor_pgas_cap_factor",
                 electric_inner_x1_neighbor_pgas_cap_factor);
  require_finite("electric_inner_x1_neighbor_beta_min",
                 electric_inner_x1_neighbor_beta_min);
  require_finite("electric_inner_x1_neighbor_u12_damp_factor",
                 electric_inner_x1_neighbor_u12_damp_factor);
  require_finite("electric_inner_x1_neighbor_u3_factor",
                 electric_inner_x1_neighbor_u3_factor);
  require_finite("electric_active_x1_polar_pgas_cap_factor",
                 electric_active_x1_polar_pgas_cap_factor);
  require_finite("electric_active_x1_highbeta_pgas_cap_factor",
                 electric_active_x1_highbeta_pgas_cap_factor);
  require_finite("electric_active_x1_highbeta_beta_min",
                 electric_active_x1_highbeta_beta_min);
  require_finite("electric_active_x1_neighbor_pgas_cap_factor",
                 electric_active_x1_neighbor_pgas_cap_factor);
  require_finite("electric_active_x1_neighbor_beta_min",
                 electric_active_x1_neighbor_beta_min);
  require_finite("electric_recovery_tol", electric_recovery_tol);
  require_finite("electric_imex_coupling_tol", electric_imex_coupling_tol);
  require_finite("hydro/dfloor", hydro_density_floor);
  require_finite("hydro/rho_min", hydro_rho_min);
  require_finite("hydro/rho_pow", hydro_rho_pow);
  require_finite("hydro/pfloor", hydro_pressure_floor);
  require_finite("hydro/pgas_min", hydro_pgas_min);
  require_finite("hydro/pgas_pow", hydro_pgas_pow);

  if (!std::isfinite(eta_ohm) || !std::isfinite(eta_ohm_anom)
      || eta_ohm < 0.0 || eta_ohm_anom < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_ohm and eta_ohm_anom must be finite and >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (!std::isfinite(eta_ohm + eta_ohm_anom)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_ohm + eta_ohm_anom must be finite." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (!std::isfinite(eta_alpha_crit) || !std::isfinite(eta_alpha_width)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_alpha_crit and eta_alpha_width must be finite." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (eta_anom_rho_crit < static_cast<Real>(0.0)
      || eta_anom_rho_width < static_cast<Real>(0.0)
      || (eta_anom_rho_crit > static_cast<Real>(0.0)
          && !(eta_anom_rho_width > static_cast<Real>(0.0)))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_rho_crit and eta_anom_rho_width must be >= 0, and a "
        << "positive density threshold requires a positive width." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (eta_anom_pgas_crit < static_cast<Real>(0.0)
      || eta_anom_pgas_width < static_cast<Real>(0.0)
      || (eta_anom_pgas_crit > static_cast<Real>(0.0)
          && !(eta_anom_pgas_width > static_cast<Real>(0.0)))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_pgas_crit and eta_anom_pgas_width must be >= 0, and a "
        << "positive pressure threshold requires a positive width." << std::endl;
    ATHENA_ERROR(msg);
  }
#if !NON_BAROTROPIC_EOS
  if (eta_anom_pgas_crit > static_cast<Real>(0.0)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_anom_pgas_crit requires a non-barotropic EOS with a gas-pressure "
        << "primitive." << std::endl;
    ATHENA_ERROR(msg);
  }
#endif
  if (!std::isfinite(eta_qohm_cap_frac) || !std::isfinite(eta_qohm_cap_abs)
      || eta_qohm_cap_frac < 0.0 || eta_qohm_cap_abs < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_qohm_cap_frac and eta_qohm_cap_abs must be finite and >= 0."
        << std::endl;
    ATHENA_ERROR(msg);
  }

#if GENERAL_RELATIVITY
  if (ElectricStageTableauIMEXEnabled()) {
    const std::string time_integrator =
        pin->GetOrAddString("time", "integrator", "vl2");
    electric_imex_ars222_enabled_ = (time_integrator == "imex_ars222");
    if (time_integrator != "imex_ssp2_332" && !electric_imex_ars222_enabled_) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "electric_stage_tableau_imex requires time/integrator="
          << "imex_ssp2_332 or the globally-stiffly-accurate imex_ars222; "
          << "requested "
          << time_integrator << "."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    if (STS_ENABLED) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "electric_stage_tableau_imex is incompatible with STS; the full "
          << "Maxwell-Ohm system must remain in the main integrator." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (pmb->pmy_mesh->orbital_advection != 0) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "electric_stage_tableau_imex does not implement orbital advection "
          << "for the electric and charge state." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (FullResistiveGRMHDEnabled() && !NON_BAROTROPIC_EOS) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Full resistive GRMHD requires a non-barotropic EOS so electric "
          << "stress-energy is included in primitive recovery." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (FullResistiveGRMHDEnabled()
        && std::strcmp(RIEMANN_SOLVER, "hlle") != 0) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Full resistive GRMHD is implemented only for the HLLE GR-MHD "
          << "Riemann solver; configured solver is " << RIEMANN_SOLVER << "."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    if (FullResistiveGRMHDEnabled() && GR_FRAME_TRANSFORMATIONS) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Full resistive GRMHD currently requires the no-transform GR "
          << "Riemann path; configure without -t." << std::endl;
      ATHENA_ERROR(msg);
    }
  }
#else
  if (electric_stage_tableau_imex_enabled_) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_stage_tableau_imex requires a general-relativistic build."
        << std::endl;
    ATHENA_ERROR(msg);
  }
  if (covariant_restart_version != 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "covariant_restart_version is valid only in a general-relativistic build."
        << std::endl;
    ATHENA_ERROR(msg);
  }
#endif

  if (ideal_ohmic_prescription_) {
    // Ideal-MHD comparison model: Riemann/CT ideal EMFs plus the explicit
    // diffusive EMF eta*J_cond and its Poynting flux. The trigger uses the
    // ideal-E conduction current and the same gates as the full-E closure.
    bool valid = (GENERAL_RELATIVITY != 0) && (NON_BAROTROPIC_EOS != 0)
        && std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0
        && !strict_resistive_grmhd && !electric_stage_tableau_imex_enabled_
        && !electric_hydro_coupling && covariant_restart_version == 0
        && eta_anom_use_conduction_current
        && !eta_anom_use_stage_conduction_current
        && eta_hall == 0.0 && eta_ad == 0.0;
    if (!valid) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "ideal_ohmic_prescription requires a GR Kerr-Schild adiabatic build, "
          << "strict_resistive_grmhd=false, electric_stage_tableau_imex=false, "
          << "electric_hydro_coupling=false, covariant_restart_version=0, "
          << "eta_anom_use_conduction_current=true, "
          << "eta_anom_use_stage_conduction_current=false and no Hall or "
          << "ambipolar diffusion." << std::endl;
      ATHENA_ERROR(msg);
    }
  }
  if ((eta_sin2_pulse_ || eta_pulse_shape_ != "rectangle"
       || (eta_radial_probe_ && !ideal_ohmic_prescription_))
      && (!strict_resistive_grmhd
      || !FullResistiveGRMHDEnabled() || !electric_imex_ars222_enabled_)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "Resistivity pulses require strict full-E evolution with imex_ars222."
        << std::endl;
    ATHENA_ERROR(msg);
  }
  if (eta_radial_probe_
      && (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") != 0
      || (!ideal_ohmic_prescription_ && !eta_anom_use_stage_conduction_current))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_radial_probe requires Kerr-Schild radius and same-stage "
        << "conduction-current closure." << std::endl;
    ATHENA_ERROR(msg);
  }

  if (charge_damp_kappa < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "charge_damp_kappa must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_clean_kappa < 0.0 || electric_clean_ch < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_clean_kappa and electric_clean_ch must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_boundary_buffer < 0 || electric_emf_boundary_buffer < 0
      || electric_emf_x1_boundary_buffer < 0 || electric_emf_polar_buffer < 0
      || electric_corner_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_boundary_buffer, electric_emf_boundary_buffer, "
        << "electric_emf_x1_boundary_buffer, electric_emf_polar_buffer, and "
        << "electric_corner_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_rho_floor_factor < 0.0 || electric_pgas_floor_factor < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_rho_floor_factor and electric_pgas_floor_factor must be "
        << ">= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_beta_lock < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_beta_lock must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_partial_velocity_damp < 0.0 || electric_partial_velocity_damp > 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_partial_velocity_damp must be in [0, 1]." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_partial_old_blend < 0.0 || electric_partial_old_blend > 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_partial_old_blend must be in [0, 1]." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_corner_rho_cap_factor < 1.0 || electric_corner_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_corner_rho_cap_factor and electric_corner_pgas_cap_factor "
        << "must be >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_inner_x1_pgas_cap_factor != 0.0
      && electric_inner_x1_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_inner_x1_pgas_cap_factor must be 0 or >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_inner_x1_neighbor_pgas_cap_factor != 0.0
      && electric_inner_x1_neighbor_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_inner_x1_neighbor_pgas_cap_factor must be 0 or >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_inner_x1_neighbor_beta_min < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_inner_x1_neighbor_beta_min must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_polar_pgas_cap_factor != 0.0
      && electric_active_x1_polar_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_polar_pgas_cap_factor must be 0 or >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_highbeta_pgas_cap_factor != 0.0
      && electric_active_x1_highbeta_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_highbeta_pgas_cap_factor must be 0 or >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_highbeta_beta_min < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_highbeta_beta_min must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_neighbor_pgas_cap_factor != 0.0
      && electric_active_x1_neighbor_pgas_cap_factor < 1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_neighbor_pgas_cap_factor must be 0 or >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_neighbor_beta_min < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_neighbor_beta_min must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_corner_u12_damp_factor < 0.0 || electric_corner_u12_damp_factor > 1.0
      || electric_corner_u3_factor < 0.0
      || electric_inner_x1_neighbor_u12_damp_factor < -1.0
      || electric_inner_x1_neighbor_u12_damp_factor > 1.0
      || electric_inner_x1_neighbor_u3_factor < -1.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_corner_u12_damp_factor must be in [0,1], "
        << "electric_corner_u3_factor must be >= 0, and "
        << "electric_inner_x1_neighbor_[u12_damp_factor,u3_factor] must be -1 "
        << "or non-negative "
        << "(with u12_damp_factor also <= 1)." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_inner_x1_cap_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_inner_x1_cap_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_inner_x1_neighbor_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_inner_x1_neighbor_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_polar_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_polar_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_highbeta_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_highbeta_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_active_x1_neighbor_buffer < 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_active_x1_neighbor_buffer must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_recovery_iterations < 1) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_recovery_iterations must be >= 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_imex_coupling_iterations < 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_imex_coupling_iterations must be >= 2." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_recovery_tol < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_recovery_tol must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (electric_imex_coupling_tol < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "electric_imex_coupling_tol must be >= 0." << std::endl;
    ATHENA_ERROR(msg);
  }
  if (strict_resistive_grmhd
      && !(electric_recovery_tol > static_cast<Real>(0.0)
           && electric_recovery_tol < electric_imex_coupling_tol)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "strict_resistive_grmhd requires 0 < electric_recovery_tol < "
        << "electric_imex_coupling_tol so the nested primitive/Ohm solves "
        << "cannot set the outer IMEX residual floor." << std::endl;
    ATHENA_ERROR(msg);
  }

  if ((eta_ohm_anom > 0.0) && (eta_alpha_width <= 0.0)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FieldDiffusion" << std::endl
        << "eta_alpha_width must be > 0 when eta_ohm_anom is enabled." << std::endl;
    ATHENA_ERROR(msg);
  }

  if ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0)
      || (eta_hall != 0.0) || (eta_ad != 0.0)
      || ElectricStageTableauIMEXEnabled()) {
    field_diffusion_defined = true;
#if GENERAL_RELATIVITY
    if (CovariantElectricEvolutionEnabled() && NGHOST < 2) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Covariant current and Maxwell stencils require NGHOST >= 2; "
          << "configured NGHOST=" << NGHOST << "." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (CovariantElectricEvolutionEnabled()
        && (pmb->block_size.nx1 < 3
            || (pmb->block_size.nx2 > 1 && pmb->block_size.nx2 < 3)
            || (pmb->block_size.nx3 > 1 && pmb->block_size.nx3 < 3))) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Covariant physical-boundary current stencils require at least "
          << "three active cells in every non-degenerate MeshBlock direction."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    if (CovariantElectricEvolutionEnabled() && pmb->pmy_mesh->multilevel) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Covariant electric evolution does not yet implement conservative "
          << "coarse/fine flux correction and prolongation; mesh refinement is "
          << "therefore unsupported." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (CovariantElectricEvolutionEnabled() && pmb->pmy_mesh->shear_periodic) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Covariant electric evolution does not yet implement shearing-box "
          << "remap for electric, charge, and conduction-current state."
          << std::endl;
      ATHENA_ERROR(msg);
    }
    const bool unsupported_x2_user = pmb->block_size.nx2 > 1
        && (pmb->pbval->block_bcs[BoundaryFace::inner_x2] == BoundaryFlag::user
            || pmb->pbval->block_bcs[BoundaryFace::outer_x2] == BoundaryFlag::user);
    const bool unsupported_x3_user = pmb->block_size.nx3 > 1
        && (pmb->pbval->block_bcs[BoundaryFace::inner_x3] == BoundaryFlag::user
            || pmb->pbval->block_bcs[BoundaryFace::outer_x3] == BoundaryFlag::user);
    if (CovariantElectricEvolutionEnabled()
        && (unsupported_x2_user || unsupported_x3_user)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Covariant electric evolution implements custom electric, charge, "
          << "cleaning, and current ghost fills only for x1 user boundaries; "
          << "x2/x3 BoundaryFlag::user is unsupported." << std::endl;
      ATHENA_ERROR(msg);
    }
#endif
    // Allocate memory for scratch vectors
    etaB.NewAthenaArray(3, nc3, nc2, nc1);
    e_oa.x1e.NewAthenaArray(nc3+1, nc2+1, nc1);
    e_oa.x2e.NewAthenaArray(nc3+1, nc2, nc1+1);
    e_oa.x3e.NewAthenaArray(nc3, nc2+1, nc1+1);
    e_h.x1e.NewAthenaArray(nc3+1, nc2+1, nc1);
    e_h.x2e.NewAthenaArray(nc3+1, nc2, nc1+1);
    e_h.x3e.NewAthenaArray(nc3, nc2+1, nc1+1);
    pflux.x1f.NewAthenaArray(nc3, nc2, nc1+1);
    pflux.x2f.NewAthenaArray(nc3, nc2+1, nc1);
    pflux.x3f.NewAthenaArray(nc3+1, nc2, nc1);

    jfx.NewAthenaArray(3, nc3+1, nc2+1, nc1+1);
    jfy.NewAthenaArray(3, nc3+1, nc2+1, nc1+1);
    jfz.NewAthenaArray(3, nc3+1, nc2+1, nc1+1);
    jcc.NewAthenaArray(3, nc3+1, nc2+1, nc1+1);
    eta_tot_.NewAthenaArray(nc1);
    bmag_.NewAthenaArray(nc3, nc2, nc1);
    if (CovariantElectricEvolutionEnabled()) {
      jcon_cc.NewAthenaArray(3, nc3, nc2, nc1);
      jcon_sq_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_trigger_alpha_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_trigger_smooth_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_cap_ratio_cc.NewAthenaArray(nc3, nc2, nc1);
      rhoe_cc.NewAthenaArray(nc3, nc2, nc1);
      rhoe_gauss_cc.NewAthenaArray(nc3, nc2, nc1);
      rhoe_evolved_.NewAthenaArray(1, nc3, nc2, nc1);
      rhoe_evolved1_.NewAthenaArray(1, nc3, nc2, nc1);
      rhoe_evolved2_.NewAthenaArray(1, nc3, nc2, nc1);
      rhoe_evolved0_.NewAthenaArray(1, nc3, nc2, nc1);
      rhoe_fl_div_.NewAthenaArray(1, nc3, nc2, nc1);
      psi_cc_.NewAthenaArray(1, nc3, nc2, nc1);
      psi1_.NewAthenaArray(1, nc3, nc2, nc1);
      psi2_.NewAthenaArray(1, nc3, nc2, nc1);
      psi0_.NewAthenaArray(1, nc3, nc2, nc1);
      psi_fl_div_.NewAthenaArray(1, nc3, nc2, nc1);
      charge_flux_[X1DIR].NewAthenaArray(nc3+1, nc2+1, nc1+1);
      charge_flux_[X2DIR].NewAthenaArray(nc3+1, nc2+1, nc1+1);
      charge_flux_[X3DIR].NewAthenaArray(nc3+1, nc2+1, nc1+1);
      etarget_cc_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_stage_state_prev_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_stage_u_prev_.NewAthenaArray(3, nc3, nc2, nc1);
      if (eta_anom_use_total_inertia) {
        // Derived stage scratch only: it is rebuilt after every C2P call and is
        // intentionally absent from MeshBlock migration and restart layouts.
        electric_stage_wgas_prev_.NewAthenaArray(nc3, nc2, nc1);
      }
      if (eta_anom_rho_crit > static_cast<Real>(0.0)) {
        // Same-state constitutive scratch, rebuilt after every C2P trial.
        electric_stage_rho_prev_.NewAthenaArray(nc3, nc2, nc1);
      }
      if (eta_anom_pgas_crit > static_cast<Real>(0.0)) {
        // Same-state constitutive scratch, rebuilt after every C2P trial.
        electric_stage_pgas_prev_.NewAthenaArray(nc3, nc2, nc1);
      }
      electric_explicit_u_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_explicit_rhoe_.NewAthenaArray(nc3, nc2, nc1);
      electric_stage_rhs_prev_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_stage_rhs_curr_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_stage_src_prev_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_stage_src_curr_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_ssp2_rhs_first_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_ssp2_rhs_second_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_ssp2_stiff_first_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_ssp2_stiff_second_.NewAthenaArray(3, nc3, nc2, nc1);
      electric_ssp2_base_.NewAthenaArray(3, nc3, nc2, nc1);
      // Four slots preserve restart/scratch compatibility. The strict
      // current-triggered closure analytically eliminates eta and uses the
      // first three orthonormal electric components.
      electric_coupling_input_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_residual_prev_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_state_prev_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_inverse_jacobian_.NewAthenaArray(16, nc3, nc2, nc1);
      electric_coupling_history_valid_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_best_state_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_best_residual_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_best_step_.NewAthenaArray(4, nc3, nc2, nc1);
      electric_coupling_best_prim_.NewAthenaArray(NHYDRO, nc3, nc2, nc1);
      electric_coupling_best_norm_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_trial_scale_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_trust_radius_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_best_valid_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_cons_before_.NewAthenaArray(NHYDRO, nc3, nc2, nc1);
      electric_stage_eta_prev_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_eta_trial_.NewAthenaArray(nc3, nc2, nc1);
      electric_coupling_eta_simultaneous_.NewAthenaArray(nc3, nc2, nc1);
      electric_stage_eta_reference_.NewAthenaArray(nc3, nc2, nc1);
      electric_relax_weight_cc_.NewAthenaArray(nc3, nc2, nc1);
      electric_stage_cons_tmp_.NewAthenaArray(NHYDRO, nc3, nc2, nc1);
      electric_stage_prim_tmp_.NewAthenaArray(NHYDRO, nc3, nc2, nc1);
      electric_clean_fl_div_.NewAthenaArray(3, nc3, nc2, nc1);
      eideal_cc_.NewAthenaArray(3, nc3, nc2, nc1);
      sqrtg_cc_.NewAthenaArray(nc3, nc2, nc1);
      lapse_cc_.NewAthenaArray(nc3, nc2, nc1);
      rhoe_gauss_diag_dens_.NewAthenaArray(nc3, nc2, nc1);
      charge_dflx_.NewAthenaArray(nc1);
    }

    if (ideal_ohmic_prescription_) {
      // Ideal-E closure state consumed by OhmicEMF, histories and outputs.
      // It is rebuilt from the primitive state at every diffusion call.
      jcon_cc.NewAthenaArray(3, nc3, nc2, nc1);
      jcon_sq_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_trigger_alpha_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_trigger_smooth_cc.NewAthenaArray(nc3, nc2, nc1);
      eta_cap_ratio_cc.NewAthenaArray(nc3, nc2, nc1);
      rhoe_cc.NewAthenaArray(nc3, nc2, nc1);
      rhoe_gauss_cc.NewAthenaArray(nc3, nc2, nc1);
      eideal_cc_.NewAthenaArray(3, nc3, nc2, nc1);
      sqrtg_cc_.NewAthenaArray(nc3, nc2, nc1);
      lapse_cc_.NewAthenaArray(nc3, nc2, nc1);
    }

    jedge_.x1e.NewAthenaArray(nc3+1, nc2+1, nc1);
    jedge_.x2e.NewAthenaArray(nc3+1, nc2, nc1+1);
    jedge_.x3e.NewAthenaArray(nc3, nc2+1, nc1+1);

    face_area_.NewAthenaArray(nc1);
    face_area_p1_.NewAthenaArray(nc1);
    edge_length_.NewAthenaArray(nc1);
    edge_length_m1_.NewAthenaArray(nc1);
    cell_volume_.NewAthenaArray(nc1);
    dx1_.NewAthenaArray(nc1);
    dx2_.NewAthenaArray(nc1);
    dx3_.NewAthenaArray(nc1);
    if (GENERAL_RELATIVITY) {
      g_.NewAthenaArray(NMETRIC, nc1+1);
      gi_.NewAthenaArray(NMETRIC, nc1+1);
    }

    if (CovariantElectricEvolutionEnabled()) {
      pmb->RegisterMeshBlockData(rhoe_evolved_);
      pmb->RegisterMeshBlockData(psi_cc_);
      // Full IMEX charge transport and the strict trigger consume the latest
      // solved DIRK-stage current. The last implicit abscissa is c=1, so this
      // is also the AP final-time closure retained between timesteps. Preserve
      // every stored closure quantity read by history/UOV diagnostics so an
      // output immediately after same-level load balancing remains
      // observational and does not depend on which blocks migrated. Restart
      // v2 separately serializes the constitutive current and its validity;
      // other derived closure arrays are rebuilt during restart initialization.
      if (FullResistiveGRMHDEnabled()) {
        pmb->RegisterMeshBlockData(jcon_cc);
        pmb->RegisterMeshBlockData(jcon_sq_cc);
        pmb->RegisterMeshBlockData(rhoe_cc);
        pmb->RegisterMeshBlockData(etaB);
        pmb->RegisterMeshBlockData(eta_trigger_alpha_cc);
        pmb->RegisterMeshBlockData(eta_trigger_smooth_cc);
        pmb->RegisterMeshBlockData(eta_cap_ratio_cc);
        pmb->RegisterMeshBlockData(etarget_cc_);
        pmb->RegisterMeshBlockData(electric_relax_weight_cc_);
      }
      psi_cc_.ZeroClear();
      psi1_.ZeroClear();
      psi2_.ZeroClear();
      psi0_.ZeroClear();
      psi_fl_div_.ZeroClear();
      jcon_cc.ZeroClear();
      jcon_sq_cc.ZeroClear();
      lapse_cc_.ZeroClear();
      rhoe_gauss_diag_dens_.ZeroClear();
      electric_relax_weight_cc_.ZeroClear();
      electric_clean_fl_div_.ZeroClear();
      electric_ssp2_rhs_first_.ZeroClear();
      electric_ssp2_rhs_second_.ZeroClear();
      electric_ssp2_stiff_first_.ZeroClear();
      electric_ssp2_stiff_second_.ZeroClear();
      electric_ssp2_base_.ZeroClear();
      electric_coupling_input_.ZeroClear();
      electric_coupling_residual_prev_.ZeroClear();
      electric_coupling_state_prev_.ZeroClear();
      electric_coupling_inverse_jacobian_.ZeroClear();
      electric_coupling_history_valid_.ZeroClear();
      electric_coupling_best_state_.ZeroClear();
      electric_coupling_best_residual_.ZeroClear();
      electric_coupling_best_step_.ZeroClear();
      electric_coupling_best_prim_.ZeroClear();
      electric_coupling_best_norm_.ZeroClear();
      electric_coupling_trial_scale_.ZeroClear();
      electric_coupling_trust_radius_.ZeroClear();
      electric_coupling_best_valid_.ZeroClear();
      electric_coupling_cons_before_.ZeroClear();
      electric_coupling_eta_trial_.ZeroClear();
      electric_coupling_eta_simultaneous_.ZeroClear();
      electric_stage_eta_reference_.ZeroClear();
    }

    if (pmb->pmy_mesh->FieldDiffusivity_ == nullptr)
      CalcMagDiffCoeff_ = ConstDiffusivity;
    else
      CalcMagDiffCoeff_ = pmb->pmy_mesh->FieldDiffusivity_;
  }

  if (field_diffusion_defined) {
#if GENERAL_RELATIVITY
    if ((((eta_ohm == 0.0) && (eta_ohm_anom == 0.0))
         && !ElectricStageTableauIMEXEnabled())
        || (eta_hall != 0.0) || (eta_ad != 0.0)) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "In GR only Ohmic resistivity is supported." << std::endl;
      ATHENA_ERROR(msg);
    }
#else
    if (eta_ohm_anom != 0.0) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Anomalous Ohmic model is currently supported only in GR." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (RELATIVISTIC_DYNAMICS) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << "Diffusion is incompatibile with relativistic dynamics" << std::endl;
      ATHENA_ERROR(msg);
    }
#endif
  }
  ResetRecoveryDiagnostics();
  // These diagnostics span the lifetime of the MeshBlock.  In particular,
  // temporary primitive recoveries inside an IMEX stage must not erase them.
  diag_recovery_admissibility_count = 0.0;
  diag_recovery_admissibility_cell_count = 0.0;
  diag_recovery_admissibility_material_count = 0.0;
  diag_recovery_admissibility_eulerian_energy_sum = 0.0;
  diag_recovery_admissibility_relative_max = 0.0;
  diag_recovery_admissibility_floor_ratio_max = 0.0;
  diag_imex_coupling_iterations_max = 0.0;
  diag_imex_coupling_quasinewton_count = 0.0;
  diag_imex_coupling_step_ratio_max = 0.0;
  diag_imex_coupling_rejection_count = 0.0;
  diag_imex_coupling_residual_max = 0.0;
}

void FieldDiffusion::MarkLegacyIdealRestartImported() {
  if (!LegacyIdealRestartImportEnabled()) return;

  // The legacy payload contains only the native ideal-GRMHD state. Leave no
  // uninitialized full-E degree of freedom before Mesh::Initialize constructs
  // the ideal Maxwell handoff from the restored primitives and face-centered B.
  Field *pf = pmy_block->pfield;
  pf->ecc.ZeroClear();
  pf->ecc1.ZeroClear();
  pf->ecc_fl_div.ZeroClear();
  rhoe_cc.ZeroClear();
  rhoe_gauss_cc.ZeroClear();
  rhoe_evolved_.ZeroClear();
  rhoe_evolved1_.ZeroClear();
  rhoe_evolved2_.ZeroClear();
  rhoe_evolved0_.ZeroClear();
  rhoe_fl_div_.ZeroClear();
  psi_cc_.ZeroClear();
  psi1_.ZeroClear();
  psi2_.ZeroClear();
  psi0_.ZeroClear();
  psi_fl_div_.ZeroClear();
  jcon_cc.ZeroClear();
  jcon_sq_cc.ZeroClear();
  electric_initialized_ = false;
  charge_initialized_ = false;
  stage_conduction_current_initialized_ = false;
  legacy_ideal_restart_imported_ = true;
}


//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::CalcDiffusionEMF
//! \brief Calculate diffusion EMF(Ohmic & Ambipolar for now)

void FieldDiffusion::CalcDiffusionEMF(FaceField &bi, const AthenaArray<Real> &bc,
                                      EdgeField &e) {
  Field *pf = pmy_block->pfield;
  Hydro *ph = pmy_block->phydro;

  const bool full_e_imex = FullResistiveGRMHDEnabled();
  if ((eta_ohm == 0.0) && (eta_ohm_anom == 0.0) && (eta_ad == 0.0)
      && !full_e_imex) {
    return;
  }

  CalcCurrent(bi);
  SetDiffusivity(ph->w, pf->bcc);
  if (full_e_imex) CacheIMEXExplicitStage(pf->ecc, ph->w);
  if (CovariantElectricEvolutionEnabled() && !full_e_imex) {
    CalculateChargeFluxes();
  }
  ClearEMF(e_oa);
  if (full_e_imex) {
    // Full resistive GRMHD evolves E with Ampere. The legacy non-ideal MHD
    // e_oa/Poynting path belongs to stiff-limit induction and would double
    // count Ohmic transport while leaving Faraday on the independent E field.
    pflux.x1f.ZeroClear();
    pflux.x2f.ZeroClear();
    pflux.x3f.ZeroClear();
    return;
  }
  if ((eta_ohm != 0.0) || (eta_ohm_anom != 0.0)) OhmicEMF(bi, bc, e_oa);
  if (eta_ad != 0.0) AmbipolarEMF(bi, bc, e_oa);

  // calculate the Poynting flux pflux and add to energy flux in Hydro class
  if (NON_BAROTROPIC_EOS && DiffusiveEnergyFluxEnabled()) PoyntingFlux(e_oa, bc);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::AddEMF(EdgeField &e_src, EdgeField &e_des)
//! \brief Add source EMF to destination EMF

void FieldDiffusion::AddEMF(const EdgeField &e_src, EdgeField &e_des) {
  int size1 = e_src.x1e.GetSize();
  int size2 = e_src.x2e.GetSize();
  int size3 = e_src.x3e.GetSize();

#pragma omp simd
  for (int i=0; i<size1; ++i)
    e_des.x1e(i) += e_src.x1e(i);

#pragma omp simd
  for (int i=0; i<size2; ++i)
    e_des.x2e(i) += e_src.x2e(i);

#pragma omp simd
  for (int i=0; i<size3; ++i)
    e_des.x3e(i) += e_src.x3e(i);

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::ClearEMF(EdgeField &e)
//! \brief Clear EMF

// TODO(felker): move out of FieldDiffusion class. Completely general operation
void FieldDiffusion::ClearEMF(EdgeField &e) {
  e.x1e.ZeroClear();
  e.x2e.ZeroClear();
  e.x3e.ZeroClear();
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::SetDiffusivity
//! \brief Set magnetic diffusion coefficients

void FieldDiffusion::SetDiffusivity(const AthenaArray<Real> &w,
                                    const AthenaArray<Real> &bc) {
  MeshBlock *pmb = pmy_block;
  // CalcCurrent defines cell-centered J on one ghost layer.  The Maxwell PLM
  // reconstruction separately retains NGHOST layers of E and B. C2P also
  // needs the ideal/full-E branch in the second ghost layer; its accepted eta
  // is supplied by boundary exchange, without extending the current stencil.
  const int closure_nghost =
      (FullResistiveGRMHDEnabled() || ideal_ohmic_prescription_) ? 1 : NGHOST;
  int il = pmb->is - closure_nghost; int jl = pmb->js; int kl = pmb->ks;
  int iu = pmb->ie + closure_nghost; int ju = pmb->je; int ku = pmb->ke;
  // Before the independent electric field exists, its ghost state cannot
  // define a centered Gauss stencil.  Once E has been initialized, Mesh::
  // Initialize synchronizes it before the definitive fresh-start charge
  // reconstruction, so charge initialization itself may use one ghost layer.
  // Ordinary magnetic diffusion has no independent electric/charge state.
  // Its edge EMFs always need diffusivities in the magnetic ghost cells.
  if (CovariantElectricEvolutionEnabled()
      && (!electric_initialized_
          || (!FullResistiveGRMHDEnabled() && !charge_initialized_))) {
    il = pmb->is; iu = pmb->ie;
    jl = pmb->js; ju = pmb->je;
    kl = pmb->ks; ku = pmb->ke;
  }
  if (pmb->pmy_mesh->f2) {
    jl -= closure_nghost; ju += closure_nghost;
  }
  if (pmb->pmy_mesh->f3) {
    kl -= closure_nghost; ku += closure_nghost;
  }

  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
#if GENERAL_RELATIVITY
      pmb->pcoord->CellMetric(k, j, il, iu, g_, gi_);
#pragma omp simd
      for (int i=il; i<=iu; ++i) {
        const Real b1 = bc(IB1, k, j, i);
        const Real b2 = bc(IB2, k, j, i);
        const Real b3 = bc(IB3, k, j, i);
        const Real Bsq = g_(I11, i) * b1 * b1 + 2.0 * g_(I12, i) * b1 * b2
                       + 2.0 * g_(I13, i) * b1 * b3 + g_(I22, i) * b2 * b2
                       + 2.0 * g_(I23, i) * b2 * b3 + g_(I33, i) * b3 * b3;
        bmag_(k, j, i) = std::sqrt(std::max(Bsq, static_cast<Real>(0.0)));
      }
#else
#pragma omp simd
      for (int i=il; i<=iu; ++i) {
        const Real Bsq = SQR(bc(IB1, k, j, i)) + SQR(bc(IB2, k, j, i))
                       + SQR(bc(IB3, k, j, i));
        bmag_(k, j, i) = std::sqrt(Bsq);
      }
#endif
    }
  }
  // set diffusivities
  CalcMagDiffCoeff_(this, pmb, w, bmag_, il, iu, jl, ju, kl, ku);
  if (FullResistiveGRMHDEnabled()) {
    // Athena++ physical boundaries guarantee face ghost slabs, but not cells
    // outside two or three physical faces simultaneously.  No finite-volume
    // face stencil in the Maxwell-Ohm path consumes those codimension-2/3
    // corners.  Keep them finite rather than evaluating the local closure from
    // undefined corner primitives supplied by a problem generator.
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        for (int i = il; i <= iu; ++i) {
          int outside_directions = (i < pmb->is || i > pmb->ie) ? 1 : 0;
          if (pmb->pmy_mesh->f2 && (j < pmb->js || j > pmb->je)) {
            ++outside_directions;
          }
          if (pmb->pmy_mesh->f3 && (k < pmb->ks || k > pmb->ke)) {
            ++outside_directions;
          }
          if (outside_directions < 2) continue;
          etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i) = 0.0;
          etaB(FieldDiffusion::DiffProcess::hall, k, j, i) = 0.0;
          etaB(FieldDiffusion::DiffProcess::ambipolar, k, j, i) = 0.0;
          eta_trigger_alpha_cc(k, j, i) = 0.0;
          eta_trigger_smooth_cc(k, j, i) = 0.0;
          eta_cap_ratio_cc(k, j, i) = 1.0;
          etarget_cc_(IB1, k, j, i) = 0.0;
          etarget_cc_(IB2, k, j, i) = 0.0;
          etarget_cc_(IB3, k, j, i) = 0.0;
        }
      }
    }
  }
  if (CovariantElectricEvolutionEnabled()) {
    UpdateElectricRelaxationWeights(w, il, iu, jl, ju, kl, ku);
  }

  return;
}

void FieldDiffusion::UpdateElectricRelaxationWeights(const AthenaArray<Real> &w,
                                                     const int il, const int iu,
                                                     const int jl, const int ju,
                                                     const int kl, const int ku) {
  if (!field_diffusion_defined) return;
  const bool use_ap_weight = FullResistiveGRMHDEnabled()
      && electric_stage_state_relax_weight_ > 0.0;
  const Real implicit_dt = electric_stage_state_relax_weight_
                         * pmy_block->pmy_mesh->dt;
  Coordinates *pco = pmy_block->pcoord;
  const AthenaArray<Real> &bcc = pmy_block->pfield->bcc;

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#if GENERAL_RELATIVITY
      pco->CellMetric(k, j, il, iu, g_, gi_);
#endif
      for (int i = il; i <= iu; ++i) {
        const Real eta_raw =
            etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i);
        if (!std::isfinite(eta_raw) || eta_raw < 0.0) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FieldDiffusion" << std::endl
              << "The local covariant Ohmic resistivity must be finite and >= 0; "
              << "got eta=" << eta_raw << " in MeshBlock gid="
              << pmy_block->gid << " at (k,j,i)=(" << k << "," << j << ","
              << i << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
        Real weight = 0.0;
        if (use_ap_weight && implicit_dt > static_cast<Real>(0.0)) {
          const Real eta = eta_raw;
          // eta=0 also marks the ideal physical-boundary closure.  Do not
          // inspect primitive/B ghost data there because a problem generator
          // need not define centered-current corner states outside the domain.
          if (eta <= static_cast<Real>(0.0)) {
            weight = 1.0;
          } else {
            const bool active = UseResistiveEvolutionState(
                bcc, k, j, i, w(IDN, k, j, i), w(IPR, k, j, i));
            if (!active) {
              electric_relax_weight_cc_(k, j, i) = 1.0;
              continue;
            }
            const Real uu1 = w(IVX, k, j, i);
            const Real uu2 = w(IVY, k, j, i);
            const Real uu3 = w(IVZ, k, j, i);
            Real alpha = 1.0;
            Real gamma = 1.0;
#if GENERAL_RELATIVITY
            const Real usq = g_(I11, i) * SQR(uu1) + 2.0 * g_(I12, i) * uu1 * uu2
                           + 2.0 * g_(I13, i) * uu1 * uu3 + g_(I22, i) * SQR(uu2)
                           + 2.0 * g_(I23, i) * uu2 * uu3 + g_(I33, i) * SQR(uu3);
            gamma = std::sqrt(1.0 + std::max(usq, static_cast<Real>(0.0)));
            alpha = std::sqrt(-1.0 / gi_(I00, i));
#else
            gamma = std::sqrt(1.0 + SQR(uu1) + SQR(uu2) + SQR(uu3));
#endif
            const Real relaxation_time = implicit_dt * alpha * gamma;
            // Match the diagonal DIRK amplification without forming a
            // potentially overflowing lambda=relaxation_time/eta.
            weight = relaxation_time / (relaxation_time + eta);
          }
        }
        electric_relax_weight_cc_(k, j, i) = std::min(
            std::max(weight, static_cast<Real>(0.0)), static_cast<Real>(1.0));
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::AddPoyntingFlux
//! \brief Add Poynting flux to the hydro energy flux

void FieldDiffusion::AddPoyntingFlux(FaceField &p_src) {
  MeshBlock *pmb = pmy_block;
  AthenaArray<Real> &x1flux = pmb->phydro->flux[X1DIR];
  AthenaArray<Real> &x2flux = pmb->phydro->flux[X2DIR];
  AthenaArray<Real> &x3flux = pmb->phydro->flux[X3DIR];
  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;

  AthenaArray<Real> &f1 = p_src.x1f, &f2 = p_src.x2f, &f3 = p_src.x3f;

  // 1D update:
  // IEN is the conserved energy component (including GR's T^0_0 formulation).
  if (pmb->block_size.nx2 == 1) {
#pragma omp simd
    for (int i=is; i<=ie+1; ++i) {
      x1flux(IEN,ks,js,i) += f1(ks,js,i);
    }
    return;
  }

  // 2D update:
  if (pmb->block_size.nx3 == 1) {
    for (int j=js; j<=je; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        x1flux(IEN,ks,j,i) += f1(ks,j,i);
      }
#pragma omp simd
      for (int i=is; i<=ie; ++i) {
        x2flux(IEN,ks,j,i) += f2(ks,j,i);
      }
    }
#pragma omp simd
    for (int i=is; i<=ie; ++i) {
      x2flux(IEN,ks,je+1,i) += f2(ks,je+1,i);
    }
    return;
  }

  // 3D update:
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
#pragma omp simd
      for (int i=is; i<=ie+1; ++i) {
        x1flux(IEN,k,j,i) += f1(k,j,i);
      }
#pragma omp simd
      for (int i=is; i<=ie; ++i) {
        x2flux(IEN,k,j,i) += f2(k,j,i);
        x3flux(IEN,k,j,i) += f3(k,j,i);
      }
    }
#pragma omp simd
    for (int i=is; i<=ie; ++i) {
      x2flux(IEN,k,je+1,i) += f2(k,je+1,i);
    }
  }
  for (int j=js; j<=je; ++j) {
#pragma omp simd
    for (int i=is; i<=ie; ++i) {
      x3flux(IEN,ke+1,j,i) += f3(ke+1,j,i);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void FieldDiffusion::NewDiffusionDt
//! \brief Get the non-ideal MHD timestep

void FieldDiffusion::NewDiffusionDt(Real &dt_oa, Real &dt_h) {
  MeshBlock *pmb = pmy_block;
  if (FullResistiveGRMHDEnabled()) {
    // The full path advances Maxwell fluxes hyperbolically and treats the
    // local Ohm source implicitly.  Its legacy explicit diffusion EMF is
    // disabled, so a parabolic dx^2/eta timestep restriction is inapplicable.
    dt_oa = std::numeric_limits<Real>::max();
    dt_h = std::numeric_limits<Real>::max();
    return;
  }
  const bool f2 = pmb->pmy_mesh->f2;
  const bool f3 = pmb->pmy_mesh->f3;

  int is = pmb->is; int js = pmb->js; int ks = pmb->ks;
  int ie = pmb->ie; int je = pmb->je; int ke = pmb->ke;

  Real fac_oa, fac_h;
  if (f3 ) { // 3D
    fac_oa = 1.0/6.0;
  } else {
    if (f2) { // 2D
      fac_oa = 0.25;
    } else { // 1D
      fac_oa = 0.5;
    }
  }

  if (f2)
    fac_h = 1.0;
  else
    fac_h = 0.5;
  Real real_max = std::numeric_limits<Real>::max();
  dt_oa = real_max;
  dt_h  = real_max;

  AthenaArray<Real> &eta_t = eta_tot_;
  AthenaArray<Real> &len = dx1_, &dx2 = dx2_, &dx3 = dx3_;

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
#pragma omp simd
      for (int i=is; i<=ie; ++i) {
        eta_t(i) = 0.0;
      }
      if ((eta_ohm > 0.0) || (eta_ohm_anom > 0.0)) {
#pragma omp simd
        for (int i=is; i<=ie; ++i) {
          if (eta_ohm_anom > 0.0) {
            // Use conservative upper bound for nonlinear eta(J/B) model
            // to keep dt stable, including any full-amplitude radial probe.
            eta_t(i) += eta_ohm + eta_ohm_anom;
            if (eta_radial_probe_) {
              eta_t(i) += eta_probe_amplitude_ * eta_probe_weight_(i);
              if (eta_probe2_enabled_) {
                eta_t(i) += eta_probe2_amplitude_ * eta_probe2_weight_(i);
              }
            }
          } else {
            eta_t(i) += etaB(DiffProcess::ohmic,k,j,i);
          }
        }
      }
      if (eta_ad > 0.0) {
#pragma omp simd
        for (int i=is; i<=ie; ++i) {
          eta_t(i) += etaB(DiffProcess::ambipolar,k,j,i);
        }
      }
      pmb->pcoord->CenterWidth1(k, j, is, ie, len);
      pmb->pcoord->CenterWidth2(k, j, is, ie, dx2);
      pmb->pcoord->CenterWidth3(k, j, is, ie, dx3);
#pragma omp simd
      for (int i=is; i<=ie; ++i) {
        len(i) = (f2) ? std::min(len(i), dx2(i)):len(i);
        len(i) = (f3) ? std::min(len(i), dx3(i)):len(i);
      }
      if ((eta_ohm > 0.0) || (eta_ohm_anom > 0.0) || (eta_ad > 0.0)) {
        for (int i=is; i<=ie; ++i)
          dt_oa = std::min(dt_oa, static_cast<Real>(
              fac_oa*SQR(len(i)) / (eta_t(i) + TINY_NUMBER)));
      }
      if (eta_hall > 0.0) {
        for (int i=is; i<=ie; ++i)
          dt_h = std::min(dt_h, static_cast<Real>(
              fac_h*SQR(len(i)) / (std::abs(etaB(DiffProcess::hall,k,j,i))
                                   + TINY_NUMBER)));
      }
    }
  }
  return;
}


Real FieldDiffusion::DensityFloorLocal(const int i) const {
  // Match EquationOfState::ConservedToPrimitive exactly. rho_min is the
  // coefficient of the radial floor, not a second position-independent floor.
  Real rho_floor_local = hydro_density_floor;
  if (hydro_rho_pow != 0.0) {
    rho_floor_local = std::max(rho_floor_local,
        hydro_rho_min * std::pow(pmy_block->pcoord->x1v(i), hydro_rho_pow));
  }
  return rho_floor_local;
}

Real FieldDiffusion::PressureFloorLocal(const int i) const {
  // Keep diagnostics and optional closure guards identical to the EOS floor.
  Real pgas_floor_local = hydro_pressure_floor;
  if (hydro_pgas_pow != 0.0) {
    pgas_floor_local = std::max(pgas_floor_local,
        hydro_pgas_min * std::pow(pmy_block->pcoord->x1v(i), hydro_pgas_pow));
  }
  return pgas_floor_local;
}

void FieldDiffusion::ResetRecoveryDiagnostics() {
  diag_inner_x1_neighbor_trigger_count = 0.0;
  diag_inner_x1_neighbor_loose_count = 0.0;
  diag_inner_x1_neighbor_max_ratio = 0.0;
  diag_recovery_target_count = 0.0;
  diag_recovery_ideal_count = 0.0;
  diag_recovery_nonconverged_count = 0.0;
  diag_recovery_failure_count = 0.0;
}

void FieldDiffusion::SetAnomalousEvaluationTime(Real time) {
  eta_time_envelope_ = (eta_sin2_pulse_ || eta_pulse_shape_ != "rectangle"
                        || eta_radial_probe_)
      ? PiecewiseSawtoothResistivityEnvelope(
          time, eta_pulse_start_, eta_pulse_end_, eta_pulse_shape_) : 1.0;
  eta_probe2_time_envelope_ = eta_probe2_enabled_
      ? SinSquaredResistivityEnvelope(time, eta_pulse2_start_, eta_pulse2_end_) : 0.0;
}

void FieldDiffusion::SetIMEXStageWeights(int stage, Real beta, Real delta,
                                        Real sbeta, Real ebeta) {
  const bool new_stage = (stage != electric_stage_index_);
  electric_stage_index_ = stage;
  electric_stage_beta_ = std::max(beta, static_cast<Real>(0.0));
  if (ElectricStageTableauIMEXEnabled()) {
    const int expected_stages = ElectricARS222IMEXEnabled() ? 2 : 4;
    if (stage < 1 || stage > expected_stages) {
      std::stringstream msg;
      msg << "### FATAL ERROR in FieldDiffusion" << std::endl
          << (ElectricARS222IMEXEnabled() ? "ARS(2,2,2)" : "SSP2(3,3,2)")
          << " requires exactly " << expected_stages
          << " Athena task stages; got stage=" << stage << "." << std::endl;
      ATHENA_ERROR(msg);
    }
    if (ElectricARS222IMEXEnabled()) {
      const Real gamma = static_cast<Real>(1.0)
          - static_cast<Real>(1.0) / std::sqrt(static_cast<Real>(2.0));
      electric_stage_implicit_weight_ = gamma;
      // ARS(2,2,2) is globally stiffly accurate: accepted U_n is the previous
      // gamma-diagonal state. Thus both F(U_n) and F(Y_2) carry the same local
      // equilibrium relaxation. Resetting the first weight to zero would make
      // eta->0+ discontinuous from eta=0 at every new time step.
      electric_stage_state_relax_weight_ = gamma;
    } else {
      const Real diagonal_weights[4] = {0.25, 0.25, 1.0 / 3.0, 0.0};
      const Real state_weights[4] = {0.0, 0.25, 0.25, 1.0 / 3.0};
      electric_stage_implicit_weight_ = diagonal_weights[stage - 1];
      // AP interface viscosity belongs to the state on which the explicit flux
      // is evaluated, not to the diagonal solve producing the next state.
      electric_stage_state_relax_weight_ = state_weights[stage - 1];
    }
    electric_stage_implicit_theta_ = 1.0;
  } else {
    electric_stage_implicit_weight_ =
        std::max(ebeta - sbeta, static_cast<Real>(0.0));
    electric_stage_state_relax_weight_ = electric_stage_implicit_weight_;
    const Real delta_clamped = std::min(std::max(delta, static_cast<Real>(0.0)),
                                        static_cast<Real>(1.0));
    electric_stage_implicit_theta_ = 0.5 * (1.0 + delta_clamped);
  }
  electric_stage_total_weight_ = std::max(electric_stage_beta_,
      electric_stage_implicit_weight_) * pmy_block->pmy_mesh->dt;
  electric_stage_resistive_update_done_ = false;
  if (new_stage) {
    psi_fl_div_.ZeroClear();
    electric_clean_fl_div_.ZeroClear();
    electric_stage_explicit_valid_ = false;
    electric_stage_base_valid_ = false;
    electric_stage_prim_valid_ = false;
    // The cache belongs to one explicit tableau abscissa.  SetDiffusivity is
    // called before CacheIMEXStageInput at the next Athena task stage, so a
    // still-valid flag here would make it evaluate Gauss' law from Y_(s-1)
    // instead of the current Y_s electric state.
    electric_stage_state_valid_ = false;
    electric_coupling_history_valid_.ZeroClear();
    electric_coupling_best_valid_.ZeroClear();
  }
  const bool first_main_stage = new_stage
      && (ElectricStageTableauIMEXEnabled()
          ? (stage == 1)
          : (sbeta <= static_cast<Real>(TINY_NUMBER)
             || delta >= static_cast<Real>(1.0 - 1.0e-12)));
  if (first_main_stage) {
    electric_stage_rhs_valid_ = false;
    electric_stage_eta_valid_ = false;
    electric_stage_prim_valid_ = false;
    electric_stage_state_valid_ = false;
    electric_stage_explicit_valid_ = false;
    electric_stage_base_valid_ = false;
    electric_ssp2_rhs_first_valid_ = false;
    electric_ssp2_rhs_second_valid_ = false;
    electric_ssp2_stiff_first_valid_ = false;
    electric_ssp2_stiff_second_valid_ = false;
  }
}

void FieldDiffusion::CacheIMEXExplicitStage(
    const AthenaArray<Real> &ecc_state, const AthenaArray<Real> &stage_prim) {
  if (!field_diffusion_defined || !FullResistiveGRMHDEnabled()) return;

  CacheIMEXStageInput(ecc_state);
  MeshBlock *pmb = pmy_block;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
#pragma omp simd
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        electric_explicit_u_(IB1, k, j, i) = stage_prim(IVX, k, j, i);
        electric_explicit_u_(IB2, k, j, i) = stage_prim(IVY, k, j, i);
        electric_explicit_u_(IB3, k, j, i) = stage_prim(IVZ, k, j, i);
        electric_explicit_rhoe_(k, j, i) = rhoe_cc(k, j, i);
      }
    }
  }
  ComputeElectricExplicitRHS(electric_stage_state_prev_, electric_stage_rhs_curr_);
  ComputeCleaningExplicitRHS();
  electric_stage_explicit_valid_ = true;
}

void FieldDiffusion::CacheIMEXStageInput(const AthenaArray<Real> &ecc_state) {
  if (!field_diffusion_defined || !ElectricStageTableauIMEXEnabled()) return;

  const Real effective_eta_anom = AnomalousCoefficient();
  MeshBlock *pmb = pmy_block;
  const int il = pmb->is - NGHOST;
  const int iu = pmb->ie + NGHOST;
  const int jl = pmb->pmy_mesh->f2 ? pmb->js - NGHOST : pmb->js;
  const int ju = pmb->pmy_mesh->f2 ? pmb->je + NGHOST : pmb->je;
  const int kl = pmb->pmy_mesh->f3 ? pmb->ks - NGHOST : pmb->ks;
  const int ku = pmb->pmy_mesh->f3 ? pmb->ke + NGHOST : pmb->ke;

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        electric_stage_state_prev_(IB1, k, j, i) = ecc_state(IB1, k, j, i);
        electric_stage_state_prev_(IB2, k, j, i) = ecc_state(IB2, k, j, i);
        electric_stage_state_prev_(IB3, k, j, i) = ecc_state(IB3, k, j, i);
      }
    }
  }
  electric_stage_state_valid_ = true;

  if (effective_eta_anom > static_cast<Real>(0.0)) {
    const Real eta_min = eta_ohm;
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          const Real eta_max = eta_ohm + AnomalousCoefficient(i);
          const Real eta_cached =
              std::abs(etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
          const Real eta_reference = std::min(
              std::max(eta_cached, eta_min), eta_max);
          electric_stage_eta_prev_(k, j, i) = eta_reference;
          electric_coupling_eta_trial_(k, j, i) = eta_reference;
          // Eta is algebraic. Eliminate it with the exact local Ohm/eta branch
          // solve, then iterate that branch with primitive recovery.
          electric_coupling_eta_simultaneous_(k, j, i) = 0.0;
          electric_coupling_trust_radius_(k, j, i) = 0.0;
          electric_stage_eta_reference_(k, j, i) = eta_reference;
        }
      }
    }
    electric_stage_eta_valid_ = true;
  }
}

Real FieldDiffusion::RefreshIMEXStageClosure(const AthenaArray<Real> &stage_prim) {
  if (!field_diffusion_defined || !ElectricStageTableauIMEXEnabled()) return 0.0;

  const Real effective_eta_anom = AnomalousCoefficient();
  MeshBlock *pmb = pmy_block;
  Field *pf = pmb->pfield;
  const int il = pmb->is;
  const int iu = pmb->ie;
  const int jl = pmb->js;
  const int ju = pmb->je;
  const int kl = pmb->ks;
  const int ku = pmb->ke;

  const bool compare_previous = electric_stage_prim_valid_;
  Real gamma_over_gamma_minus_one = 0.0;
  if (eta_anom_use_total_inertia) {
    const Real adiabatic_index = pmb->peos->GetGamma();
    gamma_over_gamma_minus_one = adiabatic_index
        / (adiabatic_index - static_cast<Real>(1.0));
  }
  Real max_velocity_delta = compare_previous ? 0.0
      : std::numeric_limits<Real>::infinity();
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#pragma omp simd reduction(max : max_velocity_delta)
      for (int i = il; i <= iu; ++i) {
        electric_stage_eta_prev_(k, j, i) = 0.0;
        // On the eta=0 ideal manifold primitive recovery uses Athena++'s
        // algebraically equivalent ideal-MHD stress and does not depend on an
        // independent electric iterate. Atmosphere floor changes in those
        // cells are therefore not a residual of the coupled full-E solve.
        const bool coupled_electric_cell = UseElectricHydroClosureCell(
            pf->bcc, k, j, i, stage_prim(IDN, k, j, i),
            stage_prim(IPR, k, j, i));
        if (compare_previous && coupled_electric_cell) {
          for (int n = 0; n < 3; ++n) {
            const Real old_u = electric_stage_u_prev_(IB1 + n, k, j, i);
            const Real new_u = stage_prim(IVX + n, k, j, i);
            const Real scale = std::max(static_cast<Real>(1.0),
                                        std::max(std::abs(old_u), std::abs(new_u)));
            max_velocity_delta = std::max(max_velocity_delta,
                                           std::abs(new_u - old_u) / scale);
          }
        }
        electric_stage_u_prev_(IB1, k, j, i) = stage_prim(IVX, k, j, i);
        electric_stage_u_prev_(IB2, k, j, i) = stage_prim(IVY, k, j, i);
        electric_stage_u_prev_(IB3, k, j, i) = stage_prim(IVZ, k, j, i);
        if (eta_anom_use_total_inertia) {
          // Gamma-law fluid enthalpy density rho*h = rho + Gamma*p/(Gamma-1).
          // This cache and electric_stage_u_prev_ come from the same C2P trial.
          electric_stage_wgas_prev_(k, j, i) = stage_prim(IDN, k, j, i)
              + gamma_over_gamma_minus_one * stage_prim(IPR, k, j, i);
        }
        if (eta_anom_rho_crit > static_cast<Real>(0.0)) {
          electric_stage_rho_prev_(k, j, i) = stage_prim(IDN, k, j, i);
        }
        if (eta_anom_pgas_crit > static_cast<Real>(0.0)) {
          electric_stage_pgas_prev_(k, j, i) = stage_prim(IPR, k, j, i);
        }
      }
    }
  }
  electric_stage_prim_valid_ = true;

  // For a current-triggered anomalous coefficient, eta is part of the local
  // nonlinear Ohm closure.  Save the coefficient used by the preceding
  // fixed-point iterate so convergence cannot be declared from E and u alone
  // while eta(j_perp) is still changing.
  const bool compare_anomalous_eta = strict_resistive_grmhd
      && effective_eta_anom > static_cast<Real>(0.0)
      && eta_anom_use_stage_conduction_current;
  if (compare_anomalous_eta) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd
        for (int i = il; i <= iu; ++i) {
          electric_stage_eta_prev_(k, j, i) =
              std::abs(etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
        }
      }
    }
  }

  CalcCurrent(pf->b);
  SetDiffusivity(stage_prim, pf->bcc);
  Real max_eta_delta = 0.0;
  if (compare_anomalous_eta) {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
#pragma omp simd reduction(max : max_eta_delta)
        for (int i = il; i <= iu; ++i) {
          const Real eta_scale_floor = std::max(
              std::abs(eta_ohm) + std::abs(AnomalousCoefficient(i)),
              static_cast<Real>(TINY_NUMBER));
          const Real old_eta = electric_stage_eta_prev_(k, j, i);
          const Real new_eta = std::abs(
              etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
          const Real scale = std::max(
              eta_scale_floor, std::max(old_eta, new_eta));
          const Real eta_delta = std::abs(new_eta - old_eta) / scale;
          electric_stage_eta_prev_(k, j, i) = eta_delta;
          max_eta_delta = std::max(max_eta_delta, eta_delta);
        }
      }
    }
  }
  last_imex_velocity_residual_ = max_velocity_delta;
  last_imex_eta_residual_ = max_eta_delta;
  // Charge is an explicit conservation law. Its face flux was evaluated from
  // the synchronized stage input in CalcDiffusionEMF; do not overwrite it with
  // the local post-hydro closure before MeshBlock boundary exchange.
  // Primitive velocity and eta changes between E trials are conditioning/step
  // diagnostics, not same-state equation residuals. C2P enforces its own strict
  // algebraic convergence. UpdateElectricField evaluates eta_model from every
  // E/primitive trial, and final stage acceptance rechecks that same state.
  return 0.0;
}

const AthenaArray<Real> &FieldDiffusion::HydroElectricField() const {
  return electric_hydro_use_target_field ? etarget_cc_ : pmy_block->pfield->ecc;
}

Real FieldDiffusion::ElectricRelaxationWeight(int k, int j, int i) const {
  if (!field_diffusion_defined || !ElectricStageTableauIMEXEnabled()) return 0.0;
  if ((eta_ohm == 0.0) && (eta_ohm_anom == 0.0)
      && (eta_hall == 0.0) && (eta_ad == 0.0)) {
    return 1.0;
  }
  const int il = pmy_block->is - NGHOST;
  const int iu = pmy_block->ie + NGHOST;
  const int jl = pmy_block->pmy_mesh->f2 ? pmy_block->js - NGHOST : pmy_block->js;
  const int ju = pmy_block->pmy_mesh->f2 ? pmy_block->je + NGHOST : pmy_block->je;
  const int kl = pmy_block->pmy_mesh->f3 ? pmy_block->ks - NGHOST : pmy_block->ks;
  const int ku = pmy_block->pmy_mesh->f3 ? pmy_block->ke + NGHOST : pmy_block->ke;
  i = std::min(std::max(i, il), iu);
  j = std::min(std::max(j, jl), ju);
  k = std::min(std::max(k, kl), ku);
  return std::min(std::max(electric_relax_weight_cc_(k, j, i), static_cast<Real>(0.0)),
                  static_cast<Real>(1.0));
}

Real FieldDiffusion::ElectricIdealBlendWeight(int k, int j, int i) const {
  if (!field_diffusion_defined || !ElectricStageTableauIMEXEnabled()) return 0.0;
  if ((eta_ohm == 0.0) && (eta_ohm_anom == 0.0)
      && (eta_hall == 0.0) && (eta_ad == 0.0)) {
    return 1.0;
  }
  const int il = pmy_block->is - NGHOST;
  const int iu = pmy_block->ie + NGHOST;
  const int jl = pmy_block->pmy_mesh->f2 ? pmy_block->js - NGHOST : pmy_block->js;
  const int ju = pmy_block->pmy_mesh->f2 ? pmy_block->je + NGHOST : pmy_block->je;
  const int kl = pmy_block->pmy_mesh->f3 ? pmy_block->ks - NGHOST : pmy_block->ks;
  const int ku = pmy_block->pmy_mesh->f3 ? pmy_block->ke + NGHOST : pmy_block->ke;
  i = std::min(std::max(i, il), iu);
  j = std::min(std::max(j, jl), ju);
  k = std::min(std::max(k, kl), ku);
  const Real eta = std::abs(etaB(FieldDiffusion::DiffProcess::ohmic, k, j, i));
  if (eta <= static_cast<Real>(0.0)) return 1.0;
  if (!UseResistiveEvolutionCell(pmy_block->pfield->bcc, k, j, i)) return 1.0;
  return 0.0;
}

bool FieldDiffusion::UseResistiveHydroState(const AthenaArray<Real> &bb_cc,
                                             int k, int j, int i,
                                             Real rho, Real pgas) const {
  if (!field_diffusion_defined) return false;
  if (!electric_hydro_coupling) return false;
  const bool curved_space = (std::strcmp(COORDINATE_SYSTEM, "minkowski") != 0);
  if (!curved_space) return true;
  MeshBlock *pmb = pmy_block;
  const bool user_inner_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x1] == BoundaryFlag::user);
  const bool user_outer_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user);
  const bool polar_inner_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::inner_x2]
          == BoundaryFlag::polar_wedge);
  const bool polar_outer_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::outer_x2]
          == BoundaryFlag::polar_wedge);
  const bool boundary_lock = electric_boundary_buffer > 0
      && ((user_inner_x1 && i <= pmb->is + electric_boundary_buffer)
          || (user_outer_x1 && i >= pmb->ie - electric_boundary_buffer)
          || (polar_inner_x2 && j <= pmb->js + electric_boundary_buffer)
          || (polar_outer_x2 && j >= pmb->je - electric_boundary_buffer));
  if (boundary_lock) return false;
  rho = std::max(rho, static_cast<Real>(TINY_NUMBER));
  pgas = std::max(pgas, static_cast<Real>(TINY_NUMBER));
  // Floors remain part of the physical atmosphere prescription, but they do
  // not justify dropping E^2 and E x B from a strict total-stress recovery.
  // Retain the historical ideal fallback only outside the strict contract.
  if (!strict_resistive_grmhd) {
    if (rho <= DensityFloorLocal(i)) return false;
    if (pgas <= PressureFloorLocal(i)) return false;
  }
  const Real b1 = bb_cc(IB1, k, j, i);
  const Real b2 = bb_cc(IB2, k, j, i);
  const Real b3 = bb_cc(IB3, k, j, i);
  const Real bsq = b1*b1 + b2*b2 + b3*b3;
  if (electric_sigma_lock > 0.0 && bsq / rho > electric_sigma_lock) return false;
  return true;
}

bool FieldDiffusion::UseElectricHydroClosureCell(const AthenaArray<Real> &bb_cc,
                                                  int k, int j, int i,
                                                  Real rho, Real pgas) const {
  if (!UseResistiveHydroState(bb_cc, k, j, i, rho, pgas)) return false;
  if (!HasElectricState()) return false;
  if (ElectricStageTableauIMEXEnabled()) {
    return ElectricIdealBlendWeight(k, j, i)
        < static_cast<Real>(1.0 - 1.0e-12);
  }
  return true;
}

bool FieldDiffusion::UseResistiveEvolutionState(const AthenaArray<Real> &bb_cc,
                                                int k, int j, int i,
                                                Real rho, Real pgas) const {
  if (!field_diffusion_defined) return false;
#if !GENERAL_RELATIVITY
  // Keep the Newtonian Athena++ diffusion domain unchanged.  The floor,
  // sigma, beta, and boundary locks below regularize only the covariant
  // independent-E recovery path.
  return true;
#endif
  const bool curved_space = (std::strcmp(COORDINATE_SYSTEM, "minkowski") != 0);
  if (!curved_space) {
    // In flat-space V&V runs, electric_hydro_coupling=false disables the
    // back-reaction on the fluid/recovery path, but the resistive Maxwell
    // evolution itself must remain active.
    return true;
  }
  MeshBlock *pmb = pmy_block;
  const bool user_inner_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x1] == BoundaryFlag::user);
  const bool user_outer_x1 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user);
  const bool polar_inner_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::inner_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::inner_x2]
          == BoundaryFlag::polar_wedge);
  const bool polar_outer_x2 =
      (pmb->pbval->block_bcs[BoundaryFace::outer_x2] == BoundaryFlag::polar
       || pmb->pbval->block_bcs[BoundaryFace::outer_x2]
          == BoundaryFlag::polar_wedge);
  const bool boundary_lock = electric_boundary_buffer > 0
      && ((user_inner_x1 && i <= pmb->is + electric_boundary_buffer)
          || (user_outer_x1 && i >= pmb->ie - electric_boundary_buffer)
          || (polar_inner_x2 && j <= pmb->js + electric_boundary_buffer)
          || (polar_outer_x2 && j >= pmb->je - electric_boundary_buffer));
  if (boundary_lock) return false;
  rho = std::max(rho, static_cast<Real>(TINY_NUMBER));
  pgas = std::max(pgas, static_cast<Real>(TINY_NUMBER));
  if (electric_rho_floor_factor > 0.0) {
    if (rho <= electric_rho_floor_factor * DensityFloorLocal(i)) return false;
  }
  if (electric_pgas_floor_factor > 0.0) {
    if (pgas <= electric_pgas_floor_factor * PressureFloorLocal(i)) return false;
  }
  const Real b1 = bb_cc(IB1, k, j, i);
  const Real b2 = bb_cc(IB2, k, j, i);
  const Real b3 = bb_cc(IB3, k, j, i);
  const Real bsq = b1*b1 + b2*b2 + b3*b3;
  if (electric_sigma_lock > 0.0 && bsq / rho > electric_sigma_lock) return false;
  if (electric_beta_lock > 0.0 && bsq > static_cast<Real>(TINY_NUMBER)) {
    const Real plasma_beta = 2.0 * pgas / bsq;
    if (plasma_beta <= electric_beta_lock) return false;
  }
  return true;
}

bool FieldDiffusion::UseResistiveEvolutionCell(const AthenaArray<Real> &bb_cc,
                                               int k, int j, int i) const {
  return UseResistiveEvolutionState(bb_cc, k, j, i,
      pmy_block->phydro->w(IDN, k, j, i), pmy_block->phydro->w(IPR, k, j, i));
}

void FieldDiffusion::RegularizeElectricRecoveryCell(const AthenaArray<Real> &bb_cc,
                                                   int k, int j, int i,
                                                   bool force_lock) {
  if (!field_diffusion_defined || !electric_initialized_) return;
  const bool lock_cell = force_lock || !UseResistiveEvolutionCell(bb_cc, k, j, i);
  if (!lock_cell) return;

  Field *pf = pmy_block->pfield;
  pf->ecc(IB1, k, j, i) = etarget_cc_(IB1, k, j, i);
  pf->ecc(IB2, k, j, i) = etarget_cc_(IB2, k, j, i);
  pf->ecc(IB3, k, j, i) = etarget_cc_(IB3, k, j, i);
  pf->ecc_fl_div(IB1, k, j, i) = 0.0;
  pf->ecc_fl_div(IB2, k, j, i) = 0.0;
  pf->ecc_fl_div(IB3, k, j, i) = 0.0;

  if (charge_gauss_projection) {
    const Real sqrtg =
        std::max(sqrtg_cc_(k, j, i), static_cast<Real>(TINY_NUMBER));
    rhoe_cc(k, j, i) = rhoe_gauss_cc(k, j, i);
    rhoe_evolved_(0, k, j, i) = sqrtg * rhoe_gauss_cc(k, j, i);
    rhoe_fl_div_(0, k, j, i) = 0.0;
    psi_cc_(0, k, j, i) = 0.0;
    psi_fl_div_(0, k, j, i) = 0.0;
  }
}
