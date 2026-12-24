#ifndef FIELD_FIELD_DIFFUSION_FIELD_DIFFUSION_HPP_
#define FIELD_FIELD_DIFFUSION_FIELD_DIFFUSION_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file field_diffusion.hpp
//! \brief defines class FieldDiffusion

// C headers

// C++ headers
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iosfwd>

// Athena++ headers
#include "../../athena.hpp"
#include "../../athena_arrays.hpp"
#include "resistivity_envelope.hpp"

// Forward declarations
class Field;
class Hydro;
class ParameterInput;
class Coordinates;

class FieldDiffusion;

//! currently must be free function for compatibility with user-defined fn via fn pointers
void ConstDiffusivity(FieldDiffusion *pfdif, MeshBlock *pmb, const AthenaArray<Real> &w,
                      const AthenaArray<Real> &bmag,
                      const int is, const int ie, const int js, const int je,
                      const int ks, const int ke);

//! \class FieldDiffusion
//! \brief data and functions for physical diffusion processes in the field

class FieldDiffusion {
 public:
  static constexpr std::uint64_t kCovariantRestartV2Magic =
      0x434f5647524d4832ULL;  // "COVGRMH2"
  static constexpr std::uint64_t kRestartStageCurrentValid = 1ULL;

  FieldDiffusion(MeshBlock *pmb, ParameterInput *pin);

  friend void ConstDiffusivity(
      FieldDiffusion *pfdif, MeshBlock *pmb, const AthenaArray<Real> &w,
      const AthenaArray<Real> &bmag,
      const int is, const int ie, const int js, const int je,
      const int ks, const int ke);

  // data
  MeshBlock* pmy_block;
  bool field_diffusion_defined;
  Real eta_ohm, eta_hall, eta_ad;
  Real eta_ohm_anom, eta_alpha_crit, eta_alpha_width;
  Real eta_anom_rho_crit, eta_anom_rho_width;
  Real eta_anom_pgas_crit, eta_anom_pgas_width;
  Real eta_qohm_cap_frac, eta_qohm_cap_abs;
  bool eta_anom_use_conduction_current;
  bool eta_anom_use_stage_conduction_current;
  bool eta_anom_use_total_inertia;
  bool eta_anom_use_compact_environment_gate;
  int covariant_restart_version;
  bool import_legacy_ideal_restart;
  bool legacy_ideal_restart_discard_user_data;
  int legacy_ideal_restart_user_data_bytes;
  bool native_ideal_restart_discard_user_data;
  int native_ideal_restart_user_data_bytes;
  Real charge_damp_kappa;
  bool charge_gauss_projection;
  Real electric_clean_kappa, electric_clean_ch;
  bool electric_maxwell_upwind;
  bool electric_maxwell_reconstruct;
  Real electric_bsq_limit;
  Real electric_sigma_lock;
  Real electric_beta_lock;
  Real electric_rho_floor_factor;
  Real electric_pgas_floor_factor;
  Real electric_partial_velocity_damp;
  Real electric_partial_old_blend;
  Real electric_corner_rho_cap_factor;
  Real electric_corner_pgas_cap_factor;
  Real electric_corner_u12_damp_factor;
  Real electric_corner_u3_factor;
  Real electric_inner_x1_pgas_cap_factor;
  int electric_inner_x1_cap_buffer;
  Real electric_inner_x1_neighbor_pgas_cap_factor;
  Real electric_inner_x1_neighbor_beta_min;
  int electric_inner_x1_neighbor_buffer;
  Real electric_inner_x1_neighbor_u12_damp_factor;
  Real electric_inner_x1_neighbor_u3_factor;
  Real electric_active_x1_polar_pgas_cap_factor;
  int electric_active_x1_polar_buffer;
  Real electric_active_x1_highbeta_pgas_cap_factor;
  Real electric_active_x1_highbeta_beta_min;
  int electric_active_x1_highbeta_buffer;
  Real electric_active_x1_neighbor_pgas_cap_factor;
  Real electric_active_x1_neighbor_beta_min;
  int electric_active_x1_neighbor_buffer;
  int electric_recovery_iterations;
  int electric_imex_coupling_iterations;
  Real electric_recovery_tol;
  Real electric_imex_coupling_tol;
  Real diag_inner_x1_neighbor_trigger_count;
  Real diag_inner_x1_neighbor_loose_count;
  Real diag_inner_x1_neighbor_max_ratio;
  Real diag_recovery_target_count;
  Real diag_recovery_ideal_count;
  Real diag_recovery_nonconverged_count;
  Real diag_recovery_failure_count;
  Real diag_recovery_admissibility_count;
  Real diag_recovery_admissibility_cell_count;
  Real diag_recovery_admissibility_material_count;
  Real diag_recovery_admissibility_eulerian_energy_sum;
  Real diag_recovery_admissibility_relative_max;
  Real diag_recovery_admissibility_floor_ratio_max;
  Real diag_imex_coupling_iterations_max;
  Real diag_imex_coupling_quasinewton_count;
  Real diag_imex_coupling_step_ratio_max;
  Real diag_imex_coupling_rejection_count;
  Real diag_imex_coupling_residual_max;
  int electric_boundary_buffer;
  int electric_emf_boundary_buffer;
  int electric_emf_x1_boundary_buffer;
  int electric_emf_polar_buffer;
  int electric_corner_buffer;
  Real hydro_density_floor;
  Real hydro_rho_min;
  Real hydro_rho_pow;
  Real hydro_pressure_floor;
  Real hydro_pgas_min;
  Real hydro_pgas_pow;
  bool electric_hydro_coupling;
  bool electric_hydro_use_target_field;
  bool strict_resistive_grmhd;
  AthenaArray<Real> etaB; // 4-dim array, covering O/H/A altogether
  EdgeField e_oa, e_h;     // edge-centered electric field from non-ideal MHD
  FaceField pflux;        // face-centered energy (Poynting) flux

  AthenaArray<Real> jfx, jfy, jfz; // interface current density (for HLL Riemann solver)
  AthenaArray<Real> jcc;     // cell-centered current density (for the integrator)
  // Latest DIRK-stage spatial projection of the physical, fluid-orthogonal
  // conduction four-current. The stiff E increment first gives the Eulerian
  // residual C^i=J^i-qv^i; electric_field.cpp then recovers j_perp^i from C^i.
  AthenaArray<Real> jcon_cc;
  AthenaArray<Real> jcon_sq_cc; // invariant j_perp^mu j_perp_mu
  // Trigger ratio cached for the applied stage coefficient.
  AthenaArray<Real> eta_trigger_alpha_cc;
  // Pre-cap activation cached for the applied stage coefficient.
  AthenaArray<Real> eta_trigger_smooth_cc;
  AthenaArray<Real> eta_cap_ratio_cc; // capped eta divided by uncapped eta
  AthenaArray<Real> rhoe_cc; // Maxwell/Gauss charge used by the covariant Ohm law
  AthenaArray<Real> rhoe_gauss_cc; // same-stage Maxwell charge from Gauss' law
  // Densitized charge advanced by the compatible divergence of each IMEX E increment.
  AthenaArray<Real> rhoe_evolved_, rhoe_evolved1_, rhoe_evolved2_, rhoe_evolved0_;
  AthenaArray<Real> rhoe_fl_div_;
  AthenaArray<Real> charge_flux_[3];
  AthenaArray<Real> etarget_cc_;
  AthenaArray<Real> psi_cc_, psi1_, psi2_, psi0_, psi_fl_div_;
  AthenaArray<Real> electric_stage_cons_tmp_;
  AthenaArray<Real> electric_stage_prim_tmp_;

  // array indices for magnetic diffusion types
  // should not be scoped (C++11) since enumerators are only used as "int" to index arrays
  enum DiffProcess {ohmic=0, hall=1, ambipolar=2};
  // TODO(felker) Unlike HydroDiffusion::DiffProcess, not using optional "unscoped enum
  // name" qualifier when referencing the enumerators in other files. Be consistent

  // alternative to unscoped (possibly anonymous) for int constants:
  // static constexpr int n_ohmic = 0;
  // static constexpr int n_hall = 1;
  // static constexpr int n_ambi = 2;

  // functions
  void CalcDiffusionEMF(FaceField &bi, const AthenaArray<Real> &bc, EdgeField &e);
  void AddEMF(const EdgeField &e_src, EdgeField &e_des);
  void ClearEMF(EdgeField &e);
  void CalcCurrent(FaceField &b);
  void AddPoyntingFlux (FaceField &p_src);

  // functions to calculate diffusivities and timesteps
  void SetDiffusivity(const AthenaArray<Real> &w, const AthenaArray<Real> &bcc);
  void NewDiffusionDt(Real &dt_oa, Real &dt_h);
  void StartupChargeState(const bool ssprk5_4);
  void WeightedAveCharge(AthenaArray<Real> &u_out, const AthenaArray<Real> &u_in1,
                         const AthenaArray<Real> &u_in2, const AthenaArray<Real> &u_in3,
                         const AthenaArray<Real> &u_in4, const Real wght[5]);
  void AddChargeFluxDivergence(const Real wght);
  void UpdateChargeFromElectricIncrement();
  void CalculateChargeFluxes();
  Real UpdateElectricField(AthenaArray<Real> &ecc, AthenaArray<Real> &ecc_fl_div,
                           const Real wght);
  void UpdateCleaningField(const Real wght);
  void SetIMEXStageWeights(int stage, Real beta, Real delta, Real sbeta, Real ebeta);
  void SetAnomalousEvaluationTime(Real time);
  // Block-wide upper bound is for path selection; local solves use the cell overload.
  Real AnomalousCoefficient() const {
    return eta_radial_probe_
        ? RadialAnomalousResistivityCoefficient(eta_ohm_anom,
            eta_probe_amplitude_, eta_time_envelope_, 1.0,
            eta_probe2_enabled_, eta_probe2_amplitude_, eta_probe2_time_envelope_, 1.0)
        : eta_ohm_anom * eta_time_envelope_;
  }
  Real AnomalousCoefficient(int i) const {
    return eta_radial_probe_
        ? RadialAnomalousResistivityCoefficient(eta_ohm_anom,
            eta_probe_amplitude_, eta_time_envelope_, eta_probe_weight_(i),
            eta_probe2_enabled_, eta_probe2_amplitude_, eta_probe2_time_envelope_,
            eta_probe2_enabled_ ? eta_probe2_weight_(i) : 0.0)
        : eta_ohm_anom * eta_time_envelope_;
  }
  void CacheIMEXStageInput(const AthenaArray<Real> &ecc_state);
  void CacheIMEXExplicitStage(const AthenaArray<Real> &ecc_state,
                              const AthenaArray<Real> &stage_prim);
  Real RefreshIMEXStageClosure(const AthenaArray<Real> &stage_prim);
  void CacheIMEXCouplingInput(const AthenaArray<Real> &stage_cons,
                              const AthenaArray<Real> &ecc_state);
  int InvalidateIMEXCouplingAfterConservedRepair(
      const AthenaArray<Real> &stage_cons,
      const AthenaArray<Real> &mapped_prim);
  void RecordAcceptedEMExchange(const AthenaArray<Real> &ecc_state);
  void AcceptIMEXCouplingInputState(AthenaArray<Real> &ecc_state,
                                    AthenaArray<Real> &ecc_fl_div);
  int ApplyIMEXCouplingQuasiNewton(AthenaArray<Real> &mapped_prim,
                                   AthenaArray<Real> &ecc_state,
                                   Real coupling_tolerance,
                                   int coupling_iteration);
  void AppendIMEXCouplingFailureDiagnostics(
      const AthenaArray<Real> &mapped_prim,
      const AthenaArray<Real> &mapped_ecc, std::ostream &os);
  Real LastIMEXVelocityResidual() const { return last_imex_velocity_residual_; }
  // Iteration-step diagnostic. The constitutive eta equation has a separate
  // same-state residual below.
  Real LastIMEXEtaResidual() const { return last_imex_eta_residual_; }
  Real LastIMEXEtaEquationResidual() const {
    return last_imex_eta_equation_residual_;
  }
  Real LastIMEXElectricResidual() const { return last_imex_electric_residual_; }
  // Iteration-step diagnostic; j_perp itself is reconstructed algebraically
  // from the accepted DIRK electric increment.
  Real LastIMEXCurrentResidual() const { return last_imex_current_residual_; }
  Real DensityFloorLocal(const int i) const;
  Real PressureFloorLocal(const int i) const;
  void ResetRecoveryDiagnostics();
  bool UseResistiveHydroState(const AthenaArray<Real> &bb_cc,
                              int k, int j, int i, Real rho, Real pgas) const;
  bool UseElectricHydroClosureCell(const AthenaArray<Real> &bb_cc,
                                   int k, int j, int i, Real rho, Real pgas) const;
  bool UseResistiveEvolutionState(const AthenaArray<Real> &bb_cc,
                                  int k, int j, int i, Real rho, Real pgas) const;
  bool UseResistiveEvolutionCell(const AthenaArray<Real> &bb_cc,
                                 int k, int j, int i) const;
  const AthenaArray<Real> &HydroElectricField() const;
  Real ElectricRelaxationWeight(int k, int j, int i) const;
  Real ElectricIdealBlendWeight(int k, int j, int i) const;
  void RegularizeElectricRecoveryCell(const AthenaArray<Real> &bb_cc,
                                      int k, int j, int i, bool force_lock);

  // non-ideal MHD EMFs
  void OhmicEMF(const FaceField &b, const AthenaArray<Real> &bc, EdgeField &e);
  //void HallEMF(const FaceField &b, const AthenaArray<Real> &bc, EdgeField &e);
  void AmbipolarEMF(const FaceField &b, const AthenaArray<Real> &bc, EdgeField &e);

  // functions for energy flux
  void PoyntingFlux(EdgeField &e, const AthenaArray<Real> &bcc);

  bool CovariantElectricEvolutionEnabled() const {
#if GENERAL_RELATIVITY
    return field_diffusion_defined && !ideal_ohmic_prescription_;
#else
    return false;
#endif
  }
  // Ideal GRMHD with the anomalous-resistivity prescription added as an
  // explicit diffusive CT EMF and its Poynting flux. No independent E,
  // charge or cleaning state exists; the closure uses ideal E and J=curl B.
  bool IdealOhmicPrescriptionEnabled() const { return ideal_ohmic_prescription_; }
  bool DiffusiveEnergyFluxEnabled() const {
    return electric_hydro_coupling || ideal_ohmic_prescription_;
  }
  bool HasChargeState() const {
    return CovariantElectricEvolutionEnabled() && charge_initialized_;
  }
  bool HasElectricState() const {
    return CovariantElectricEvolutionEnabled() && electric_initialized_;
  }
  Real DensitizedGaussCharge(int k, int j, int i) const {
    return sqrtg_cc_(k, j, i) * rhoe_gauss_cc(k, j, i);
  }
  void RefreshGaussDiagnostic();
  Real DiagnosticDensitizedGaussCharge(int k, int j, int i) const {
    return rhoe_gauss_diag_dens_(k, j, i);
  }
  Real DiagnosticGaussChargeDensity(int k, int j, int i) const {
    return rhoe_gauss_diag_dens_(k, j, i)
        / std::max(sqrtg_cc_(k, j, i), static_cast<Real>(TINY_NUMBER));
  }
  Real EvolvedChargeDensity(int k, int j, int i) const {
    return rhoe_evolved_(0, k, j, i)
        / std::max(sqrtg_cc_(k, j, i), static_cast<Real>(TINY_NUMBER));
  }
  bool ElectricStageTableauIMEXEnabled() const {
#if GENERAL_RELATIVITY
    return electric_stage_tableau_imex_enabled_;
#else
    return false;
#endif
  }
  bool ElectricARS222IMEXEnabled() const {
#if GENERAL_RELATIVITY
    return electric_imex_ars222_enabled_;
#else
    return false;
#endif
  }
  bool FullResistiveGRMHDEnabled() const {
    return ElectricStageTableauIMEXEnabled() && electric_hydro_coupling;
  }
  void SetIMEXNestedRecovery(bool active) {
    electric_imex_nested_recovery_ = active;
  }
  bool IMEXNestedRecoveryActive() const {
    return electric_imex_nested_recovery_;
  }
  bool ExactIdealOhmicLimit() const {
    return FullResistiveGRMHDEnabled()
        && eta_ohm == static_cast<Real>(0.0)
        && eta_ohm_anom == static_cast<Real>(0.0)
        && eta_hall == static_cast<Real>(0.0)
        && eta_ad == static_cast<Real>(0.0);
  }
  bool CovariantRestartStateEnabled() const {
    return CovariantElectricEvolutionEnabled() && covariant_restart_version >= 1;
  }
  bool CovariantRestartStageCurrentEnabled() const {
    return CovariantRestartStateEnabled() && covariant_restart_version >= 2;
  }
  std::size_t CovariantRestartMetadataSizeInBytes() const {
    return CovariantRestartStageCurrentEnabled()
        ? 2 * sizeof(std::uint64_t) : 0;
  }
  std::uint64_t CovariantRestartFlags() const {
    return stage_conduction_current_initialized_
        ? kRestartStageCurrentValid : 0ULL;
  }
  bool LegacyIdealRestartImportEnabled() const {
    return CovariantRestartStateEnabled() && import_legacy_ideal_restart;
  }
  bool LegacyIdealRestartImported() const {
    return LegacyIdealRestartImportEnabled() && legacy_ideal_restart_imported_;
  }
  bool LegacyIdealRestartUserDataDiscardEnabled() const {
    return LegacyIdealRestartImportEnabled()
        && legacy_ideal_restart_discard_user_data;
  }
  int LegacyIdealRestartUserDataSizeInBytes() const {
    return LegacyIdealRestartUserDataDiscardEnabled()
        ? legacy_ideal_restart_user_data_bytes : 0;
  }
  bool NativeIdealRestartUserDataImportEnabled() const {
    return native_ideal_restart_discard_user_data
        && !field_diffusion_defined && !CovariantRestartStateEnabled();
  }
  bool NativeIdealRestartUserDataImported() const {
    return NativeIdealRestartUserDataImportEnabled()
        && native_ideal_restart_user_data_imported_;
  }
  bool ExplicitRestartUserDataDiscardEnabled() const {
    return LegacyIdealRestartUserDataDiscardEnabled()
        || NativeIdealRestartUserDataImportEnabled();
  }
  int ExplicitRestartUserDataSizeInBytes() const {
    if (LegacyIdealRestartUserDataDiscardEnabled()) {
      return legacy_ideal_restart_user_data_bytes;
    }
    return NativeIdealRestartUserDataImportEnabled()
        ? native_ideal_restart_user_data_bytes : 0;
  }
  void MarkLegacyIdealRestartImported();
  void MarkNativeIdealRestartUserDataImported() {
    native_ideal_restart_user_data_imported_ = true;
  }
  void CompleteLegacyIdealRestartImport() {
    import_legacy_ideal_restart = false;
    legacy_ideal_restart_discard_user_data = false;
    legacy_ideal_restart_user_data_bytes = 0;
    legacy_ideal_restart_imported_ = false;
  }
  void CompleteNativeIdealRestartUserDataImport() {
    native_ideal_restart_discard_user_data = false;
    native_ideal_restart_user_data_bytes = 0;
    native_ideal_restart_user_data_imported_ = false;
  }
  void MarkProblemElectricStateInitialized() {
    if (CovariantElectricEvolutionEnabled()) electric_initialized_ = true;
  }
  void ResetFreshChargeForSynchronizedGaussInitialization() {
    if (CovariantElectricEvolutionEnabled()) charge_initialized_ = false;
  }
  void MarkCovariantRestartStateInitialized(bool serialized_stage_current_valid) {
    if (CovariantRestartStateEnabled()) {
      electric_initialized_ = true;
      charge_initialized_ = true;
      if (CovariantRestartStageCurrentEnabled()) {
        // Version 2 serializes the accepted DIRK conduction-current cache and
        // its validity. This state seeds eta(j_perp) at the next explicit
        // tableau abscissa and is therefore required for restart continuity.
        stage_conduction_current_initialized_ = serialized_stage_current_valid;
      } else {
        // Version 1 has no validity metadata for this derived cache. Preserve
        // its historical compatibility rule and rebuild from a disabled seed.
        jcon_cc.ZeroClear();
        jcon_sq_cc.ZeroClear();
        stage_conduction_current_initialized_ = false;
      }
    }
  }
  void MarkCovariantLoadBalanceStateInitialized() {
    if (CovariantElectricEvolutionEnabled()) {
      electric_initialized_ = true;
      charge_initialized_ = true;
      if (FullResistiveGRMHDEnabled()) {
        stage_conduction_current_initialized_ = true;
      }
    }
  }

 private:
  bool eta_sin2_pulse_;
  std::string eta_pulse_shape_;
  bool eta_radial_probe_;
  bool ideal_ohmic_prescription_;
  Real eta_probe_amplitude_, eta_probe_inner_, eta_probe_outer_;
  AthenaArray<Real> eta_probe_weight_;
  Real eta_pulse_start_, eta_pulse_end_, eta_time_envelope_;
  bool eta_probe2_enabled_;
  Real eta_probe2_amplitude_, eta_probe2_inner_, eta_probe2_outer_;
  Real eta_pulse2_start_, eta_pulse2_end_, eta_probe2_time_envelope_;
  AthenaArray<Real> eta_probe2_weight_;
  AthenaArray<Real> bmag_; // B field strength
  AthenaArray<Real> eideal_cc_; // cell-centered ideal electric field E^i
  AthenaArray<Real> sqrtg_cc_;  // sqrt(det(gamma_ij)) at cell centers
  AthenaArray<Real> lapse_cc_;  // lapse used to convert F^{i0} to Eulerian E^i
  AthenaArray<Real> rhoe_gauss_diag_dens_;  // output-only div(E) at the final state
  AthenaArray<Real> charge_dflx_;
  bool charge_initialized_;
  bool electric_initialized_;
  bool stage_conduction_current_initialized_;
  bool legacy_ideal_restart_imported_;
  bool native_ideal_restart_user_data_imported_;
  EdgeField jedge_;       // curl of B
  AthenaArray<Real> g_, gi_;  // metric scratch arrays (GR)
  //EdgeField eh1_, eh2_, eh3_; // scratch arrays for the Hall integrator

  FieldDiffusionCoeffFunc CalcMagDiffCoeff_; // calculate magnetic diffusivities

  Real electric_stage_implicit_theta_;
  Real electric_stage_implicit_weight_;
  Real electric_stage_state_relax_weight_;
  Real electric_stage_beta_;
  Real electric_stage_total_weight_;
  int electric_stage_index_;
  bool electric_stage_rhs_valid_;
  bool electric_stage_eta_valid_;
  bool electric_stage_prim_valid_;
  bool electric_stage_state_valid_;
  bool electric_stage_explicit_valid_;
  bool electric_stage_base_valid_;
  bool electric_stage_resistive_update_done_;
  // Transient stage-local state. During the fixed-conserved DIRK root solve,
  // defer the numerical atmosphere floor to the ordinary post-stage C2P task.
  bool electric_imex_nested_recovery_;
  bool electric_stage_tableau_imex_enabled_;
  bool electric_imex_ars222_enabled_;
  bool electric_stage_rhs_blend_enabled_;
  bool electric_stage_anom_conductivity_blend_enabled_;
  bool electric_ssp2_rhs_first_valid_;
  bool electric_ssp2_rhs_second_valid_;
  bool electric_ssp2_stiff_first_valid_;
  bool electric_ssp2_stiff_second_valid_;
  Real last_imex_velocity_residual_;
  Real last_imex_eta_residual_;
  Real last_imex_eta_equation_residual_;
  Real last_imex_electric_residual_;
  Real last_imex_current_residual_;
  void ComputeElectricExplicitRHS(const AthenaArray<Real> &ecc_state,
                                  AthenaArray<Real> &rhs_out);
  void ComputeCleaningExplicitRHS();
  void UpdateElectricRelaxationWeights(const AthenaArray<Real> &w,
                                       const int il, const int iu,
                                       const int jl, const int ju,
                                       const int kl, const int ku);
  AthenaArray<Real> electric_stage_state_prev_;
  AthenaArray<Real> electric_stage_u_prev_;
  AthenaArray<Real> electric_stage_wgas_prev_;
  AthenaArray<Real> electric_stage_rho_prev_;
  AthenaArray<Real> electric_stage_pgas_prev_;
  AthenaArray<Real> electric_explicit_u_, electric_explicit_rhoe_;
  AthenaArray<Real> electric_stage_rhs_prev_, electric_stage_rhs_curr_;
  AthenaArray<Real> electric_stage_src_prev_, electric_stage_src_curr_;
  AthenaArray<Real> electric_ssp2_rhs_first_, electric_ssp2_rhs_second_;
  AthenaArray<Real> electric_ssp2_stiff_first_, electric_ssp2_stiff_second_;
  AthenaArray<Real> electric_ssp2_base_;
  AthenaArray<Real> electric_coupling_input_;
  AthenaArray<Real> electric_coupling_residual_prev_;
  AthenaArray<Real> electric_coupling_state_prev_;
  AthenaArray<Real> electric_coupling_inverse_jacobian_;
  AthenaArray<Real> electric_coupling_history_valid_;
  AthenaArray<Real> electric_coupling_best_state_;
  AthenaArray<Real> electric_coupling_best_residual_;
  AthenaArray<Real> electric_coupling_best_step_;
  AthenaArray<Real> electric_coupling_best_prim_;
  AthenaArray<Real> electric_coupling_best_norm_;
  AthenaArray<Real> electric_coupling_trial_scale_;
  AthenaArray<Real> electric_coupling_trust_radius_;
  AthenaArray<Real> electric_coupling_best_valid_;
  AthenaArray<Real> electric_coupling_cons_before_;
  // Old eta and then its step diagnostic during RefreshIMEXStageClosure;
  // UpdateElectricField finally stores the same-state eta-equation residual
  // used by quasi-Newton globalization.
  AthenaArray<Real> electric_stage_eta_prev_;
  // Same-trial eta_model(E,u(E)) retained for acceptance and diagnostics.
  AthenaArray<Real> electric_coupling_eta_trial_;
  // Positive values select the simultaneous E-eta compatibility path. Negative
  // values encode a constitutive-homotopy fraction for reduced-solve globalization.
  AthenaArray<Real> electric_coupling_eta_simultaneous_;
  // Synchronized-stage eta retained in the restart contract and diagnostics.
  AthenaArray<Real> electric_stage_eta_reference_;
  AthenaArray<Real> electric_relax_weight_cc_;
  AthenaArray<Real> electric_clean_fl_div_;
  AthenaArray<Real> face_area_, face_area_p1_, edge_length_, edge_length_m1_;
  AthenaArray<Real>  cell_volume_;
  AthenaArray<Real> dx1_, dx2_, dx3_, len_;
  AthenaArray<Real> eta_tot_;
};
#endif // FIELD_FIELD_DIFFUSION_FIELD_DIFFUSION_HPP_
