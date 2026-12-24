#ifndef HYDRO_CONSERVATION_AUDIT_HPP_
#define HYDRO_CONSERVATION_AUDIT_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file conservation_audit.hpp
//! \brief Optional native mass and Killing-energy ledger for a fixed KS annulus.

#include <array>

#include "../athena.hpp"
#include "../athena_arrays.hpp"

class MeshBlock;
class ParameterInput;

class ConservationAudit {
 public:
  enum Term {begin, end, inner, outer, transverse, interface, coupled, recovery,
             radiation, nterms};
  static constexpr int nvalues = 2*nterms;

  ConservationAudit(MeshBlock *pmb, ParameterInput *pin);
  bool enabled = false;
  bool em_exchange_enabled = false;
  std::array<Real, nvalues> values{};  // energy, mass pairs for each Term
  std::array<Real, 4> em_exchange{};  // stage 1/2 conduction and advection powers
  static constexpr int nem_split = 11;
  std::array<Real, nem_split> em_split{};
  std::array<Real, 4> em_recovery{};

  void BeginStep(const AthenaArray<Real> &cons);
  void EndStep(const AthenaArray<Real> &cons);
  void SetStageWeight(Real weight) { stage_weight_ = weight; }
  void RecordFluxes(const AthenaArray<Real> *flux, Real dt_weight);
  void SaveConserved(const AthenaArray<Real> &cons);
  void RecordCorrection(const AthenaArray<Real> &cons, Term term);
  void RecordEMExchange(int k, int j, int i, int stage, Real conduction, Real advection);
  void RecordEMIncrement(int k, int j, int i, const Real explicit_delta[3],
                         const Real charge_delta[3], const Real stiff_delta[3],
                         const Real cleaning_delta[3]);
  bool BeginEMRecovery();
  void RecordEMRecovery(int phase);

 private:
  MeshBlock *pmb_;
  Real rmin_ = 3.0, rmax_ = 20.0, stage_weight_ = 1.0;
  int il_ = 0, iu_ = -1;
  AthenaArray<Real> saved_;
  AthenaArray<Real> em_begin_, em_increment_;
  AthenaArray<Real> em_recovery_before_;
  AthenaArray<Real> em_g_, em_gi_;

  void Inventory(const AthenaArray<Real> &cons, Term term);
  void RecordEMSplit();
};
#endif  // HYDRO_CONSERVATION_AUDIT_HPP_
