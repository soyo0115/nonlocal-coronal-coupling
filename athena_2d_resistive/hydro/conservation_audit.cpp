//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file conservation_audit.cpp
//! \brief Record accepted updates without modifying any evolved state.

#include <cstring>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "conservation_audit.hpp"
#include "em_exchange_geometry.hpp"
#include "../field/field.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../reconstruct/reconstruction.hpp"

ConservationAudit::ConservationAudit(MeshBlock *pmb, ParameterInput *pin) : pmb_(pmb) {
  enabled = pin->GetOrAddBoolean("problem", "conservation_audit", false);
  em_exchange_enabled = pin->GetOrAddBoolean("problem", "em_exchange_audit", false);
  if (em_exchange_enabled && !enabled) {
    std::stringstream msg;
    msg << "em_exchange_audit requires conservation_audit\n";
    ATHENA_ERROR(msg);
  }
  if (!enabled) return;
  rmin_ = pin->GetOrAddReal("problem", "conservation_audit_rmin", 3.0);
  rmax_ = pin->GetOrAddReal("problem", "conservation_audit_rmax", 20.0);
  const Mesh *pm = pmb->pmy_mesh;
  if (!GENERAL_RELATIVITY || std::strcmp(COORDINATE_SYSTEM, "kerr-schild") != 0
      || std::strcmp(PROBLEM_GENERATOR, "gr_ohmic_m87") != 0
      || pin->GetOrAddString("time", "integrator", "vl2") != "imex_ars222"
      || pm->multilevel || STS_ENABLED || pmb->precon->xorder > 2
      || !(pm->mesh_size.x1min < rmin_ && rmin_ < rmax_
           && rmax_ < pm->mesh_size.x1max)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in ConservationAudit\n"
        << "conservation_audit requires gr_ohmic_m87, Kerr-Schild, ARS222, "
        << "a fixed second-order mesh without STS, and an interior radial annulus.\n";
    ATHENA_ERROR(msg);
  }
  saved_.NewAthenaArray(2, pmb->ncells3, pmb->ncells2, pmb->ncells1);
}

void ConservationAudit::BeginStep(const AthenaArray<Real> &cons) {
  if (!enabled) return;
  values.fill(0.0);
  em_exchange.fill(0.0);
  em_split.fill(0.0);
  em_recovery.fill(0.0);
  il_ = pmb_->is;
  iu_ = pmb_->ie;
  while (il_ <= iu_ && pmb_->pcoord->x1v(il_) < rmin_) ++il_;
  while (iu_ >= il_ && pmb_->pcoord->x1v(iu_) >= rmax_) --iu_;
  Inventory(cons, begin);
  if (em_exchange_enabled) {
    // Allocate after the physical field arrays and MPI buffers are initialized.
    if (em_begin_.GetSize() == 0) {
      em_begin_.NewAthenaArray(6, pmb_->ncells3, pmb_->ncells2, pmb_->ncells1);
      em_increment_.NewAthenaArray(12, pmb_->ncells3, pmb_->ncells2, pmb_->ncells1);
      em_recovery_before_.NewAthenaArray(6, pmb_->ncells3, pmb_->ncells2, pmb_->ncells1);
      em_g_.NewAthenaArray(NMETRIC, pmb_->ncells1);
      em_gi_.NewAthenaArray(NMETRIC, pmb_->ncells1);
    }
    em_increment_.ZeroClear();
    for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
      for (int j = pmb_->js; j <= pmb_->je; ++j) {
        for (int i = il_; i <= iu_; ++i) {
          for (int n = 0; n < 3; ++n) {
            em_begin_(n, k, j, i) = pmb_->pfield->ecc(IB1+n, k, j, i);
            em_begin_(n+3, k, j, i) = pmb_->pfield->bcc(IB1+n, k, j, i);
          }
        }
      }
    }
  }
}

void ConservationAudit::EndStep(const AthenaArray<Real> &cons) {
  if (enabled) Inventory(cons, end);
  if (em_exchange_enabled) RecordEMSplit();
}

void ConservationAudit::RecordEMIncrement(
    int k, int j, int i, const Real explicit_delta[3], const Real charge_delta[3],
    const Real stiff_delta[3], const Real cleaning_delta[3]) {
  if (!em_exchange_enabled || i < il_ || i > iu_) return;
  for (int n = 0; n < 3; ++n) {
    em_increment_(n, k, j, i) += explicit_delta[n];
    em_increment_(n+3, k, j, i) += charge_delta[n];
    em_increment_(n+6, k, j, i) += stiff_delta[n];
    em_increment_(n+9, k, j, i) += cleaning_delta[n];
  }
}

void ConservationAudit::RecordEMSplit() {
  AthenaArray<Real> &g = em_g_, &gi = em_gi_;
  const Real zero[3] = {};
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      if (il_ > iu_) continue;
      pmb_->pcoord->CellMetric(k, j, il_, iu_, g, gi);
      for (int i = il_; i <= iu_; ++i) {
        const Real alpha = std::sqrt(-1.0/gi(I00, i));
        const Real spatial[3][3] = {
            {g(I11, i), g(I12, i), g(I13, i)},
            {g(I12, i), g(I22, i), g(I23, i)},
            {g(I13, i), g(I23, i), g(I33, i)}};
        const Real beta[3] = {alpha*alpha*gi(I01, i),
                             alpha*alpha*gi(I02, i), alpha*alpha*gi(I03, i)};
        Real e0[3], b0[3], e1[3], b1[3], e[3], b[3], de[3], db[3];
        Real curl[3], charge[3], stiff[3], defect[3], cleaning[3];
        for (int n = 0; n < 3; ++n) {
          e0[n] = alpha*em_begin_(n, k, j, i);
          b0[n] = alpha*em_begin_(n+3, k, j, i);
          e1[n] = alpha*pmb_->pfield->ecc(IB1+n, k, j, i);
          b1[n] = alpha*pmb_->pfield->bcc(IB1+n, k, j, i);
          e[n] = 0.5*(e0[n]+e1[n]);
          b[n] = 0.5*(b0[n]+b1[n]);
          de[n] = e1[n]-e0[n];
          db[n] = b1[n]-b0[n];
          charge[n] = alpha*em_increment_(n+3, k, j, i);
          stiff[n] = alpha*em_increment_(n+6, k, j, i);
          cleaning[n] = alpha*em_increment_(n+9, k, j, i);
          curl[n] = alpha*em_increment_(n, k, j, i)-charge[n];
          defect[n] = de[n]-curl[n]-charge[n]-stiff[n];
        }
        const Real volume = pmb_->pcoord->GetCellVolume(k, j, i);
        const auto change = [&](const Real a[3], const Real c[3]) {
          return em_exchange_geometry::KillingIncrement(spatial, alpha, beta, e, b, a, c);
        };
        const Real before = em_exchange_geometry::KillingEnergy(spatial, alpha, beta, e0, b0);
        const Real after = em_exchange_geometry::KillingEnergy(spatial, alpha, beta, e1, b1);
        em_split[0] += volume*before;
        em_split[1] += volume*after;
        em_split[2] += volume*change(zero, db);
        em_split[3] += volume*change(curl, zero);
        em_split[4] += volume*change(charge, zero);
        em_split[5] += volume*change(stiff, zero);
        em_split[6] += volume*change(defect, zero);
        em_split[7] += volume*(after-before-change(de, db));
        em_split[10] += volume*change(cleaning, zero);
        for (int m = 0; m < 3; ++m) {
          for (int n = 0; n < 3; ++n) {
            em_split[8] += volume*spatial[m][n]*defect[m]*defect[n];
            em_split[9] += volume*spatial[m][n]*de[m]*de[n];
          }
        }
      }
    }
  }
}

bool ConservationAudit::BeginEMRecovery() {
  if (!em_exchange_enabled || em_recovery_before_.GetSize() == 0) return false;
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      for (int i = il_; i <= iu_; ++i) {
        for (int n = 0; n < 3; ++n) {
          em_recovery_before_(n, k, j, i) = pmb_->pfield->ecc(IB1+n, k, j, i);
          em_recovery_before_(n+3, k, j, i) = pmb_->pfield->bcc(IB1+n, k, j, i);
        }
      }
    }
  }
  return true;
}

void ConservationAudit::RecordEMRecovery(int phase) {
  if (phase < 0 || phase > 1) {
    std::stringstream msg;
    msg << "Invalid EM recovery phase";
    ATHENA_ERROR(msg);
  }
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      if (il_ > iu_) continue;
      pmb_->pcoord->CellMetric(k, j, il_, iu_, em_g_, em_gi_);
      for (int i = il_; i <= iu_; ++i) {
        const Real alpha = std::sqrt(-1.0/em_gi_(I00, i));
        const Real spatial[3][3] = {
            {em_g_(I11, i), em_g_(I12, i), em_g_(I13, i)},
            {em_g_(I12, i), em_g_(I22, i), em_g_(I23, i)},
            {em_g_(I13, i), em_g_(I23, i), em_g_(I33, i)}};
        const Real beta[3] = {alpha*alpha*em_gi_(I01, i),
                             alpha*alpha*em_gi_(I02, i), alpha*alpha*em_gi_(I03, i)};
        Real e[3], b[3], de[3], db[3];
        for (int n = 0; n < 3; ++n) {
          const Real e0 = alpha*em_recovery_before_(n, k, j, i);
          const Real b0 = alpha*em_recovery_before_(n+3, k, j, i);
          const Real e1 = alpha*pmb_->pfield->ecc(IB1+n, k, j, i);
          const Real b1 = alpha*pmb_->pfield->bcc(IB1+n, k, j, i);
          e[n] = 0.5*(e0+e1); b[n] = 0.5*(b0+b1);
          de[n] = e1-e0; db[n] = b1-b0;
          em_recovery_before_(n, k, j, i) = pmb_->pfield->ecc(IB1+n, k, j, i);
          em_recovery_before_(n+3, k, j, i) = pmb_->pfield->bcc(IB1+n, k, j, i);
        }
        const Real volume = pmb_->pcoord->GetCellVolume(k, j, i);
        em_recovery[phase] += stage_weight_*volume*em_exchange_geometry::KillingIncrement(
            spatial, alpha, beta, e, b, de, db);
        for (int m = 0; m < 3; ++m) {
          for (int n = 0; n < 3; ++n) {
            em_recovery[phase+2] += volume*spatial[m][n]*(de[m]*de[n]+db[m]*db[n]);
          }
        }
      }
    }
  }
}

void ConservationAudit::RecordEMExchange(
    int k, int j, int i, int stage, Real conduction, Real advection) {
  if (!em_exchange_enabled || i < il_ || i > iu_) return;
  if (stage < 1 || stage > 2 || !std::isfinite(conduction)
      || !std::isfinite(advection)) {
    std::stringstream msg;
    msg << "invalid accepted ARS222 electromagnetic exchange diagnostic\n";
    ATHENA_ERROR(msg);
  }
  const Real volume = pmb_->pcoord->GetCellVolume(k, j, i);
  em_exchange[2*(stage-1)] += volume*conduction;
  em_exchange[2*(stage-1)+1] += volume*advection;
}

void ConservationAudit::Inventory(const AthenaArray<Real> &cons, Term term) {
  Real energy = 0.0, mass = 0.0;
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      for (int i = il_; i <= iu_; ++i) {
        const Real vol = pmb_->pcoord->GetCellVolume(k, j, i);
        energy -= vol*cons(IEN, k, j, i);  // native IEN is T^0_t
        mass += vol*cons(IDN, k, j, i);
      }
    }
  }
  values[2*term] = energy;
  values[2*term+1] = mass;
}

void ConservationAudit::RecordFluxes(const AthenaArray<Real> *flux, Real dt_weight) {
  if (!enabled || il_ > iu_) return;
  Coordinates *pc = pmb_->pcoord;
  const Real weight = stage_weight_*dt_weight;
  const bool inner_face = pc->x1v(il_-1) < rmin_;
  const bool outer_face = pc->x1v(iu_+1) >= rmax_;
  const auto physical = [&](BoundaryFace face) {
    const BoundaryFlag flag = pmb_->pbval->block_bcs[face];
    return flag != BoundaryFlag::block && flag != BoundaryFlag::periodic;
  };
  for (int q = 0; q < 2; ++q) {
    const int n = (q == 0 ? IEN : IDN);
    const Real sign = (q == 0 ? -1.0 : 1.0);
    Real fin = 0.0, fout = 0.0, ftrans = 0.0, finterface = 0.0;
    for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
      for (int j = pmb_->js; j <= pmb_->je; ++j) {
        if (inner_face) {
          fin += pc->GetFace1Area(k, j, il_)*flux[0](n, k, j, il_);
        } else {
          finterface -= pc->GetFace1Area(k, j, il_)*flux[0](n, k, j, il_);
        }
        if (outer_face) {
          fout += pc->GetFace1Area(k, j, iu_+1)*flux[0](n, k, j, iu_+1);
        } else {
          finterface += pc->GetFace1Area(k, j, iu_+1)*flux[0](n, k, j, iu_+1);
        }
      }
      if (pmb_->block_size.nx2 > 1) {
        for (int i = il_; i <= iu_; ++i) {
          const Real upper = pc->GetFace2Area(k, pmb_->je+1, i)
                             *flux[1](n, k, pmb_->je+1, i);
          const Real lower = pc->GetFace2Area(k, pmb_->js, i)
                             *flux[1](n, k, pmb_->js, i);
          (physical(BoundaryFace::outer_x2) ? ftrans : finterface) += upper;
          (physical(BoundaryFace::inner_x2) ? ftrans : finterface) -= lower;
        }
      }
    }
    if (pmb_->block_size.nx3 > 1) {
      for (int j = pmb_->js; j <= pmb_->je; ++j) {
        for (int i = il_; i <= iu_; ++i) {
          const Real upper = pc->GetFace3Area(pmb_->ke+1, j, i)
                             *flux[2](n, pmb_->ke+1, j, i);
          const Real lower = pc->GetFace3Area(pmb_->ks, j, i)
                             *flux[2](n, pmb_->ks, j, i);
          (physical(BoundaryFace::outer_x3) ? ftrans : finterface) += upper;
          (physical(BoundaryFace::inner_x3) ? ftrans : finterface) -= lower;
        }
      }
    }
    values[2*inner+q] += sign*weight*fin;
    values[2*outer+q] += sign*weight*fout;
    values[2*transverse+q] += sign*weight*ftrans;
    values[2*interface+q] += sign*weight*finterface;
  }
}

void ConservationAudit::SaveConserved(const AthenaArray<Real> &cons) {
  if (!enabled) return;
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      for (int i = il_; i <= iu_; ++i) {
        saved_(0, k, j, i) = cons(IEN, k, j, i);
        saved_(1, k, j, i) = cons(IDN, k, j, i);
      }
    }
  }
}

void ConservationAudit::RecordCorrection(const AthenaArray<Real> &cons, Term term) {
  if (!enabled) return;
  // Only accepted changes to Hydro::u enter this difference. Rejected primitive
  // trials live in scratch arrays and never enter the ledger.
  for (int k = pmb_->ks; k <= pmb_->ke; ++k) {
    for (int j = pmb_->js; j <= pmb_->je; ++j) {
      for (int i = il_; i <= iu_; ++i) {
        const Real weight = stage_weight_*pmb_->pcoord->GetCellVolume(k, j, i);
        values[2*term] -= weight*(cons(IEN, k, j, i)-saved_(0, k, j, i));
        values[2*term+1] += weight*(cons(IDN, k, j, i)-saved_(1, k, j, i));
      }
    }
  }
}
