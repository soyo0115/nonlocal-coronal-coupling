#ifndef FIELD_FIELD_DIFFUSION_RESISTIVITY_ENVELOPE_HPP_
#define FIELD_FIELD_DIFFUSION_RESISTIVITY_ENVELOPE_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file resistivity_envelope.hpp
//! \brief Compact temporal envelope for controlled anomalous-resistivity pulses.

#include <algorithm>
#include <cmath>
#include <string>

#include "../../athena.hpp"

// The caller supplies a finite interval with end > start.
inline Real SinSquaredResistivityEnvelope(Real time, Real start, Real end) {
  if (time <= start || time >= end) return 0.0;
  const Real phase = PI * (time - start) / (end - start);
  const Real sine = std::sin(phase);
  return sine * sine;
}

inline Real PiecewiseSawtoothResistivityEnvelope(
    Real time, Real start, Real end, const std::string &shape) {
  if (time < start || time >= end) return 0.0;
  const Real x = (time - start) / (end - start);
  if (shape == "sawtooth_end") {
    return 1.0 - x;
  }
  if (shape == "sawtooth_start") {
    return x;
  }
  return SinSquaredResistivityEnvelope(time, start, end);
}

// Unit-height C-infinity window; the caller supplies finite inner < outer.
inline Real CompactRadialResistivityWindow(Real radius, Real inner, Real outer) {
  if (radius <= inner || radius >= outer) return 0.0;
  const Real x = (2.0 * radius - inner - outer) / (outer - inner);
  return std::exp(1.0 - 1.0 / (1.0 - x * x));
}

inline Real RadialAnomalousResistivityCoefficient(
    Real persistent, Real amplitude, Real envelope, Real weight,
    bool second_enabled, Real second_amplitude, Real second_envelope,
    Real second_weight) {
  const Real first = persistent + amplitude * envelope * weight;
  return second_enabled
      ? first + second_amplitude * second_envelope * second_weight : first;
}

#endif  // FIELD_FIELD_DIFFUSION_RESISTIVITY_ENVELOPE_HPP_
