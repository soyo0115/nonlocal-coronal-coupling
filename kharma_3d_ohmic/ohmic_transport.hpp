#pragma once

#include <parthenon/parthenon.hpp>
#include "ideal_ohmic_point.hpp"

namespace agn_pilot {

inline constexpr const char* emf_name="B_CT.agn_ohm_emf";
inline constexpr const char* current_edge_name="B_CT.agn_ohm_jedge";
inline constexpr const char* cells_name="B_CT.agn_ohm_cells";

struct OhmicTransport {
  GatedOhm closure;
  double dt_max, pulse_amplitude, t_on, t_off, r_lo, r_hi;
};

void AddOhmicTransport(parthenon::ParameterInput*, parthenon::StateDescriptor&);
parthenon::TaskStatus CalculateOhmicEMF(parthenon::MeshData<parthenon::Real>*, double);
parthenon::TaskStatus ApplyOhmicFluxes(parthenon::MeshData<parthenon::Real>*);

} // namespace agn_pilot
