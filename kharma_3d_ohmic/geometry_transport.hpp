#pragma once

#include <parthenon/parthenon.hpp>
#include "geometry_edge_drive.hpp"

namespace agn_pilot {

inline constexpr const char* geometry_emf_name="B_CT.agn_geometry_emf";

void AddGeometryTransport(parthenon::ParameterInput*, parthenon::StateDescriptor&);
parthenon::TaskStatus CalculateGeometryEMF(parthenon::MeshData<parthenon::Real>*, double);
parthenon::TaskStatus AddGeometryEMF(parthenon::MeshData<parthenon::Real>*);
parthenon::TaskStatus AddGeometryWork(parthenon::MeshData<parthenon::Real>*,
                                      parthenon::MeshData<parthenon::Real>*);

} // namespace agn_pilot
