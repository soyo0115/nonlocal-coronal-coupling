#pragma once

#include "ideal_ohmic_stencil.hpp"

#ifdef KOKKOS_INLINE_FUNCTION
#define AGN_PILOT_INLINE KOKKOS_INLINE_FUNCTION
#else
#define AGN_PILOT_INLINE inline
#endif

namespace agn_pilot {

struct OhmicSample {
  SpatialMetric g;
  Vector current, wv;
  double charge, eta;
};

AGN_PILOT_INLINE double spatial_det(SpatialMetric g) {
  return g.xx*(g.yy*g.zz-g.yz*g.yz)-g.xy*(g.xy*g.zz-g.xz*g.yz)
       + g.xz*(g.xy*g.yz-g.xz*g.yy);
}

AGN_PILOT_INLINE Vector scale(Vector a, double s) {
  return {s*a.x,s*a.y,s*a.z};
}

// An edge in direction a lies between cell centers in the active transverse
// directions. Index functions take native x1,x2,x3 indices (not k,j,i).
template <typename Cells>
AGN_PILOT_INLINE OhmicSample sample_at_edge(const Cells& cells, int a, int ndim,
                                            const int edge[3]) {
  const int n[3]{a!=0 ? 2 : 1, a!=1 && ndim>=2 ? 2 : 1, a!=2 && ndim>=3 ? 2 : 1};
  OhmicSample avg{};
  for (int k=0; k<n[2]; ++k) for (int j=0; j<n[1]; ++j) for (int i=0; i<n[0]; ++i) {
    const auto s=cells(edge[0]-i,edge[1]-j,edge[2]-k);
    avg.g.xx+=s.g.xx; avg.g.xy+=s.g.xy; avg.g.xz+=s.g.xz;
    avg.g.yy+=s.g.yy; avg.g.yz+=s.g.yz; avg.g.zz+=s.g.zz;
    avg.current.x+=s.current.x; avg.current.y+=s.current.y; avg.current.z+=s.current.z;
    avg.wv.x+=s.wv.x; avg.wv.y+=s.wv.y; avg.wv.z+=s.wv.z;
    avg.charge+=s.charge; avg.eta+=s.eta;
  }
  const double w=1./(n[0]*n[1]*n[2]);
  avg.g={w*avg.g.xx,w*avg.g.xy,w*avg.g.xz,w*avg.g.yy,w*avg.g.yz,w*avg.g.zz};
  avg.current=scale(avg.current,w); avg.wv=scale(avg.wv,w);
  avg.charge*=w; avg.eta*=w;
  return avg;
}

// Athena G0-prime first lowers the separately averaged current at each
// edge. This is not the interpolation of a cell-centered resistive EMF.
template <typename Cells>
AGN_PILOT_INLINE double own_edge_current(const Cells& cells, int d, int ndim,
                                           const int edge[3]) {
  const auto avg=sample_at_edge(cells,d,ndim,edge);
  return component(avg.g.lower(avg.current),d);
}

template <typename Currents>
AGN_PILOT_INLINE double transverse_edge_current(const Currents& currents, int a, int b,
                                                 int ndim, const int edge[3]) {
  const int na=a<ndim ? 2 : 1, nb=b<ndim ? 2 : 1;
  double sum=0.;
  for (int i=0; i<na; ++i) for (int j=0; j<nb; ++j) {
    int q[3]{edge[0],edge[1],edge[2]};
    q[a]+=i; q[b]-=j;
    sum+=currents(b,q[0],q[1],q[2]);
  }
  return sum/(na*nb);
}

template <typename Currents>
AGN_PILOT_INLINE double collocated_ohmic_emf(const OhmicSample& avg, const Currents& currents,
                                             int a, int ndim, const int edge[3]) {
  if (avg.eta==0.) return 0.;
  double j[3];
  for (int b=0; b<3; ++b)
    j[b]=a==b ? component(avg.g.lower(avg.current),a)
              : transverse_edge_current(currents,a,b,ndim,edge);
  const auto ju=raise(avg.g,::sqrt(spatial_det(avg.g)),{j[0],j[1],j[2]});
  return component(covariant_emf(project(avg.g,avg.wv,ju,avg.charge),avg.eta),a);
}

// Face integration uses the same *resistive-only* synchronized edges as CT.
// No independent positive heat source is inserted into conserved total energy.
template <typename Edges>
AGN_PILOT_INLINE double average_edge_on_face(const Edges& emf, int a, int b, int ndim,
                                              const int face[3]) {
  const int c=3-a-b;
  int other[3]{face[0],face[1],face[2]};
  other[c]+=c<ndim ? 1 : 0;
  return 0.5*(emf(b,face[0],face[1],face[2])+emf(b,other[0],other[1],other[2]));
}

// Reproduce the Athena G0-prime flux as *implemented*: it adds the GR
// cross product to T^a_t, not to -T^a_t. KHARMA adds a rest-mass term and
// densitizes T^a_t. The rest-mass flux has no resistive correction.
// This comparison convention is not a relativistic Poynting-flux derivation.
template <typename Edges>
AGN_PILOT_INLINE double g0_matched_energy_flux(const Edges& emf, SpatialMetric g, Vector B,
                                                double lapse, int a, int ndim,
                                                const int face[3]) {
  const int b=(a+1)%3, c=(a+2)%3;
  const auto b_cov=g.lower(B);
  return lapse*(average_edge_on_face(emf,a,b,ndim,face)*component(b_cov,c)
               -average_edge_on_face(emf,a,c,ndim,face)*component(b_cov,b));
}

} // namespace agn_pilot

#undef AGN_PILOT_INLINE
