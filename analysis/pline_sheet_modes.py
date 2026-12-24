"""Common, resolution-limited sheet and polarization estimators for native pairs."""
import numpy as np
from scipy import ndimage as ndi


def ratio(x,y):
    return float(x/y) if y>0 else None


def labels(mask):
    # Time is axis zero. The 3D native spatial order is (phi, theta, r).
    lab,n=ndi.label(mask)
    if mask.ndim==4 and n:
        edges=np.unique(np.stack((lab[:,0],lab[:,-1]),axis=-1).reshape(-1,2),axis=0)
        parent=np.arange(n+1)
        def root(k):
            while parent[k]!=k:
                k=parent[k]
            return k
        for a,b in edges:
            if a and b:
                parent[root(b)]=root(a)
        lab=np.array([root(j) for j in range(n+1)])[lab]
    return lab


def tracks(active, reference, clock, line_time, pre, supported, dq, db2, wave, weights):
    """Count births unmatched over their entire lifetime, not split pixels."""
    lab=labels(active)
    other=ndi.maximum_filter(reference,size=3,mode=('constant','wrap','constant','constant')
                             if active.ndim==4 else 'constant')
    rows=[]
    for k,idx in enumerate(ndi.find_objects(lab),1):
        if not idx or idx[0].stop-idx[0].start<2:
            continue
        a=lab[idx]==k
        count=a.reshape(len(a),-1).sum(axis=1)
        if not np.any((count[1:]>=2)&(count[:-1]>=2)):
            continue
        j=idx[0].start
        region=idx[1:]
        visit=line_time[region][a.any(axis=0)]
        t=clock[idx[0]]
        prior=pre[region][a[0]]
        connected=np.isfinite(visit)
        w=weights[region]
        rate=(a*dq[idx]*w).reshape(len(a),-1).sum(axis=1)
        rows.append(dict(start=float(clock[j]),end=float(t[-1]),left_censored=j==0,
            right_censored=idx[0].stop==len(clock),n_cells_max=int(count.max()),
            unmatched=not np.any(other[idx]&a),exact_unmatched=not np.any(reference[idx]&a),
            source_connected=bool(connected.any()),tA_min=float(visit.min()) if connected.any() else None,
            near_at_launch=bool(((prior>=.9)&(prior<1.)).any()),
            resolved_excess=bool((supported[idx]&a).any()),
            signed_heat=float(np.trapz(rate,t)),positive_heat=float(np.trapz(
                (a*np.maximum(dq[idx],0.)*w).reshape(len(a),-1).sum(axis=1),t)),
            max_snapshot_magnetic_deficit=float(np.max(np.maximum(0.,
                -(db2[idx]*w*a.any(axis=0)).reshape(len(a),-1).sum(axis=1)))),
            max_snapshot_delta_B_energy=float((wave[idx]*w*a.any(axis=0)).reshape(len(a),-1).sum(axis=1).max())))
    return rows


def count_pair(control,probe,times,line_time,initial,supported,dq,du,pert,volume):
    x=tracks(probe,control,times,line_time,initial,supported,dq,du,pert,volume)
    y=tracks(control,probe,times,line_time,initial,supported,-dq,-du,pert,volume)
    result={}
    for key,field in [('primary','unmatched'),('no_dilation','exact_unmatched')]:
        born=[r for r in x if r[field] and not r['left_censored']]
        lost=[r for r in y if r[field] and not r['left_censored']]
        result[key]=dict(B_gross=len(born),lost=len(lost),B_net=len(born)-len(lost),
            gross_connected=sum(r['source_connected'] for r in born),
            gross_near=sum(r['near_at_launch'] for r in born),
            gross_resolved_heat=sum(r['resolved_excess'] for r in born))
    result.update(control_sheets=len(y),probe_sheets=len(x),
        connected_control=sum(r['source_connected'] for r in y),
        connected_probe=sum(r['source_connected'] for r in x),
        censored_probe=sum(r['left_censored'] for r in x),
        probe_tracks=x,control_tracks=y)
    return result


def dot(a,b):
    return np.einsum('i...,i...->...',a,b)


def modes(c,s,w):
    """Normal-frame transverse polarization and approximate Walen balance."""
    b=c['B']
    db=s['B']-b
    dv=s['v']-c['v']
    b2=dot(b,b)
    bhat=b/np.sqrt(np.maximum(b2,1.e-60))
    along=dot(db,bhat)
    perp=db-bhat*along
    vp=dv-bhat*dot(dv,bhat)
    def norm(a):
        return float(np.sum(w*a))
    out=dict(magnetic=norm(dot(db,db)),background=norm(b2),
             parallel=norm(along**2),transverse=norm(dot(perp,perp)),
             dv2=norm(dot(dv,dv)),dv_parallel2=norm(dot(dv,bhat)**2))
    if 'inertia' in c and 'pressure' in s:
        z=vp*np.sqrt(c['inertia'])
        p0=c['pressure']
        out.update(walen_v2=norm(dot(z,z)),walen_dot=norm(dot(z,perp)),
            walen_abs=norm(abs(dot(z,perp))),density=norm((s['rho']-c['rho'])**2),
            density0=norm(c['rho']**2),pressure=norm((s['pressure']-p0)**2),pressure0=norm(p0**2))
    return out


def summary(t,series):
    if len(t)<2:
        return None
    keys=set.intersection(*(set(r) for r in series))
    x={k:float(np.trapz([r[k] for r in series],t)) for k in keys}
    out=dict(samples=len(t),age=[float(t[0]),float(t[-1])],
             perpendicular_fraction=ratio(x['transverse'],x['magnetic']),
             parallel_fraction=ratio(x['parallel'],x['magnetic']),
             dv_parallel_fraction=ratio(x['dv_parallel2'],x['dv2']),
             delta_B_L2=float(np.sqrt(x['magnetic'])),delta_B_relative=float(np.sqrt(x['magnetic']/x['background'])))
    if 'inertia' in series[0] or 'walen_v2' in x:
        den=np.sqrt(x['walen_v2']*x['transverse'])
        out.update(walen_cosine=ratio(x['walen_dot'],den),walen_unsigned=ratio(x['walen_abs'],den),
                   walen_power_ratio=ratio(x['walen_v2'],x['transverse']),
                   delta_rho_relative=float(np.sqrt(x['density']/x['density0'])),
                   delta_ptot_relative=float(np.sqrt(x['pressure']/x['pressure0'])))
    return out
