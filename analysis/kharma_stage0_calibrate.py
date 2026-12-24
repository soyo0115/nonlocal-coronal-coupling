"""Read native MKS restart states for source-only Stage 0 calibration."""

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.special import expit

import ks_metric as km
from agn_corona.kharma_ct_restart import global_faces
from agn_corona.pilot_states import native_mks_faces


def centers(grid):
    return tuple(.5*(a[1:]+a[:-1]) for a in grid)


def native_parameters(h):
    content = h['Input'].attrs['File']
    if isinstance(content, bytes):
        content = content.decode()
    sections = {}
    for line in content.splitlines():
        line = line.split('#', 1)[0].strip()
        if re.fullmatch(r'<[^>]+>', line):
            block = sections.setdefault(line[1:-1], {})
        elif '=' in line:
            k, v = line.split('=', 1)
            block[k.strip()] = v.strip()
    coord = sections['coordinates']
    if coord['base'] != 'spherical_ks' or coord['transform'] != 'mks':
        raise ValueError('expected native spherical Kerr-Schild MKS coordinates')
    return float(coord['a']), float(coord['hslope']), float(sections['GRMHD']['gamma']), {
        k:float(sections['agn_ohm'][k]) for k in
        ('current_cut', 'current_width', 'density_cut', 'density_width', 'eta_bg', 'eta_anom')}


def gas(h, grid, key):
    field = h[key]
    shape = np.asarray(field.shape[-3:])
    values = np.full((*field.shape[1:-3], *(len(a)-1 for a in grid[::-1])), np.nan)
    for n, loc in enumerate(h['LogicalLocations'][...]):
        slices = tuple(slice(i, i+w) for i, w in zip(loc[::-1]*shape, shape))
        values[(Ellipsis,*slices)] = field[n]
    if not np.isfinite(values).all():
        raise ValueError('missing or nonfinite native primitives')
    return values


def metric(x, y, spin, hslope):
    r = np.exp(x)[None, :]
    theta = (np.pi*y + .5*(1.-hslope)*np.sin(2.*np.pi*y))[:, None]
    jac = np.pi*(1.+(1.-hslope)*np.cos(2.*np.pi*y))[:, None]
    g = km.ks_metric_terms(r, theta, spin)
    gdet = g['sigma']*np.sin(theta)*r*jac
    return r, theta, g, jac, gdet


def field_and_metric(faces, grid, spin, hslope):
    x,y,_ = grid
    xc,yc,_ = centers(grid)
    r,theta,g,jac,gdet = metric(xc,yc,spin,hslope)
    det_r = metric(x,yc,spin,hslope)[-1]
    det_t = metric(xc,y,spin,hslope)[-1]
    # B_CT::BlockUtoP averages the two primitives, not the densitized faces.
    radial = faces[0]/det_r
    polar = np.divide(faces[1], det_t, out=np.zeros_like(faces[1]), where=abs(det_t)>1.e-14)
    B = np.array([.5*(radial[...,1:]+radial[...,:-1]),
                  .5*(polar[:,1:,:]+polar[:,:-1,:]),
                  .5*(faces[2][1:]+faces[2][:-1])/gdet])
    cov = (g['g_rr']*r*r, g['g_thth']*jac*jac, g['g_phph'], g['g_rph']*r)
    return r,theta,g['alpha'],gdet/g['alpha'],cov,B


def lower(v, cov):
    a,b,c,d = cov
    return np.array([a*v[0]+d*v[2], b*v[1], d*v[0]+c*v[2]])


def inner(a,b):
    return np.sum(a*b, axis=0)


def current_vector(grid, lapse, sg, cov, B, wv):
    spacing = [np.mean(np.diff(f)) for f in grid]
    if any(not np.allclose(np.diff(f),d,rtol=1.e-10,atol=0.) for f,d in zip(grid,spacing)):
        raise ValueError('uniform native log-radius and angular grids required')
    W = np.sqrt(1.+inner(wv,lower(wv,cov)))
    vel = wv/W
    gxx,gyy,gzz,gxz = cov
    block_det = gxx*gzz-gxz*gxz
    ecov = np.cross(B,wv,axisa=0,axisb=0,axisc=0)*sg/W
    eup = np.array([(gzz*ecov[0]-gxz*ecov[2])/block_det,ecov[1]/gyy,
                    (gxx*ecov[2]-gxz*ecov[0])/block_det])
    de = lapse*sg*eup
    bc = lower(B,cov)

    def differentiate(m,d):
        if d == 2:
            return (np.roll(m,-1,axis=0)-np.roll(m,1,axis=0))/(2.*spacing[d])
        return np.gradient(m,spacing[d],axis=2-d,edge_order=2)

    j = np.array([differentiate(bc[2],1)-differentiate(bc[1],2),
                  differentiate(bc[0],2)-differentiate(bc[2],0),
                  differentiate(bc[1],0)-differentiate(bc[0],1)])/sg
    charge = sum(differentiate(de[d],d) for d in range(3))/sg
    conduction = j-charge*vel
    cv = inner(conduction,lower(vel,cov))
    j2 = inner(conduction,lower(conduction,cov)) + (W*cv)**2
    return conduction+W**2*cv*vel,j2,W,vel


def conduction(grid, lapse, sg, cov, B, rho, u, wv, gam):
    _,j2,W,vel = current_vector(grid, lapse, sg, cov, B, wv)
    nB = lapse*B
    b2 = inner(nB,lower(nB,cov))/W**2 + inner(nB,lower(vel,cov))**2
    alpha_j = np.sqrt(np.maximum(j2,0.)/(rho+gam*u+b2))
    return j2,alpha_j,sg*np.prod([np.mean(np.diff(f)) for f in grid])


def source_state(path):
    with h5py.File(path) as h:
        a, hslope, gam, opt = native_parameters(h)
        faces, grid = global_faces(h)
        rho,u,wv = (gas(h,grid,k) for k in ('prims.rho','prims.u','prims.uvec'))
        time = float(h['Info'].attrs['Time'])
        cycle = int(h['Info'].attrs['NCycle'])
    r,_,lapse,sg,cov,B = field_and_metric(faces,grid,a,hslope)
    j2,alpha_j,volume = conduction(grid,lapse,sg,cov,B,rho,u,wv,gam)
    shell = np.broadcast_to((r>6.) & (r<8.), rho.shape).copy()
    # Physical polar ghosts are not in RHDF. Exclude the boundary and its neighbor.
    shell[:, :2] = False
    shell[:, -2:] = False
    dense = shell & (rho>=opt['density_cut'])
    rec = dict(time=time, cycle=cycle, old_parameters=opt,
               polar_exclusion_cells_per_side=2, shell_cells=int(np.sum(shell)),
               dense_shell_cells=int(np.sum(dense)), quantiles={},
               rotation='MKS radial, polar, and periodic azimuth derivatives')
    for name,mask in (('all_interior',shell),('density_eligible',dense)):
        if not np.any(mask) or not np.isfinite(alpha_j[mask]).all():
            raise ValueError(f'missing source gate data in {name}')
        rec['quantiles'][name] = dict(zip(('p50','p90','p95','p99'),
            np.quantile(alpha_j[mask],(.5,.90,.95,.99))))
    rec['old_cut_exceedance_eligible'] = float(np.mean(alpha_j[dense]>opt['current_cut']))
    modifier = expit(2.*(rho-opt['density_cut'])/opt['density_width'])
    w = np.zeros_like(r)
    use = (r>6.)&(r<8.)
    w[use] = np.exp(1.-1./(1.-(r[use]-7.)**2))
    candidates = {'old':opt['current_cut'],**rec['quantiles']['density_eligible']}
    rec['pulse_dose_rate_per_eta'] = {
        key:float(np.sum((volume*j2*modifier*w*expit(2.*(alpha_j-cut)/opt['current_width']))[shell]))
        for key,cut in candidates.items()}
    heat = j2*(opt['eta_bg']+opt['eta_anom']*modifier*
               expit(2.*(alpha_j-opt['current_cut'])/opt['current_width']))
    rec['old_eligible_current_sq'] = float(np.sum((j2*volume)[shell]))
    rec['old_shell_qp'] = float(np.sum((heat*volume)[shell]))
    return rec


def source_magnetic_change(control, driven):
    with h5py.File(control) as c, h5py.File(driven) as h:
        if any(c['Info'].attrs[k]!=h['Info'].attrs[k] for k in ('Time','NCycle')):
            raise ValueError('native source states do not share the same clock')
        spin, hslope, *_ = native_parameters(c)
        base,grid = global_faces(c)
        target,other = global_faces(h)
    if any(not np.array_equal(x,y) for x,y in zip(grid,other)):
        raise ValueError('native source states do not share the same grid')
    r,_,alpha,sg,cov,b = field_and_metric(base,grid,spin,hslope)
    *_,db = field_and_metric(tuple(y-x for x,y in zip(base,target)),grid,spin,hslope)
    use = np.broadcast_to((r>6.)&(r<8.), b.shape[1:]).copy()
    use[:, :2] = False
    use[:, -2:] = False
    weights = sg*alpha**2
    val = lambda w: float(np.sum((w*weights)[use]))
    return float(np.sqrt(val(inner(db,lower(db,cov)))/val(inner(b,lower(b,cov)))))


def receiver_frame(path):
    with h5py.File(path) as h:
        a, hslope, gam, opt = native_parameters(h)
        grid = native_mks_faces(h)
        keys = ('prims.rho','prims.u','prims.uvec','prims.B')
        prim = {k:gas(h,grid,k) for k in keys}
        flags = {k:gas(h,grid,k) for k in ('pflag','fflag') if k in h}
    rho,u,wv,B = prim.values()
    x,y,z = centers(grid)
    r,theta,g,jac,gdet = metric(x,y,a,hslope)
    lapse = g['alpha']
    cov = (g['g_rr']*r*r,g['g_thth']*jac*jac,g['g_phph'],g['g_rph']*r)
    j2,alpha,vol = conduction(grid,lapse,gdet/lapse,cov,B,rho,u,wv,gam)
    gate = expit(2.*(alpha-opt['current_cut'])/opt['current_width'])*expit(
        2.*(rho-opt['density_cut'])/opt['density_width'])
    q = (opt['eta_bg']+opt['eta_anom']*gate)*j2*vol
    return dict(q=q,j2=j2*vol,prim=prim,flags=flags,r=r[0],theta=theta[:,0],phi=z)


def frame_index(path, t0, max_age):
    clocks = {}
    for p in sorted(path.glob('*.phdf')):
        with h5py.File(p) as h:
            a = h['Info'].attrs
            key = float(a['Time']),int(a['NCycle'])
        if 0.<=key[0]-t0<=max_age:
            clocks[key] = p
        elif key[0]-t0>max_age and p.name.endswith('.00000.phdf') is False:
            break
    return clocks


def wall_diagnostic(repeat, control, tiny, t0):
    paths = [frame_index(path,t0,.51) for path in (repeat,control,tiny)]
    clocks = sorted(set.intersection(*(set(p) for p in paths)))
    if len(clocks)<5:
        raise ValueError('no adequate exact-clock duplicate and old-tiny frames')
    metrics = []
    for t,n in clocks:
        duplicate,c,a = [receiver_frame(p[(t,n)]) for p in paths]
        r,th,phi = (c[k] for k in ('r','theta','phi'))
        lat = abs(th-np.pi/2.)
        rows = {}
        for name,lim in (('frozen',.8),('narrow_diagnostic',.7)):
            mask = np.broadcast_to((r[None,:]>=3.)&(r[None,:]<5.)&
                (lat[:,None]>=.35)&(lat[:,None]<lim),a['q'].shape)
            idx = np.unravel_index(np.argmax(np.where(mask,abs(a['q']-c['q']),-1.)),mask.shape)
            rows[name] = dict(cells=int(np.sum(mask)),
                tiny_minus_c_qp=float(np.sum((a['q']-c['q'])[mask])),
                repeat_minus_c_qp=float(np.sum((duplicate['q']-c['q'])[mask])),
                max_local_tiny_qp_change=float((a['q']-c['q'])[idx]),
                max_local_tiny_qp_location=[r[idx[2]],th[idx[1]],phi[idx[0]]],
                repeat_flags_at_tiny_qp_max={k:float(v[idx]) for k,v in duplicate['flags'].items()},
                repeat_flags_in_band={k:int(np.count_nonzero(v[mask])) for k,v in duplicate['flags'].items()})
            for field in ('prims.u','prims.rho','prims.uvec','prims.B'):
                eps = abs(a['prim'][field]-c['prim'][field])
                scale = abs(c['prim'][field])
                if eps.ndim==4:
                    eps,scale = np.linalg.norm(eps,axis=0),np.linalg.norm(scale,axis=0)
                relative = eps/np.maximum(scale,1.e-30)
                k,j,i = np.unravel_index(np.argmax(np.where(mask,relative,-1.)),mask.shape)
                rows[name][field] = dict(local_relative=float(relative[k,j,i]),
                    location=[r[i],th[j],phi[k]],
                    repeat_flags={name:float(v[k,j,i]) for name,v in duplicate['flags'].items()})
        matches = all(np.array_equal(duplicate['prim'][key],c['prim'][key]) for key in c['prim'])
        metrics.append(dict(age=t-t0,cycle=n,repeat_material_and_b_bitwise_equal=matches,bands=rows))
    t = [r['age'] for r in metrics]
    norms = {k:float(np.sqrt(np.trapz([r['bands'][k]['tiny_minus_c_qp']**2 for r in metrics],t)))
             for k in metrics[0]['bands']}
    return dict(frames=metrics,tiny_qp_l2_0_to_last=norms,
                all_duplicate_frames_exact=all(r['repeat_material_and_b_bitwise_equal'] for r in metrics),
                scope='Old threshold, first 0.5 t_g. Sampled pflags cannot exclude events between frames. '
                      'Narrow band is diagnostic only, never used to score D1.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='+', type=Path)
    parser.add_argument('--magnetic-change', action='store_true')
    parser.add_argument('--wall-check', type=float, metavar='T_ON')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.magnetic_change:
        result = source_magnetic_change(*args.source)
    elif args.wall_check is not None:
        result = wall_diagnostic(*args.source,args.wall_check)
    else:
        result = [source_state(path) for path in args.source]
    payload = json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(payload+'\n')
    else:
        print(payload)
