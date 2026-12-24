"""Paired gate-margin census. Cell incidences, not independent offspring."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

from agn_corona.pline_sheet_modes import labels


CUTS = (0., .80, .90, .95, .99, 1., 1.01, 1.05, 1.10, 1.20, np.inf)
BINS = [f'{a:g}:{b:g}' for a,b in zip(CUTS,CUTS[1:])]
META = dict(bins=BINS, margin='m=cut^2 W-X; normalized m/(cut^2 W)=1-(alpha/cut)^2',
            receiver='3<=r<5; 0.35<=abs(latitude)<0.8; common grid; no extra floor cuts',
            scope='Control density eligible; half-open bins in alpha/cut. Components >=2 face-adjacent near cells. Static connection is not arrival. No statistical independence of pixels, times or overlapping controls.',
            definitions='Crossings require control and probe dense. Noise-supported if abs(delta normalized margin) >5x max tiny and all tiny retain control joint class. Detached means no face-adjacent active control on that frame. Not a birth count.')


def neighbors(mask):
    result = ndi.binary_dilation(mask)
    if mask.ndim == 3:
        result[0] |= mask[-1]
        result[-1] |= mask[0]
    return result


def zones(line, horizon):
    return {'all':np.ones_like(line,dtype=bool), 'hit':np.isfinite(line),
            'miss':~np.isfinite(line), 'early':line<=horizon}


def distribution(c, vol, line=None, horizon=10.):
    a, dense = c['ratio'], c['dense']
    near = dense & (a>=.9) & (a<1.)
    touch = neighbors(c['above'])
    lab = labels(near[None])[0]
    sizes = np.bincount(lab.ravel())
    ids = np.flatnonzero(sizes>=2)
    ids = ids[ids!=0]
    count = lambda m: int(np.isin(ids, np.unique(lab[m])).sum())
    m = (1.-a**2)*c['inertia']*c['cut']**2
    qs = [.01,.1,.5,.9,.99]
    out = dict(patches=len(ids),touching=count(touch),active=int(c['above'].sum()),
               cut=c['cut'],raw_margin_dense_quantiles=np.quantile(m[dense],qs).tolist(),
               quantile_levels=qs,groups={})
    if line is not None:
        out.update(hit_patches=count(np.isfinite(line)),early_patches=count(line<=horizon))
    groups = zones(line,horizon) if line is not None else {'all':dense}
    for key,z in groups.items():
        k = dense&z
        hist = lambda weights: np.histogram(a[k],bins=CUTS,weights=weights)[0].tolist()
        out['groups'][key] = dict(cells=int(k.sum()),cell_bins=hist(None),volume_bins=hist(vol[k]),
             heat_bins=hist((vol*c['heat'])[k]),near=int((near&k).sum()),near_detached=int((near&k&~touch).sum()))
    return out


def contrast(c, p, tiny, vol, line, horizon):
    a = c['ratio']
    dense = c['dense'] & p['dense']
    d = p['ratio']**2 - a**2
    dq = p['heat'] - c['heat']
    db = np.linalg.norm(p['B']-c['B'],axis=0)
    noise = lambda f: np.maximum.reduce([abs(f(t)) for t in tiny])
    dfloor = noise(lambda t:t['ratio']**2-a**2)
    bfloor = noise(lambda t:np.linalg.norm(t['B']-c['B'],axis=0))
    qfloor = noise(lambda t:t['heat']-c['heat'])
    agree = np.logical_and.reduce([t['above']==c['above'] for t in tiny])
    # Keep roundoff-size effects out of the local perturbation footprint.
    supported = (abs(d)>5.*dfloor) & (abs(d)>64.*np.finfo(float).eps*np.maximum(1.,a**2)) & agree
    magnetic = (db>5.*bfloor)&(db>64.*np.finfo(float).eps*np.linalg.norm(c['B'],axis=0))
    high = p['above']&~c['above']
    low = ~p['above']&c['above']
    up, down = high&dense, low&dense
    attached = neighbors(c['above'])
    near = dense&(a>=.9)&(a<1.)
    groups = {}
    for key,z in zones(line,horizon).items():
        k = near&z
        groups[key] = {name:int((k&w).sum()) for name,w in dict(
            at_risk=k,magnetic=magnetic,towards=magnetic&supported&(d>0),
            away=magnetic&supported&(d<0),up=up,up_supported=up&supported,
            up_magnetic=up&magnetic&supported,up_detached=up&supported&~attached).items()}
    rows = []
    for i in np.argwhere(high|low):
        k = tuple(i)
        rows.append(dict(index=i.tolist(),up=bool(high[k]),dense_pair=bool(dense[k]),
            ratio_C=float(a[k]),ratio_P=float(p['ratio'][k]),supported=bool(supported[k]),
            adjacent=bool(attached[k]),field_above_noise=bool(magnetic[k]),
            heat_dV=float(dq[k]*vol[k]),static_hit=bool(np.isfinite(line[k]))))
    qinc = vol*dq
    sig = abs(dq)>5.*qfloor
    return dict(groups=groups,changes=rows,n_tiny=len(tiny),
                joint_up=int(high.sum()),joint_down=int(low.sum()),rho_or_mixed=int(((high|low)&~dense).sum()),
                up_supported=int((up&supported).sum()),down_supported=int((down&supported).sum()),
                tiny_changes=[int((t['above']!=c['above']).sum()) for t in tiny],
                heat_abs=float(abs(qinc).sum()),heat_abs_supported=float(abs(qinc[sig]).sum()),
                heat_abs_crossing=float(abs(qinc[high|low]).sum()),
                heat_abs_near=float(abs(qinc[near]).sum()),
                heat_abs_active_both=float(abs(qinc[c['above']&p['above']]).sum()))


def read_2d(epoch,driver):
    from agn_corona.pline_archive_modes import OUT, PLAN, WORK, RUN, family, snapshots, read, map_lines
    plan = json.loads(PLAN.read_text())
    state = next(s for s in plan['states'] if s['epoch']==epoch)
    src = Path(state['source'])
    x = family(src)
    r, lat = x['r'],abs(x['t']-np.pi/2)
    rec = (r>=3.)&(r<5.)&(lat>=.35)&(lat<.8)
    i,j = np.where(rec)
    box = np.s_[i.min():i.max()+1,j.min():j.max()+1]
    line = map_lines(x)[0][box]
    vol = x['w'][box]
    cut = float(x['p']['problem'].get('eta_alpha_crit',x['p']['diffusion'].get('eta_alpha_crit',0.)))
    if cut<=0: raise ValueError('missing current threshold')
    def frame(path):
        q = read(path,x,rec)
        f = {'cut':cut}
        for name in ['ratio','above','dense','inertia','B','heat']:
            f[name] = np.zeros(q[name].shape[:-1]+vol.shape,dtype=q[name].dtype)
            f[name][...,rec[box]] = q[name]
        return f
    origin = state['clock']
    ctrl = {k:q for h in plan['natural_histories'] for k,q in snapshots(Path(h).parent).items()}
    if driver=='eta':
        arms = [ctrl]+[snapshots(RUN/str(epoch)/n) for n in ['strong','tiny_one','tiny_two']]
    else:
        arms = [snapshots(WORK/str(epoch)/n) for n in ['C',driver+'_minus',driver+'_tiny1',driver+'_tiny2']]
    clocks = sorted(k for k in set.intersection(*map(set,arms)) if 0.<k[0]-origin<10.003)
    if len(clocks)<5: raise ValueError('common clocks missing')
    result = dict(meta=META,epoch=epoch,source=str(src),origin=origin,driver=driver,
                  shape=list(vol.shape),launch=distribution(frame(src),vol,line),samples=[])
    for k in clocks:
        c,p,t1,t2 = [frame(arm[k]) for arm in arms]
        result['samples'].append(dict(age=k[0]-origin,cycle=int(k[1]),dist=distribution(c,vol,line),
               event=contrast(c,p,[t1,t2],vol,line,10.)))
    if epoch==626 and driver=='eta':
        result['natural'] = [dict(time=t,cycle=int(n),dist=distribution(frame(path),vol))
                             for (t,n),path in sorted(ctrl.items()) if 619<=t<672.01]
    write(OUT/f'margins_{epoch}_{driver}.json',result)


def write(dest,result):
    dest.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(dest,flush=True)


if __name__=='__main__':
    read_2d(int(sys.argv[1]),sys.argv[2])
