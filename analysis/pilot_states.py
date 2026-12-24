"""Choose four probe starts from the unforced KHARMA pilot reference only."""

import argparse
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

from agn_corona.kharma_history import read_history


MATURE = (500., 1000.)
PROBE_WINDOW = (500., 900.)
BRANCH_AGE = 16.
NONAXIS_SCREEN = .01


def _faces(chunks, n):
    by_position = {}
    for p, f in chunks:
        p, f = int(p), np.asarray(f)
        if p in by_position and not np.array_equal(by_position[p],f):
            raise ValueError('same logical coordinate has inconsistent block faces')
        by_position[p] = f
    rows = [by_position[i] for i in range(n)]
    if any(not np.isfinite(f).all() or np.any(np.diff(f)<=0.) for f in rows):
        raise ValueError('invalid native face coordinates')
    if any(abs(a[-1]-b[0])>8*np.finfo(float).eps*max(1.,abs(a[-1]),abs(b[0]))
           for a,b in zip(rows[:-1],rows[1:])):
        raise ValueError('restart block-face seam does not match')
    return np.concatenate([np.concatenate([f[:-1] for f in rows]),rows[-1][-1:]])


def native_mks_faces(h):
    """Reconstruct the full uniform native faces from one accepted dump."""
    location, levels = h['LogicalLocations'][...], h['Levels'][...]
    if (location.ndim!=2 or location.shape[1]!=3 or not len(location)
            or len(levels)!=len(location) or len(np.unique(levels))!=1
            or not np.issubdtype(location.dtype,np.integer) or np.any(location<0)):
        raise ValueError('nonempty uniform logical block grid required')
    counts = tuple(map(int,location.max(axis=0)+1))
    if len(np.unique(location,axis=0))!=len(location) or np.prod(counts)!=len(location):
        raise ValueError('duplicate or missing uniform mesh blocks')
    return tuple(_faces(zip(location[:,d],h[f'Locations/{axis}'][...]),n)
                 for d,(axis,n) in enumerate(zip('xyz',counts)))


def nonaxis_density(h, spin=.5, hslope=.3):
    """Proper-volume weighted non-axisymmetric rho contrast in r=3--8."""
    location, levels = h['LogicalLocations'][...], h['Levels'][...]
    data = h['prims.rho']
    if (location.shape!=(len(data),3) or len(np.unique(levels))!=1 or data.ndim!=4
            or data.dtype!=np.float64 or int(h['Info'].attrs.get('IncludesGhost',0))!=0):
        raise ValueError('full-precision uniform interior restart required')
    nx, ny, nz = map(int,location.max(axis=0)+1)
    if (np.any(location<0) or len(np.unique(location,axis=0))!=nx*ny*nz
            or len(location)!=nx*ny*nz):
        raise ValueError('restart must contain exactly the uniform logical block grid')
    nk, nj, ni = data.shape[1:]
    rho = np.empty((nz*nk,ny*nj,nx*ni),np.float64)
    for b,(i,j,k) in enumerate(location):
        rho[k*nk:(k+1)*nk,j*nj:(j+1)*nj,i*ni:(i+1)*ni] = data[b]
    if not np.isfinite(rho).all() or np.any(rho<=0.):
        raise ValueError('nonphysical density in the native restart')
    faces = native_mks_faces(h)
    x, y, _ = [.5*(f[1:]+f[:-1]) for f in faces]
    r = np.exp(x)
    use = (r>=3.)&(r<8.)
    if not np.any(use) or rho.shape[0]<2:
        raise ValueError('non-axisymmetric density diagnostic needs cells in r=3--8')
    th = np.pi*y + .5*(1.-hslope)*np.sin(2.*np.pi*y)
    area = r[None,:]**2+spin**2*np.cos(th[:,None])**2
    metric = area*np.sin(th[:,None])*np.sqrt(1.+2.*r[None,:]/area)
    dthdx = np.pi*(1.+(1.-hslope)*np.cos(2.*np.pi*y))
    wr = (np.diff(faces[0])*r)[None,:]
    wth = (np.diff(faces[1])*dthdx)[:,None]
    wph = np.diff(faces[2])
    volume = wph[:,None,None]*(metric*wr*wth)[None,:,:]
    mean = np.average(rho,axis=0,weights=wph)
    num = np.sum(volume[...,use]*(rho[...,use]-mean[...,use])**2)
    den = np.sum(volume[...,use]*rho[...,use]**2)
    return float(np.sqrt(num/den))


def screen_late_activity(h):
    """Require the two heat readouts to be resolved in four late windows."""
    time = h['time']
    if time[-1]!=MATURE[1] or time[0]>MATURE[0]:
        raise ValueError('natural trajectory does not cover the declared late support')
    out = []
    edges = np.linspace(*MATURE,5)
    for a,b in zip(edges[:-1],edges[1:]):
        use = (time>=a)&(time<b)
        w = time[use]
        if len(w)<400 or w[0]-a>.35 or b-w[-1]>.35 or np.max(np.diff(w))>.35:
            raise ValueError('missing natural history samples in a late window')
        result = dict(begin=float(a),end=float(b),samples=len(w))
        for region in ('receiver','source'):
            qp = h[region]['qp'][use]
            norm = float(qp.mean())
            rms = float(qp.std())
            if norm<=0. or rms<=64*np.finfo(float).eps*max(1.,abs(norm)):
                raise ValueError(f'{region} heating fluctuations are unresolved in {a:g}--{b:g}')
            result[region] = dict(mean_qp=norm,rms_qp=rms)
        out.append(result)
    return out


def select(directory, cutoff):
    """Keep a locked cadence and maximize coverage of pre-event orientation."""
    history_file, = directory.glob('*.hst')
    h = read_history(history_file)
    activity = screen_late_activity(h)
    candidates = []
    for path in sorted(directory.glob('*.rhdf')):
        with h5py.File(path) as f:
            t, cycle = (f['Info'].attrs[x] for x in ('Time','NCycle'))
            if not PROBE_WINDOW[0]<=t<=PROBE_WINDOW[1]:
                continue
            rows = np.flatnonzero((h['time']==t)&(h['cycle']==cycle))
            if len(rows)!=1:
                raise ValueError(f'{path}: no single exact-clock history row')
            j = rows[0]
            predicate = nonaxis_density(f)
            row = dict(time=float(t),cycle=int(cycle),checkpoint=str(path),
                       rho_nonaxis=predicate)
            if h['receiver']['orientation_defined'][j]:
                row['orientation'] = float(h['receiver']['orientation'][j])
            row['eligible'] = 'orientation' in row and predicate>=NONAXIS_SCREEN
            candidates.append(row)
    order = sorted((r for r in candidates if r['eligible']),key=lambda r:(r['orientation'],r['time']))
    possibilities = [v for v in itertools.combinations(range(len(order)),4)
        if np.all(np.diff(sorted(order[i]['time'] for i in v))>=BRANCH_AGE)]
    if not possibilities:
        raise ValueError('fewer than four nonoverlapping qualified pilot histories')
    targets = np.linspace(0,len(order)-1,4)
    winner = min(possibilities,key=lambda p:sum((x-y)**2 for x,y in zip(p,targets)))
    states = []
    for rank,i in enumerate(winner,1):
        row = order[i]
        states.append(dict(row,predicted_rank=rank,
            predicted_sign=int(np.sign(row['orientation']-cutoff))))
    return dict(natural_history=str(history_file),late_activity=activity,
        candidate_window=PROBE_WINDOW,nonaxis_density_screen=NONAXIS_SCREEN,
        minimum_time_separation=BRANCH_AGE,all_candidates=candidates,
        orientation_cutoff_from_2d=cutoff,states=states)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('natural_directory',type=Path)
    p.add_argument('orientation_plan',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    cutoff = float(json.loads(a.orientation_plan.read_text())['cutoff'])
    if not np.isfinite(cutoff):
        raise ValueError('finite frozen orientation cutoff required')
    result = select(a.natural_directory.resolve(),cutoff)
    with a.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(result['states'],indent=2))


if __name__=='__main__':
    main()
