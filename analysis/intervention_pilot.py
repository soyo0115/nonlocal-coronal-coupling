"""Native-clock checks shared by both P-line interventions."""

from functools import lru_cache

import numpy as np

from agn_corona.causal import earliest_inward_delay, earliest_radial_delay
from agn_corona.followup_results import window


@lru_cache(maxsize=8192)
def _radial_delay(inner, outer, source_inner, source_outer, spin):
    if outer < source_inner:
        return earliest_inward_delay(source_inner, outer, spin)['coordinate_delay_lower_bound']
    if inner > source_outer:
        return earliest_radial_delay(source_outer, inner, spin)['coordinate_delay_lower_bound']
    return 0.


def radial_precone_bounds(radial_faces, support, spin):
    """Earliest possible arrival per cell, using the nearest radial face.

    Use bounds of actual modified cells/faces, including discrete curl support.
    This is a sufficient exclusion region, not the full angular light cone.
    """
    faces = np.asarray(radial_faces, dtype=float)
    lo, hi = map(float, support)
    if (faces.ndim != 1 or len(faces) < 2 or not np.isfinite(faces).all()
            or np.any(np.diff(faces) <= 0.) or not (faces[0] <= lo < hi <= faces[-1])
            or not np.isfinite(spin) or abs(spin) > 1.):
        raise ValueError('ordered native Kerr-radius faces and source support required')
    horizon = 1.+np.sqrt(1.-spin**2)
    return np.array([_radial_delay(float(left), float(right), lo, hi, spin)
                     if left > horizon else 0. for left,right in zip(faces[:-1], faces[1:])])


def _trig_interval(lo, hi, offset):
    """Bounds on cos(phi-offset) over an unwrapped angle interval."""
    lo, hi = lo-offset, hi-offset
    f0, f1 = np.cos(lo), np.cos(hi)
    period = 2.*np.pi
    contains_max = np.ceil(lo/period) <= np.floor(hi/period)
    contains_min = np.ceil((lo-np.pi)/period) <= np.floor((hi-np.pi)/period)
    return np.where(contains_min, -1., np.minimum(f0,f1)), np.where(contains_max, 1., np.maximum(f0,f1))


def _product(a, b):
    p, q, r, s = a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]
    return np.minimum(np.minimum(p,q),np.minimum(r,s)), np.maximum(np.maximum(p,q),np.maximum(r,s))


def _cartesian_box(box, spin):
    r, th, ph = (tuple(map(np.asarray, v)) for v in box)
    for lo, hi in (r, th, ph):
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
            raise ValueError('finite ordered Kerr-box intervals required')
    if np.any(r[0] <= 0.) or np.any(th[0] < 0.) or np.any(th[1] > np.pi):
        raise ValueError('positive Kerr radius and theta in [0, pi] required')
    sin_th = _trig_interval(*th, np.pi/2.)
    cos_phi, sin_phi = _trig_interval(*ph, 0.), _trig_interval(*ph, np.pi/2.)
    a_sin = _product((spin,spin),sin_phi)
    a_cos = _product((spin,spin),cos_phi)
    r_cos, r_sin = _product(r,cos_phi), _product(r,sin_phi)
    # x+iy = (r+ia) exp(i phi) sin(theta); z = r cos(theta).
    return (_product(sin_th,(r_cos[0]-a_sin[1],r_cos[1]-a_sin[0])),
            _product(sin_th,(r_sin[0]+a_cos[0],r_sin[1]+a_cos[1])),
            _product(r,_trig_interval(*th,0.)))


def cartesian_precone_bounds(cell_boxes, source_box, spin):
    """Conservative arrival bounds for angularly localized Kerr-Schild drives.

    Inputs are three (lower,upper) intervals in embedded (r,theta,phi);
    each cell interval can be a broadcast array, including r-dependent polar
    boundaries. Source intervals include all modified cells/faces. In the
    Kerr-Schild Cartesian chart, g = flat + 2H l*l with H>=0 for r>0, so
    causal paths have Euclidean coordinate speed <=1. The distance between
    enclosing Cartesian boxes underestimates the true coordinate distance.
    No claim is made about points not excluded by this bound.
    """
    if not np.isfinite(spin) or abs(spin)>1.:
        raise ValueError('physical spin required')
    c = _cartesian_box(cell_boxes, spin)
    s = _cartesian_box(source_box, spin)
    delta = [np.maximum(0.,np.maximum(lc-hs,ls-hc)) for (lc,hc),(ls,hs) in zip(c,s)]
    dist = np.sqrt(sum(x*x for x in delta))
    # Round interval arithmetic down at the diagnostic threshold.
    scale = np.maximum(cell_boxes[0][1], source_box[0][1])
    return np.maximum(0., dist-64.*np.finfo(float).eps*np.maximum(1.,scale))


def check_precone(age, bounds, control, target, roundoff_units=64.):
    """Pointwise comparison on paired native fields (grid bounds on trailing axes)."""
    bounds = np.asarray(bounds)
    if not np.isfinite(age) or age < 0. or not np.isfinite(roundoff_units) or roundoff_units <= 0.:
        raise ValueError('nonnegative native age and fixed positive tolerance required')
    if not control or control.keys() != target.keys():
        raise ValueError('the same declared physical fields must enter both branches')
    if bounds.ndim<1 or not np.isfinite(bounds).all() or np.any(bounds<0.):
        raise ValueError('finite nonnegative arrival bounds required')
    outside = bounds > age
    metrics = {}
    for name, c in control.items():
        a = target[name]
        if (c.dtype != np.dtype('float64') or a.dtype != c.dtype or c.shape != a.shape
                or c.ndim<bounds.ndim or c.shape[-bounds.ndim:] != bounds.shape):
            raise ValueError('paired full-precision native fields on the same grid required')
        cc, aa = c[...,outside], a[...,outside]
        if not (np.isfinite(cc).all() and np.isfinite(aa).all()):
            raise ValueError('nonfinite pre-cone samples must not be masked')
        ratio = abs(aa-cc)/(np.finfo(c.dtype).eps*np.maximum(1.,abs(cc)))
        metrics[name] = dict(cells=cc.size, max_roundoff_units=float(np.max(ratio,initial=0.)),
                             violations=int(np.count_nonzero(ratio>roundoff_units)))
    return dict(age=float(age), outside_cells=int(outside.sum()),
                **({'outside_radius_bins':int(outside.sum())} if bounds.ndim==1 else {}),
                fields=metrics)


def check_mks_phdf_pair(control_path, target_path, onset, source_box, spin, hslope,
                        fields, roundoff_units=64.):
    """Stream the native blocks of one exact-clock pair on a modified KS grid.

    `source_box` is the embedded bounding box of all modified cells/faces,
    not just the analytic envelope. This reader is for logarithmic MKS
    only, not FMKS or generic warped grids. The launch record must specify
    that coordinate convention and full-precision, ghost-free output.
    """
    import h5py

    numbers = (onset, spin, hslope, roundoff_units)
    fields = tuple(fields)
    if (not np.isfinite(numbers).all() or abs(spin)>1. or not 0.<hslope<2.
            or roundoff_units<=0. or not fields or len(set(fields))!=len(fields)):
        raise ValueError('MKS geometry and unique compared field names required')
    totals = {f:dict(cells=0, max_roundoff_units=0., violations=0) for f in fields}
    tested = 0
    with h5py.File(control_path) as control, h5py.File(target_path) as target:
        attrs = [f['Info'].attrs for f in (control,target)]
        t, cycle = attrs[0]['Time'], attrs[0]['NCycle']
        if t!=attrs[1]['Time'] or cycle!=attrs[1]['NCycle'] or not np.isfinite(t) or t<onset:
            raise ValueError('different native clocks, or invalid age, in the paired files')
        if any(int(a.get('IncludesGhost', 0))!=0 for a in attrs):
            raise ValueError('ghost-free interior dumps required')
        for name in ('LogicalLocations','Levels','Locations/x','Locations/y','Locations/z'):
            if not np.array_equal(control[name][...],target[name][...]):
                raise ValueError(f'different native mesh/block layout in {name}')
        x, y, z = (control[f'Locations/{d}'] for d in 'xyz')
        nblocks = len(x)
        if not nblocks or len(set(control['Levels'][...].tolist()))!=1:
            raise ValueError('a nonempty uniform CT mesh is required')
        all_r = np.exp(np.unique(x[...]))
        r_lo, r_hi = source_box[0]
        if not all_r[0]<=r_lo<r_hi<=all_r[-1]:
            raise ValueError('source radial support is not contained in the snapshot')
        for f in fields:
            a, c = target[f], control[f]
            if a.shape!=c.shape or a.shape[0]!=nblocks or a.dtype!=np.float64 or c.dtype!=np.float64:
                raise ValueError(f'{f}: aligned float64 block arrays required')

        for b in range(nblocks):
            r, th, phi = np.exp(x[b]), np.asarray(y[b]), np.asarray(z[b])
            if (any(not np.isfinite(coord).all() or len(coord)<2 or np.any(np.diff(coord)<=0.)
                    for coord in (r,th,phi)) or th[0]<0. or th[-1]>1.):
                raise ValueError('invalid native MKS block faces')
            th = np.pi*th + .5*(1.-hslope)*np.sin(2.*np.pi*th)
            horizon = 1.+np.sqrt(1.-spin**2)
            radial = np.array([_radial_delay(float(a),float(c),r_lo,r_hi,spin)
                if a>horizon else 0. for a,c in zip(r[:-1],r[1:])])
            bounds = cartesian_precone_bounds(((r[:-1][None,None,:],r[1:][None,None,:]),
                (th[:-1][None,:,None],th[1:][None,:,None]),
                (phi[:-1][:,None,None],phi[1:][:,None,None])),source_box,spin)
            bounds = np.maximum(bounds,radial[None,None,:])
            c, a = ({name:file[name][b] for name in fields} for file in (control,target))
            if t==onset and any(not np.array_equal(c[f],a[f]) for f in fields):
                raise ValueError('declared initial-state pair is not identical')
            scores = check_precone(float(t-onset),bounds,c,a,roundoff_units)
            tested += scores['outside_cells']
            for f, item in scores['fields'].items():
                for key in ('cells','violations'):
                    totals[f][key] += item[key]
                totals[f]['max_roundoff_units'] = max(totals[f]['max_roundoff_units'],item['max_roundoff_units'])
    return dict(time=float(t),cycle=int(cycle),age=float(t-onset),outside_cells=tested,
                fields=totals)


def receiver_baseline(control, nominal, tiny, score_window, max_clock_gap):
    """Fixed signed and norm contrasts on exact common (time, heat) samples."""
    inputs = []
    for (t, q) in (control, nominal, tiny):
        t, q = np.asarray(t), np.asarray(q)
        if (t.ndim != 1 or q.shape != t.shape or len(t)<2 or np.any(np.diff(t)<=0.)
                or not np.isfinite(t).all() or not np.isfinite(q).all()):
            raise ValueError('strictly ordered finite native heat histories required')
        inputs.append((t,q))
    common = np.intersect1d(np.intersect1d(inputs[0][0], inputs[1][0]), inputs[2][0])
    if len(common)<2:
        raise ValueError('no exact clock intersection')
    c, a, z = [q[np.searchsorted(t,common)] for t,q in inputs]
    left,right = np.searchsorted(common,score_window)
    surrounding = common[max(0,left-1):right+1]
    if len(surrounding)<2 or np.max(np.diff(surrounding)) > max_clock_gap:
        raise ValueError('common native samples do not resolve the fixed score window')
    t, signal = window(common,a-c,*score_window)
    _, baseline = window(common,z-c,*score_window)
    _, control_scale = window(common,np.maximum(1.,abs(c)),*score_window)
    signal_norm, baseline_norm = (float(np.sqrt(np.trapz(q*q,t))) for q in (signal, baseline))
    arithmetic_floor = float(64.*np.finfo(float).eps*np.sqrt(np.trapz(control_scale**2,t)))
    return dict(signal_norm=signal_norm, baseline_norm=baseline_norm,
        signal_signed=float(np.trapz(signal,t)), baseline_signed=float(np.trapz(baseline,t)),
        signal_over_baseline=signal_norm/baseline_norm if baseline_norm else None,
        receiver_roundoff_norm=arithmetic_floor,
        exceeds_three_times_baseline=bool(signal_norm>arithmetic_floor and signal_norm>=3.*baseline_norm),
        common_native_samples=int(np.count_nonzero((common>=t[0]) & (common<=t[-1]))))


def magnetic_difference_energy(control, target, spatial_metric, proper_volume):
    """Separate positive perturbation energy and signed inventory change.

    Supply paired Eulerian B^i at the same clock in the same coordinate
    basis, gamma_ij and cell proper volume, already restricted to the
    declared source support. These energies are not Killing work or heat.
    """
    c, a, metric, vol = (np.asarray(v, dtype=np.float64) for v in
        (control, target, spatial_metric, proper_volume))
    shape = vol.shape
    if (c.shape!=shape+(3,) or a.shape!=c.shape or metric.shape!=shape+(3,3)
            or not vol.size or np.any(vol<=0.)
            or not all(np.isfinite(x).all() for x in (c,a,metric,vol))):
        raise ValueError('aligned finite fields, spatial metric and positive volume required')
    if not np.allclose(metric,np.swapaxes(metric,-1,-2),atol=1.e-14,rtol=1.e-14):
        raise ValueError('symmetric spatial metric required')
    # Sylvester's criterion avoids an eigendecomposition per cell.
    if (np.any(metric[...,0,0]<=0.) or
        np.any(metric[...,0,0]*metric[...,1,1]-metric[...,0,1]**2<=0.) or
        np.any(np.linalg.det(metric)<=0.)):
        raise ValueError('positive-definite spatial metric required')
    inner = lambda x,y: float(np.sum(vol*np.einsum('...i,...ij,...j->...',x,metric,y)))
    delta = a-c
    self_energy = .5*inner(delta,delta)
    cross = inner(c,delta)
    # The identity is stable even for the 1e-6 geometry branch. The direct
    # subtraction is retained only as an independent cancellation check.
    control_energy = .5*inner(c,c)
    direct = .5*inner(a,a)-control_energy
    return dict(positive_difference_energy=self_energy, cross_energy=cross,
                control_magnetic_energy=control_energy,
                signed_magnetic_inventory_change=self_energy+cross,
                direct_inventory_change=direct,
                signed_change_subtraction_error=direct-self_energy-cross)
