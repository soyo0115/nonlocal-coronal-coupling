"""Compact full-precision regional histories for the KHARMA pilot."""

from pathlib import Path
import re

import numpy as np

from agn_corona.intervention_pilot import receiver_baseline


# Keep in lockstep with RegionColumn in the independent KHARMA build.
_COLUMNS = ('qp', 'q4', 'current_sq', 'orientation_num', 'orientation_den',
            'mass', 'q_log_beta', 'q_gate_margin', 'volume')
_REGIONS = ('receiver', 'source')
_PREFIX = 'AGN'
SOURCE_MODE = dict(theta_lo=1.15,theta_hi=1.95,phi_center=2.2,phi_half_width=1.1)


def read_history(path, *, allow_identical_duplicates=False):
    """Read one ordered Parthenon job history without interpolation or seam repair."""
    path = Path(path)
    with path.open() as stream:
        title, header = stream.readline(), stream.readline()
    if title.strip() != '#  History data':
        raise ValueError(f'{path}: not a native Parthenon history')
    fields = re.findall(r'\[(\d+)\]=(\S+)', header)
    indexes, names = zip(*fields) if fields else ((), ())
    if ([int(i) for i in indexes] != list(range(1, len(fields)+1))
            or len(set(names)) != len(names)):
        raise ValueError(f'{path}: invalid or ambiguous column labels')
    required = ['time', 'dt', 'cycle'] + [f'{_PREFIX}_{i}' for i in range(2*len(_COLUMNS))]
    if not set(required) <= set(names):
        raise ValueError(f'{path}: missing KHARMA regional-history columns')
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] != len(names) or not len(data) or not np.isfinite(data).all():
        raise ValueError(f'{path}: incomplete or nonfinite history')
    if allow_identical_duplicates:
        data = data[np.r_[True, np.any(data[1:]!=data[:-1],axis=1)]]
    raw = {name: data[:,i] for i,name in enumerate(names)}
    if (np.any(np.diff(raw['time'])<=0.) or np.any(np.diff(raw['cycle'])<=0.)
            or np.any(raw['cycle']!=np.rint(raw['cycle']))):
        raise ValueError(f'{path}: histories must have strictly increasing native clocks and cycles')
    result = {name: raw[name] for name in required[:3]}
    for j, region in enumerate(_REGIONS):
        block = {col: raw[f'{_PREFIX}_{j*len(_COLUMNS)+i}'] for i,col in enumerate(_COLUMNS)}
        if np.any(block['volume']<=0.):
            raise ValueError(f'{path}: {region} lacks proper-volume support')
        if any(np.any(block[x]<0.) for x in ('qp','q4','current_sq','mass','orientation_den')):
            raise ValueError(f'{path}: {region} has a negative positive-definite diagnostic')
        weight = block['orientation_den']
        block['orientation_defined'] = weight>0.
        block['orientation'] = np.divide(block['orientation_num'],weight,
            out=np.full_like(weight,np.nan),where=block['orientation_defined'])
        for key in ('log_beta', 'gate_margin'):
            numerator, heat = block[f'q_{key}'], block['qp']
            block[key] = np.divide(numerator, heat, out=np.full_like(heat,np.nan), where=heat>0.)
        result[region] = block
    mode_fields=('AGN_18','AGN_19','AGN_20')
    if any(name in raw for name in mode_fields):
        if not all(name in raw for name in mode_fields):
            raise ValueError(f'{path}: incomplete source-mode columns')
        projection, norm, eta = (raw[name] for name in mode_fields)
        eps=64.*np.finfo(float).eps
        if (np.any(norm<=0.) or np.any(abs(norm-norm[0])>eps*norm[0]) or np.any(eta<0.)
                or np.any(projection**2>(1.+eps)*norm*result['source']['orientation_den'])
                or np.any(eta>(1.+eps)*result['source']['current_sq'])):
            raise ValueError(f'{path}: invalid geometry-mode norm or unit Ohm dose')
        result['source_mode'] = dict(projection=projection, norm_squared=norm,
            magnetic_amplitude=projection/norm, unit_eta_heat_rate=eta)
    for name in ('Mdot_EH_Flux','Mdot_5M_Flux','Phi_EH','MaxDivB','FFlags'):
        if name in raw:
            result[name]=raw[name]
    return result


def paired_receiver(control, intervention, tiny, onset, score_window, max_clock_gap):
    """Score the locked receiver heat observable on exact common native clocks.

    Arguments are decoded histories. The shared starting clock/cycle must
    identify the declared restart. No interpolation is used to align branches;
    the scalar integrals use the frozen window endpoints after alignment.
    """
    start_cycle = control['cycle'][0]
    for h in (control,intervention,tiny):
        if h['time'][0]!=onset or h['cycle'][0]!=start_cycle:
            raise ValueError('paired histories must start at the declared common restart')
    for h in (intervention, tiny):
        _, ic, ih = np.intersect1d(control['time'],h['time'],return_indices=True)
        if not np.array_equal(control['cycle'][ic],h['cycle'][ih]):
            raise ValueError('a shared physical clock has different step numbers in the pair')
    return receiver_baseline(*[(h['time']-onset,h['receiver']['qp'])
        for h in (control,intervention,tiny)],score_window,max_clock_gap)
