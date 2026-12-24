"""Local reduction of the native archive extracts; no imports from simulation code."""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import spearmanr

BASE = Path('runs/agn_corona/nonlocal_validation/pline_strengthening')
GPU = BASE.parent/'gpu_pilot'


def read(path):
    return json.loads(path.read_text())


def table(name, rows):
    with (BASE/('critique_'+name+'.csv')).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def skill(x, y):
    lx, ly = np.log(x), np.log(y)
    def pred(mask):
        return np.polyfit(lx[mask],ly[mask],1)
    all_rows = np.arange(len(x))
    e = np.array([np.polyval(pred(all_rows!=i),lx[i])-ly[i] for i in all_rows])
    return dict(spearman=spearmanr(x,y)[0],dlog_pearson=np.corrcoef(np.diff(lx),np.diff(ly))[0,1],
                slope=pred(all_rows)[0],loo_rms_log=np.sqrt(np.mean(e**2)),
                loo_median_relative=np.median(abs(np.expm1(e))))


def calibration(data):
    acc = read(GPU/'phase1_192_mad/acceptance_t1000.json')
    p,flux = acc['persistence'],acc['horizon_flux']
    ta = np.array(p['receiver_bands']['sheath']['conditional_anchored_median_tA_tg'])
    samples = data['natural']
    t = np.array([r['t'] for r in samples])
    assert np.array_equal(t,p['times'])
    phi = np.interp(t,flux['time'],flux['phi_gaussian'])
    raw = [dict(epoch=t[i],phi_G=phi[i],proxy_tA=ta[i]) for i in range(len(t))]
    out = {}
    for r in ('4','5'):
        a = {}
        for k in ('t_vAr','t_vin','phi_pitch','va','t_vA'):
            val = np.array([s['shell'][r][k] for s in samples])
            for row,b in zip(raw,val):
                row[k+'_to_'+r] = b
            a[k] = skill(val,ta)
        out['to_'+r] = a
    out['phi_G'] = skill(phi,ta)
    out['epoch'] = skill(t,ta)
    out['target'] = ('Median static field-line time conditional on reaching sheath, broad fixed anchors, '
                     'not measured dynamic delays or the new moving-fluid ray times. Log-log calibration '
                     'on ten epochs, one held out, no independence assumed.')
    table('predictors',raw)
    return out


def angles(tag, entry):
    rows = []
    s = entry['states']
    t = np.array([a['age'] for a in s])
    tube = [a['centroid']['tube'] for a in s]
    ang = np.unwrap([a['phi'] for a in tube])
    tube_rot = cumulative_trapezoid([a['omega'] for a in tube],t,initial=0)
    noise = [max(b['south']['db_l2'] for k,b in a['arms'].items() if k.startswith('tiny')) for a in s]
    ratios = [a['arms']['off']['south']['db_l2']/n if n else 0. for a,n in zip(s,noise)]
    start = next(i for i,a in enumerate(s) if t[i]>=1 and ratios[i]>=3 and a['centroid']['south']['concentration']>.2)
    south = [a['centroid']['south'] for a in s[start:]]
    theta = np.unwrap([v['phi'] for v in south])
    omega = [v['omega'] for v in south]
    # No receiver centroid before detection: make the initial condition dependence explicit.
    adv = cumulative_trapezoid(omega,t[start:],initial=0)
    bridge = .5*t[start]*(s[0]['source_omega']+omega[0])
    for i,a in enumerate(s):
        j = i-start
        def tracked(f):
            return np.degrees(f(j)) if j>=0 else None
        rows.append(dict(tag=tag,age=t[i],tube_r=tube[i]['r'],tube_phi=np.degrees(ang[i]),
            tube_adv=np.degrees(tube_rot[i]),tube_resid=np.degrees(ang[i]-ang[0]-tube_rot[i]),
            southern_B_tiny_ratio=ratios[i] if noise[i] else None,
            south_c=south[j]['concentration'] if j>=0 else None,
            south_r=south[j]['r'] if j>=0 else None,
            south_phi=tracked(lambda j:theta[j]),south_adv_since_first=tracked(lambda j:adv[j]),
            south_shift_since_first=tracked(lambda j:theta[j]-theta[0]),
            south_resid_since_first=tracked(lambda j:theta[j]-theta[0]-adv[j]),
            south_resid_launch_bridge=tracked(lambda j:theta[j]-adv[j]-bridge),
            south_phi_minus_tube_adv=tracked(lambda j:theta[j]-tube_rot[i])))
    return rows


def amplitude(d):
    arms = dict(small=.05,half=.15,off=.30,neg=-.30)
    rows = []
    c = d['history']['C']
    hist = []
    for a,eps in arms.items():
        h = d['history'][a]
        assert c['time']==h['time'] and c['cycle']==h['cycle']
        for i,time in enumerate(c['time']):
            hist.append(dict(age=time-d['time'],arm=a,eps=eps,df_global=h['FFlags'][i]-c['FFlags'][i],
                max_div=h['MaxDivB'][i],**{k+'_dQ_over_eps':(h[k][i]-c[k][i])/eps for k in ('source','receiver')}))
    table('heat',hist)
    for f in d['states']:
        if f['age']>4.01 or not all(a in f['arms'] for a in arms):
            continue
        for zone in ('patch','source','outbound','south','near'):
            for a,eps in arms.items():
                b = f['arms'][a][zone]
                noise = max(f['arms'][k][zone]['db_l2'] for k in ('tiny','tiny2'))
                rows.append(dict(age=f['age'],region=zone,eps=eps,arm=a,
                    db_over_abs_eps=b['db_l2']/abs(eps),dv_over_abs_eps=b['dv_l2']/abs(eps),
                    div_dv_over_abs_eps=b['div_dv_l2']/abs(eps),
                    over_noise=b['db_l2']/noise if noise else None,
                    dv_over_noise=b['dv_l2']/max(max(f['arms'][k][zone]['dv_l2'] for k in ('tiny','tiny2')),1e-90)
                        if f['age'] else None,
                    div_over_noise=b['div_dv_l2']/max(max(f['arms'][k][zone]['div_dv_l2'] for k in ('tiny','tiny2')),1e-90)
                        if f['age'] else None,
                    delta_UB=b['duB'],cos_plus_minus=f.get('signed_alignment',{}).get(zone)))
    table('amplitudes',rows)


def snr_scale():
    s = read(GPU/'phase1_192/finite_30pct_50tg/score.json')
    out = {}
    for k in ('early','alfven'):
        data = dict(Q=s['Q_scores'][k]['snr'],**{m:s['spatial_scores']['full'][k][m]['snr'] for m in ('B','J')})
        out[k] = {m:dict(actual_30=v,linear_5=v/6,quadratic_5=v/36,linear_15=v/2,quadratic_15=v/4)
                  for m,v in data.items()}
    # Same endpoint interpolation as kharma_sane_direction.window_rms.
    prefix = read(GPU/'phase1_192/directional_scout/prefix1.json')
    out['measured_positive_5_prefix_1_to_8'] = {}
    for k in ('B','J','Q'):
        age = np.array(prefix['heat_ages' if k=='Q' else 'field_ages'])
        assert age[-1]>=8
        times = np.r_[1.,age[(age>1.)&(age<8.)],8.]
        def rms(role):
            a = np.interp(times,age,prefix['traces'][role][k])
            return np.sqrt(np.trapz(a*a,times)/7.)
        out['measured_positive_5_prefix_1_to_8'][k] = rms('off_plane')/rms('tiny_one')
    return out


def run():
    dyn = read(BASE/'critique_dynamics.json')
    clocks = read(BASE/'critique_clocks.json')
    out = dict(skill=calibration(clocks),angles={},SANE_snr_scenarios_not_forecasts=snr_scale())
    allrows = []
    for tag in clocks['patches']:
        rows = angles(tag,dyn[tag])
        out['angles'][tag] = [row for row in rows if row['south_r'] and
                              (round(row['age']) in [3,4,6,8,11,15,22,38,50])]
        allrows.extend(rows)
    out['angles_scope'] = ('Degrees, positive kick, control angular rate weighted by instantaneous '
        'proper magnetic difference power in southern receiver or 3-8 band. Receiver starts '
        'at first post-cone B/tiny >=3 and concentration >0.2. Later low-SNR rows are kept. '
        'First-relative drift needs no launch bridge; source-to-first linear Omega bridge '
        'and 3-8 tube alternatives do not follow individual parcels.')
    table('centroids',allrows)
    amplitude(dyn['mad1000'])
    (BASE/'critique_reduction.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    run()
