"""Frozen transport comparisons at fixed chip poses. No sensor fitting."""
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cutoff_audit import N,Pad,cases,read,save,score,sha


def moments(src):
    # film_sources uses Br V/(4 pi), in microtesla mm^3.
    m = src[3]
    return dict(sum_abs=N(m,axis=1).sum(),net=m.sum(0),net_norm=N(m.sum(0)))


def run(spec):
    table,label,g,f,e = spec
    p = Pad(g)
    entry = dict(case=label,mesh=str(g),snapshot=str(f),mesh_sha256=sha(g),
                 u_sha256=sha(f) if f else None,cutoff_definition='full',polar_rotation=['F','R'],
                 default=p.law,sides=[])
    if table!='C':
        t = 1/np.sqrt(1-e) if table=='A' else 1+.47*e
        stretch = np.array([t,t,1-e])
        J = np.prod(stretch)
        if table=='A':
            assert abs(J-1)<1e-14
        p.states(stretch=stretch)
        # Apply analytic gradient, avoiding differentiation of rounded nodal positions.
        p.F[:] = np.diag(stretch)
        p.R[:] = np.eye(3)
        p.iso = p.F/J**(1/3)
        entry.update(eps=e,stretch=stretch,J=J,isotropic_factor=J**(1/3),isochoric_stretch=stretch/J**(1/3))
    else:
        p.states(f)
    for i in range(len(p.u)):
        row = dict(side=i)
        for law in ['F','R']:
            src = p.view(i,law)
            (delta,base),near,_,_ = read(p,src)
            row[law] = dict(moments=moments(p.sources(i,law)),delta_uT=delta,B_uT=base+delta)
        a,b = row['F'],row['R']
        row.update(min_r_mm=near,
            sum_change_pct=100*(a['moments']['sum_abs']/b['moments']['sum_abs']-1),
            net_change_pct=100*(a['moments']['net_norm']/b['moments']['net_norm']-1),
            B_F_minus_R=score(a['B_uT'],b['B_uT']),
            delta_F_minus_R=score(a['delta_uT'],b['delta_uT']),
            switch_R_minus_F=score(b['delta_uT'],a['delta_uT']))
        if table=='B':
            # Fixed reference-volume weights. F=J^(1/3) R Ubar.
            iso = moments(p.sources(i,'iso'))
            virtual = a['B_uT']/J**(1/3)
            row.update(iso_moment=iso,iso_B_uT=virtual,
                       Ubar_minus_R_uT=virtual-b['B_uT'],volume_part_uT=a['B_uT']-virtual,
                       sum_Ubar_minus_R_pct=100*(iso['sum_abs']/b['moments']['sum_abs']-1),
                       sum_volume_part_pct=100*(a['moments']['sum_abs']-iso['sum_abs'])/b['moments']['sum_abs'])
        entry['sides'].append(row)
    for name in ['B_uT','delta_uT']:
        a,b = [np.vstack([s[law][name] for s in entry['sides']]) for law in ('F','R')]
        entry[name] = dict(chips=len(a),F_minus_R=score(a,b),R_minus_F=score(b,a))
    print(table,label,e,row['sum_change_pct'],row['net_change_pct'],entry['delta_uT']['R_minus_F']['rel_L2_pct'],flush=True)
    return table,entry


def main(folder):
    pool = list(cases(True))
    tasks = [(tab,label,g,None,eps) for tab in ('A','B') for label,g in
             [('FR3',pool[3][1]),('G1',pool[0][1])] for eps in (0.,.1,.2,.3)]
    tasks.extend(('C',name,g,f,None) for name,g,f in pool if name.startswith(('011','061','flat_A_954','flat_BC')))
    cal = Path('runs/WAVE2_V040_CLOSURE_20261211/calibration')
    raw = json.loads((cal/'raw_verification.json').read_text())
    assert raw['sites']==20 and raw['windows']==160 and raw['identical']
    files = [*Path('configs').glob('*sensor_cal.json'),*[cal/n for n in ['raw_verification.json','loo.json','fold_refit.json']]]
    result = dict(A=[],B=[],C=[],physical_accuracy='未定',
                  units='moment Br*V/(4 pi) in uT mm^3 per pad, fields uT. delta against same-pose undeformed films.',
                  calibration=dict(inputs={str(p):sha(p) for p in files},g1_native_sites=raw['sites'],
                                   g1_windows=raw['windows'],fr3_independent_press_found=False,
                                   recalibrated_holdout=None,stop_3='不可判定，未进行 F/R 重标留出试验'))
    with ProcessPoolExecutor(5) as ex:
        for table,entry in ex.map(run,tasks):
            result[table].append(entry)
            save(folder/'fr_transport_audit.json',result)
if __name__=='__main__':
    main(Path(sys.argv[1]))
