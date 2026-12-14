"""D4. Replay the historical calibration fixture with today's material, not production overrides."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from cutoff_audit import save,sha,RULE
from scipy.spatial import cKDTree

A = Path(os.getenv('A','../tactile_sim_dev_archive/waveA_unified_fr3v11_20261208'))
S = A/'results/stiffness_fit'
N = np.linalg.norm
grids = ('14','05','0375')


def fit(x,y,p,z):
    h = (z-x)/(p-1)
    return 1+h@(y-x)/(h@h)


def diff(a,b):
    return dict(norm=N(a-b),relative_pct=100*N(a-b)/N(b) if N(b) else None,
                max_abs=np.max(abs(a-b)),by_frame=N((a-b).reshape(len(a),-1),axis=1))


def metrics(rows):
    force = np.array([r['force_N'] for r in rows])
    return dict(Fn_N=force[:,2],Ft_N=force[:,:2],
                **{k:np.array([r[k] for r in rows]) for k in ('moment_Nmm','film_mm','hall_uT')})


def main(out):
    folder = out/'d4'
    folder.mkdir(exist_ok=True)
    cal = Path('configs/calibrated_shared_material.json')
    cfg = Path('profiles/fr3/equivalent_modulus.json')
    scale = json.loads(cfg.read_text())['coefficient']
    paths = [A/'src'/f for f in ('trajectory.py','witness.cu','contact_eval.cu','elastic_sympairs.cu',
             'cpp/contact/primitives.cuh','pair_field.cu')]
    meshes = [A.parent/'overnight_next_20261208/v11/meshes/h1.4_z4f1.npz']+[
        A/f'v11/experimental_meshes/meshes/band_full_h{h}_z8f2.npz' for h in ('0.5','0.375')]
    assert sha(meshes[0])==sha('profiles/fr3/h1.4_z4f1.npz')
    assert sha(meshes[1])==sha('profiles/compatibility/fr3/band_full_h0.5_z8f2.npz')
    assert sha(meshes[2])=='a3b93e2d31b373f2b9f888554feaf508459a8bf917355a5b2218c8ccc8a45995'
    old = [S/n/'capsule.json' for n in ('nominal','pilot')]
    x,z = [np.array([r['force_on_pad_N'][2] for r in json.loads(f.read_text())['rows'][:15]]) for f in old]
    truth = A/'results/fixture_reference.json'
    y = np.array([r['force_N'][2] for r in json.loads(truth.read_text())['rows']['capsule'][:15]])
    oldfit = fit(x,y,float((S/'pilot_scalar').read_text()),z)
    assert abs(oldfit-scale)<1e-12
    result = dict(physical_accuracy='未定',coefficient=scale,reproduced=oldfit,
                  material=json.loads(cal.read_text()),cutoff_definition='full',polar_rotation='F',
                  grids=dict(zip(grids,map(str,meshes))),hashes={str(f):sha(f) for f in paths+meshes+old+
                  [cal,cfg,truth,S/'pilot_scalar',A/'v11/experimental_meshes/reference_0375.py']},
                  frame='pad local, Fn signed z, Ft xy, moment about PCB, film z=7.4 common 21x21, single film 9 chips',
                  runs={},contrasts={},fits={})

    chips = cKDTree([[a,b,.5] for a in (-6,0,6) for b in (-6,0,6)])
    def get(grid,rate,arm):
        key = f'{grid}_{rate}_{arm}'
        path = folder/(key+'.json')
        expected = 30 if rate=='dyn' and arm in (1,2,3) else 15
        if not path.exists():
            with (folder/(key+'.log')).open('x') as log:
                subprocess.run([sys.executable,str(Path(__file__).with_name('capsule_fixture.py')),grid,rate,str(arm)],
                    stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,A=str(A),D4_DIR=str(folder)))
        rows = json.loads(path.read_text())
        assert len(rows)==expected and all(r['frame']==i+1 and r['max_N']<=1e-4 and r['L2_N']<=.003 and
                r['min_d_mm']>0 and r['min_J']>0 for i,r in enumerate(rows))
        with np.load(meshes[grids.index(grid)]) as mesh:
            X = mesh['xyz_mm']
            T = mesh['tet'][mesh['mat']==1]
        for r in rows:
            with np.load(folder/(key+'_'+str(r['frame'])+'.npz')) as state:
                points = RULE[:,:4]@(X+state['u'])[T]
                near = chips.query(points.reshape(-1,3))[0]
                r['min_r_mm'] = float(near.min())
        ms = np.array([r['wall_ms'] for r in rows])
        result['runs'][key] = dict(source=str(path),sha256=sha(path),rows=rows,
            timing=dict(p50_ms=np.median(ms),p99_ms=np.percentile(ms,99),mean_ms=ms.mean(),
                        worst_ms=ms.max(),worst_frame=1+ms.argmax()))
        return metrics(rows)

    for rate in ('dyn','qs'):
        arms = {g:[get(g,rate,a) for a in (1,2,3)] for g in grids}
        x,y = [arms[g][0]['Fn_N'][:15] for g in ('14','0375')]
        pilot = x@y/(x@x)
        z = get('14',rate,pilot)['Fn_N']
        refit = fit(x,y,pilot,z)
        pct = 100*abs(refit/.87765-1)
        result['fits'][rate] = dict(pilot=pilot,sc_refit=refit,deviation_pct=pct,pass_2=pct<2,
                                   fallback_5=pct>5,nominal=x,fine=y,pilot_force=z,
                                   pilot_half=x@arms['05'][0]['Fn_N'][:15]/(x@x))
        for phase,sl in [('press',slice(15))]+([('slide',slice(15,None))] if rate=='dyn' else []):
            for g in grids:
                outrow = result['contrasts'][f'{rate}_{phase}_{g}'] = {}
                for k in arms[g][0]:
                    a,b,c = [r[k][sl] for r in arms[g]]
                    ref = arms['0375'][0][k][sl]
                    outrow[k] = dict(elastic21=diff(b,a),eta32=diff(c,b),
                        eta_to_elastic=N(c-b)/N(b-a) if N(b-a) else None,
                        vs_fine_unscaled=[diff(v,ref) for v in [a,b,c]],
                        same_arm_vs_fine=[diff(v,arms['0375'][j][k][sl]) for j,v in enumerate([a,b,c])])
    save(out/'compensation_audit.json',result)
    for key,row in result['contrasts'].items():
        print(key,[(k,round(v['eta_to_elastic'],5) if v['eta_to_elastic'] else 0,
                      [round(d['relative_pct'],4) for d in v['vs_fine_unscaled']]) for k,v in row.items()])
    for rate,r in result['fits'].items():
        print(rate,r['sc_refit'],r['deviation_pct'])
if __name__=='__main__':
    main(Path(sys.argv[1]))
