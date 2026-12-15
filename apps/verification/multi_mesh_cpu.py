"""Independent, per-body NumPy replay on a common full-order displacement."""
import argparse
import itertools
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from mesh_fem_cpu import target_asset
from mesh_numpy_reference import MeshReference
from mesh_exact_numpy import PureReference
from surface_witness import ROOT, assemble, cal, scale


def audit(folder):
    meta=json.loads((folder/'results.json').read_text())
    sole=meta['fixture']=='insole'
    family='g1' if sole else 'fr3'
    profile=json.loads((ROOT/'configs/default_runtime.json').read_text())[family]
    m=mj.MjModel.from_xml_path(str(folder/'scene.xml'))
    count=len(meta['files'])
    z=np.load(ROOT/profile['mesh'])
    if sole:
        x,t,material,faces=[z[k] for k in ('nodes','cells','material','top')]
        fixed=np.zeros(len(x),bool)
        fixed[z['fixed']]=True
    else:
        x,t,material,fixed=[z[k] for k in ('xyz_mm','tet','mat','fixed')]
        tmp=np.concatenate([t[:,i] for i in itertools.combinations(range(4),3)])
        faces=np.unique(np.sort(tmp[(x[tmp,2]==7.4).all(1)],axis=1),axis=0)
    refs=[]
    for j in range(count):
        a=target_asset(m,f'piece_{j}')
        va,fa=m.mesh_vertadr[a],m.mesh_faceadr[a]
        ref=MeshReference(1000*m.mesh_vert[va:va+m.mesh_vertnum[a]].astype(float),
                          m.mesh_face[fa:fa+m.mesh_facenum[a]])
        refs.append(PureReference(ref,faces))
    records=[]
    for file in sorted(folder.glob('frame_*.npz')):
        i=int(file.stem.split('_')[1])
        snap=np.load(file)
        row=meta['rows'][i]
        for side in range(2 if meta['fixture']=='grip' else 1):
            start=m.plugin_stateadr[side]
            n=3*len(x)
            old=snap['previous_state'][start:start+n].reshape(-1,3)
            u=snap['state'][start:start+n].reshape(-1,3)
            pos=start+(n if sole else 2*n)+13
            prior=snap['previous_state'][pos:pos+12*count].reshape(-1,12)
            anchors=pos+12*count
            forces=np.zeros_like(u)
            per=[]
            touched=np.zeros(len(faces),int)
            for j,ref in enumerate(refs):
                pose=snap['poses'][side,j]
                prev=prior[j] if i else pose
                spring=np.zeros_like(u)
                if not sole:
                    h=anchors+j*n
                    spring=snap['previous_state'][h:h+n].reshape(-1,3)@prev[:9].reshape(3,3).T
                r=ref.evaluate(x,u,pose,old,prev,spring,projected_face_gap=sole)
                forces+=r['force']
                touched+=np.any(r['face_force'].reshape(len(faces),-1)!=0,axis=1)
                per.append(r['wrench'])
            # Only contact is per-object. Material and damping are assembled once.
            mx,l2,J,F=assemble(x,t,fixed,material,[],None,u,old,None,None,None,
                1. if sole else scale,cal,dt_s=meta['dt'],extra_contact_forces=forces)
            delta=abs(np.asarray(per)-row['wrench'][side])
            records.append(dict(frame=i,side=side,residual_N=float(mx),min_J=float(J),
                force_error_N=float(delta[:,:3].max()),torque_error_Nm=float(delta[:,3:].max()),
                shared_faces=int((touched>1).sum()),forces=np.asarray(per).tolist(),
                passed=bool(mx<=.001 and J>0 and delta[:,:3].max()<1e-7 and delta[:,3:].max()<1e-9)))
    print(folder.name,len(records),[(r['frame'],r['side'],r['residual_N'],r['force_error_N'],r['passed']) for r in records],flush=True)
    (folder/'cpu.json').write_text(json.dumps(records,allow_nan=False,indent=2))
    return bool(records) and all(r['passed'] for r in records)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folders',nargs='+',type=Path)
    args=ap.parse_args()
    mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
    raise SystemExit(0 if all([audit(f) for f in args.folders]) else 1)
