"""Independent frozen G1 Plane reassembly for rotated controlled fixtures."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'apps/verification'))
from independent import check

import warnings
from xml.etree import ElementTree as ET
import mujoco as mj


def target_rotation(record, xml=None):
    """World rotation of the actual Plane, with a legacy-only X fallback."""
    B = None
    if 'target_rotation' in record:
        B = np.asarray(record['target_rotation'], dtype=float).reshape(3, 3)
    elif xml is not None and xml.is_file():
        tree = ET.parse(xml)
        names = {e.get('value') for e in tree.findall(".//config[@key='target']")}
        planes = [g for g in tree.findall('./worldbody/geom')
                  if g.get('type') == 'plane' and (not names or g.get('name') in names)]
        if len(planes) != 1:
            raise ValueError('expected one fixed target Plane')
        geom = planes[0]
        if any(k in geom.attrib for k in ('quat','euler','xyaxes','zaxis','axisangle')):
            if tree.find('extension/plugin[@plugin="tactile.unified"]') is not None:
                mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
            model = mj.MjModel.from_xml_path(str(xml))
            quat = model.geom(geom.get('name')).quat
            B = np.empty((3, 3))
            mj.mju_quat2Mat(B.ravel(), quat)
    if B is None:
        warnings.warn('missing target orientation; legacy X rotation', RuntimeWarning)
        angle = np.deg2rad(record['angle_deg'])
        c, s = np.cos(angle), np.sin(angle)
        B = np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if not (np.linalg.norm(B.T @ B - np.eye(3)) < 1e-12 and np.linalg.det(B) > 0):
        raise ValueError('invalid target rotation')
    for key in ('target_normal', 'normal', 'target_normal_world', 'normal_world'):
        if key in record:
            n = np.asarray(record[key], dtype=float).reshape(3)
            angle = np.arctan2(np.linalg.norm(np.cross(B[:,2], n)), B[:,2] @ n)
            if not (np.linalg.norm(n) > 0 and angle < 1e-9):
                raise ValueError('target normal mismatch')
    return B


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);a=p.parse_args();folder=Path(a.input);record=json.loads((folder/'metrics.json').read_text())
    if record['kind']!='plane':raise SystemExit('Box requires its own same-geometry oracle; Plane oracle must not certify it')
    grid=ROOT/json.loads((ROOT/'configs/default_runtime.json').read_text())['g1']['mesh']
    z=np.load(folder/'final.npz');mesh=np.load(grid)
    xml=folder/'scene.xml'
    if not xml.exists() and 'target_rotation' not in record:
        candidates=list(folder.glob('*.xml'))
        if len(candidates)>1:raise ValueError('ambiguous target XML')
        if candidates:xml=candidates[0]
    B=target_rotation(record,xml)
    rows=[]
    for j in (0,1):
     state=dict(u_mm=z['u'][j],previous_u_mm=z['previous'][j],pose=z['pose'][j],previous_pose=z['prior'][j])
     q=check(state,mesh,.001);world=B@q['force_world_N'];q['force_world_rotated_N']=world.tolist()
     q['published_force_diff_N']=float(np.linalg.norm(world-z['wrench'][j,:3]))
     q['pass']=bool(q['max_N']<=.003 and q['published_force_diff_N']<1e-9 and q['min_J']>0 and q['minimum_surface_d_mm']>0)
     rows.append(q)
    report=dict(rows=rows,pass_all=all(v['pass'] for v in rows),scope='same production Kelvin-Voigt/F-bar/Plane friction; target-frame CPU force rotated into actual world',sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'apps/verification/independent.py',folder/'final.npz',folder/'metrics.json',grid]})
    if xml.exists():report['sha256'][str(xml)]=hashlib.sha256(xml.read_bytes()).hexdigest()
    (folder/'independent_cpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    sys.exit(0 if report['pass_all'] else 2)


if __name__ == '__main__':
    main()
