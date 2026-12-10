"""One real MuJoCo step for each selected profile with the installed shared objects."""
import argparse,ctypes as ct,hashlib,json,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'adapters/python'))
from unified import NativePair,mesh_path,cp
import os
if os.getenv("MUJOCO_PYTHONPATH"):sys.path.append(os.environ["MUJOCO_PYTHONPATH"])
import mujoco as mj
parser=argparse.ArgumentParser();parser.add_argument('family',choices=['fr3','g1']);parser.add_argument('mode');parser.add_argument('output',type=Path);parser.add_argument('--reference-dir',type=Path,required=True);parser.add_argument('--compensate',action='store_true');parser.add_argument('--frame',type=int,default=1);args=parser.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
build=ROOT/'build';plugin=build/'libtactile_mujoco.so';core=build/'libtactile_sim.so'
mj.mj_loadPluginLibrary(str(plugin));lib=ct.CDLL(str(plugin));fam=args.family;is_fr=fam=='fr3'
root=ET.fromstring('<mujoco><compiler angle="radian"/><option timestep=".001" gravity="0 0 0"/><extension/><worldbody/><sensor/></mujoco>')
ep=ET.SubElement(root.find('extension'),'plugin',plugin='tactile.unified');world=root.find('worldbody');sn=root.find('sensor')
def st(a):return ' '.join(str(v) for v in a)
def qb(A):return st(Rotation.from_matrix(A).as_quat()[[3,0,1,2]])
with np.load(mesh_path(fam,args.mode)) as z:n=len(z['xyz_mm' if is_fr else 'nodes'])
seeds=[];expected=[];files=[];kind='capsule' if is_fr else 'plane'
if not is_fr:ET.SubElement(world,'geom',name='ground',type='plane',size='1 1 .1',contype='0',conaffinity='0')
for j,side in enumerate(('left','right')):
    f=args.reference_dir/(f'capsule_{args.frame}.npz' if is_fr else f'braking_0600_{side}_{args.frame}.npz');files.append(f)
    v=np.load(f);pose=v['pose'];prior=v['previous_pose'];seed=v['previous_mm' if is_fr else 'previous_u_mm'];u=v['displacement_mm' if is_fr else 'u_mm']
    seeds.append((prior,seed));expected.append(u)
    if is_fr:
        A=np.eye(3) if j==0 else np.diag([1.,-1.,-1.]);origin=np.array([0,0,.035*j])
        target=side+'_tool';tb=ET.SubElement(world,'body',mocap='true',pos=st(origin+.001*A@pose[9:]),quat=qb(A@pose[:9].reshape(3,3).T))
        ET.SubElement(tb,'geom',name=target,type='capsule',size='.0025 .0075',contype='0',conaffinity='0')
    else:A=pose[:9].reshape(3,3);origin=-A@pose[9:]*.001;target='ground'
    pad=ET.SubElement(world,'body',mocap='true',pos=st(origin),quat=qb(A));ET.SubElement(pad,'site',name=side+'_pad',pos='0 0 .0074' if is_fr else '0 0 0')
    inst=ET.SubElement(ep,'instance',name=side)
    for k,val in dict(face=side+'_pad',target=target,nodes=str(n),profile=fam).items():ET.SubElement(inst,'config',key=k,value=val)
    ET.SubElement(sn,'plugin',instance=side)
m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mj.MjData(m);assert m.nsensordata==(66 if is_fr else 684)
pair=NativePair(lib,m,d,family=fam,mode=args.mode,kind=kind,seeds=seeds,compensate=args.compensate);pads=pair.pads
tic=time.perf_counter();a=cp.cuda.Event();b=cp.cuda.Event();a.record();a.synchronize();mj.mj_step(m,d);b.record();b.synchronize();wall=1000*(time.perf_counter()-tic)
ref_file=args.reference_dir/('capsule.json' if is_fr else 'braking_0600.json');files.append(ref_file);reference=json.loads(ref_file.read_bytes())['rows'][args.frame-1 if is_fr else args.frame]
rc=[];lib.pilot_trace.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
for j,pad in enumerate(pads):
    v=np.zeros(12);lib.pilot_trace(d._address,j,v.ctypes.data);u=pad.q.get();W=d.sensordata.reshape(2,-1)[j];force=W[:3].copy()
    if not is_fr:force=np.load(files[j])['pose'][:9].reshape(3,3)@force
    ref=reference['force_on_pad_N'] if is_fr else reference['wrenches_world_N_Nm'][j][:3]
    statefile=args.output.with_name(args.output.stem+f'_side{j}.npz');np.savez_compressed(statefile,u_mm=u,previous_mm=pad.previous.get(),pose=pad.pose.get(),previous_pose=pad.prior.get(),rule=pad.rule.get());files.append(statefile)
    rc.append(dict(status=int(v[7]),max_N=v[9],min_J=v[10],min_d_mm=v[11],newton=int(v[6]),u_difference_max_mm=float(abs(u-expected[j]).max()),force_reference_difference_N=float(np.linalg.norm(force-ref)),world_or_pad_force_N=force.tolist(),hall_T=W[6:].reshape(-1,3).tolist()))
    assert v[7]==0 and v[9]<=1e-4 and v[10]>0 and v[11]>0 and np.isfinite(W).all()
    assert np.any(W[6:]!=0)
images=sorted({v.split()[-1] for v in Path('/proc/self/maps').read_text().splitlines() if any(z in v for z in ['libtactile_sim.so','libtactile_mujoco.so'])})
assert len(images)==2 and set(map(Path,images))=={core,plugin}
args.output.write_text(json.dumps(dict(family=fam,mesh=args.mode,scope='real mj_step at matched loaded poses, shared native core and plugin, disposable fixture, single-step smoke only',dt_s=m.opt.timestep,wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(a,b),channels=m.nsensordata,mapped_libraries=images,results=rc,input_sha256={str(p):sha(p) for p in [core,plugin,Path(__file__),ROOT/'adapters/python/unified.py',mesh_path(fam,args.mode),*files]}),indent=1,allow_nan=False));print(fam,args.mode,m.nsensordata,[(r['min_J'],r['force_reference_difference_N']) for r in rc])

pair.close()
