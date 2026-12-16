"""Loopback-only, single GPU grasp workbench. One fresh process group per simulation."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import uuid
import numpy as np
from autotune import atomic_json
from gpu_selection import gpu_uuid
from grasp_path import validate
from grasp_actions import validate_motion

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'studio'
JOBS=ROOT/'runs/studio'
sys.path.insert(0,str(ROOT/'tools'))

def memory_budget(plan):
    budget=plan.get('budget_mib',0)
    if type(budget)!=int or (budget and (budget<512 or not plan.get('auto',True))):
        raise ValueError('Use automatic tuning and at least 512 MiB, or set budget to zero')
    return budget

def parse(plan):
    if plan.get('version')!=1:raise ValueError('Unsupported plan')
    center=np.asarray(plan['center'],dtype=float)
    R=np.asarray(plan['rotation'],dtype=float)
    if center.shape!=(3,) or not np.isfinite(center).all() or R.shape!=(3,3) or not (
            np.allclose(R.T@R,np.eye(3),atol=1e-7) and abs(np.linalg.det(R)-1)<1e-7):
        raise ValueError('Invalid pose')
    mass=float(plan['mass_g'])/1000.
    force=float(plan['force_N'])
    if not (0<mass<=10 and 0<force<=70):raise ValueError('Mass must be positive (up to 10 kg), force in (0,70] N')
    scale={'mm':1.,'m':1000.,'um':.001}[plan['unit']]
    steps=plan['steps']
    if type(steps)!=int or not 1650<=steps<=10000:raise ValueError('Use 1650–10000 steps')
    path=validate(plan['path'],steps)
    if 'motion' in plan:
        validate_motion(plan['motion'],path,steps)
    return center,R,mass,force,scale,steps,path


def selected_region(plan,mesh):
    # Mesh vertices have already been moved into the initial gripper frame.
    if plan.get('contacts_mm') is None:
        return None
    import trimesh
    pts=np.asarray(plan['contacts_mm'],dtype=float)
    if pts.shape!=(2,3) or not np.isfinite(pts).all():
        raise ValueError('需要两个有限的表面坐标')
    pair=(pts-np.asarray(plan['center']))@np.asarray(plan['rotation']).T
    if (np.linalg.norm(pair.mean(axis=0))>.002 or np.max(abs(pair[:,[0,2]]))>.002
            or abs(pair[0,1]-pair[1,1])<.5):
        raise ValueError('抓取点与夹爪中心或闭合方向不一致，请重新选点')
    _,distance,faces=trimesh.proximity.closest_point_naive(mesh,pair)
    if np.max(distance)>.002 or not np.isfinite(distance).all():
        raise ValueError('夹持点偏离模型表面，请重新选点')
    normals=mesh.face_normals[faces]
    return dict(clamp_span_mm=float(abs(pair[0,1]-pair[1,1])),
                points_gripper_mm=pair.tolist(),surface_error_mm=distance.tolist(),
                face_ids=faces.tolist(),normal_alignment=(np.sign(pair[:,1])*normals[:,1]).tolist())


def prepare(job,plan):
    from prepare_mesh_target import load,audit_for_binding
    center,R,mass,force,scale,steps,path=parse(plan)
    original=job/'source.stl'
    mesh=load(original,scale)
    if not len(mesh.vertices) or len(mesh.faces)>300000:raise ValueError('Use 1–300000 triangles')
    if not (np.all(center>=mesh.bounds[0]-.001) and np.all(center<=mesh.bounds[1]+.001)):
        raise ValueError('Grasp centre outside object bounds')
    mesh.vertices=(mesh.vertices-center)@R.T
    region=selected_region(plan,mesh)
    half=np.max(np.abs(mesh.vertices),axis=0)
    half[2]=-mesh.bounds[0,2]
    if min(half)<=0 or half[1]>32.6:raise ValueError('Check table height and gripper clearance (max half-width 32.6 mm)')
    proxy=not mesh.is_convex
    if proxy and not plan.get('allow_proxy',False):
        raise ValueError('Non-convex object: confirm table convex hull proxy or provide convex STL')
    model=job/'object_mm.stl'
    mesh.export(model)
    audit=audit_for_binding(model,.001)
    atomic_json(job/'trajectory.json',path.tolist())
    cmd=['apps/fr3_grasp.py','smoke',str(steps),'--mesh-file','object_mm.stl',
         '--mesh-half-mm',*map(str,half),'--mesh-scale','0.001','--mass-kg',str(mass),
         '--clamp-N',str(force),'--mesh-lift-mm',str(path[-1,3]),'--trajectory','trajectory.json',
         '--mesh-environment','convex_hull_proxy' if proxy else 'exact_convex']
    environment=cmd[-1]
    if 'motion' in plan:
        motion=validate_motion(plan['motion'],path,steps)
        atomic_json(job/'motion.json',motion)
        cmd.extend(['--motion','motion.json'])
    data=dict(plan=plan,selected_region=region,sha256=hashlib.sha256(original.read_bytes()).hexdigest(),audit=audit,
              environment=environment,half_mm=half.tolist(),argv=cmd)
    atomic_json(job/'config.json',data)
    return cmd

def status(job,phase,**kw):
    atomic_json(job/'status.json',dict(id=job.name,phase=phase,**kw))

def worker(job):
    from autotune import tune
    plan=json.loads((job/'plan.json').read_text())
    budget=memory_budget(plan)
    if budget:os.environ['TACTILE_BUDGET_MIB']=str(budget)
    if plan.get('tune_only'):
        status(job,'tuning')
        result=tune('fr3',True)
        status(job,'tuned',chosen=result['chosen'],scores=result['scores_ms'])
        return
    status(job,'checking')
    cmd=prepare(job,plan)
    env=os.environ.copy()
    env['TACTILE_STREAM_CHECKPOINT']='1'
    if plan.get('auto',True):
        status(job,'tuning')
        # Probe in a separate process so no context survives into the simulation.
        sp.run([sys.executable,'apps/autotune.py','fr3'],cwd=ROOT,env=env,check=True,timeout=1500)
    else:
        env['TACTILE_AUTOTUNE']='0'
    for name in ('object_mm.stl','trajectory.json','motion.json'):
        if name not in cmd:continue
        cmd[cmd.index(name)]=str(job/name)
    status(job,'running',steps=plan['steps'])
    p=sp.run([sys.executable,*cmd,'--output',str(job)],cwd=ROOT,env=env)
    path=job/f"smoke_{plan['steps']}_calibrated.json"
    if not path.exists():raise RuntimeError(f'No solver report, exit {p.returncode}')
    report=json.loads(path.read_text())
    rows=report['rows']
    frames=[]
    for r in rows:
        if 'target_mm' in r and (r['frame']%10==0 or r is rows[-1]):
            frames.append([r['frame'],r['payload_motion_mm'],r['payload_quat_wxyz'],
                           r['jaw_mid_mm'],r['jaw_q_mm'],[abs(w[2]) for w in r['wrench']],r.get('wrist_yaw_deg',0),r.get('opening',False)])
    atomic_json(job/'replay.json',frames)
    contact=report.get('grip_centers')
    if contact and contact['valid'] and plan.get('contacts_mm'):
        targets=np.asarray(json.loads((job/'config.json').read_text())['selected_region']['points_gripper_mm'])
        observed=np.asarray([c['object_mm'] for c in contact['centers']])
        delta=observed[np.argsort(observed[:,1])]-targets[np.argsort(targets[:,1])]
        contact['error_mm']=np.linalg.norm(delta,axis=1).tolist()
    success=p.returncode==0 and report.get('action_pass') and report.get('complete')
    status(job,'passed' if success else 'failed',fr3_mount=report.get('fr3_mount'),contact=contact,score=report.get('task_score'),
           done=len(rows),error=report.get('error'),report=path.name,
           elapsed_ms=report.get('performance',{}).get('loop_ms'))

def snapshot(job):
    data=json.loads((job/'status.json').read_text())
    if data['phase']=='running':
        path=next(job.glob('*.progress.jsonl'),None)
        if path:
            with path.open('rb') as f:
                f.seek(max(0,path.stat().st_size-65000))
                lines=f.readlines()
            for line in lines[::-1]:
                try:r=json.loads(line)
                except (ValueError,UnicodeError):continue
                data.update(done=r['frame']+1,force=[abs(w[2]) for w in r['wrench']],height=r['payload_motion_mm'][2])
                break
    if data['phase'] in ('failed','error'):
        data['detail']=(job/'run.log').read_text(errors='replace')[-700:]
    return data

class Queue:
    def __init__(self):
        self.lock=threading.Lock()
        self.current=None
        self.proc=None
    def launch(self,plan):
        with self.lock:
            if self.proc and self.proc.poll() is None:raise ValueError('GPU busy')
            memory_budget(plan)
            if not plan.get('tune_only'):
                parse(plan)
                raw=base64.b64decode(plan.pop('stl'),validate=True)
                if not 20<=len(raw)<=20*1024**2:raise ValueError('Invalid STL size')
            job=JOBS/uuid.uuid4().hex
            job.mkdir(parents=True,mode=0o700)
            if not plan.get('tune_only'):(job/'source.stl').write_bytes(raw)
            atomic_json(job/'plan.json',plan)
            status(job,'queued')
            with (job/'run.log').open('w') as out:
                self.proc=sp.Popen([sys.executable,'-u',__file__,'--worker',str(job)],cwd=ROOT,
                                   stdout=out,stderr=sp.STDOUT,start_new_session=True)
            self.current=job
            return {'id':job.name}
    def stop(self,job):
        with self.lock:
            if job==self.current and self.proc and self.proc.poll() is None:
                os.killpg(self.proc.pid,signal.SIGTERM)
                try:self.proc.wait(timeout=4)
                except sp.TimeoutExpired:
                    os.killpg(self.proc.pid,signal.SIGKILL)
                    self.proc.wait()
                status(job,'cancelled')
            return snapshot(job)

queue=Queue()
def job_path(key):
    if not re.fullmatch('[0-9a-f]{32}',key):raise ValueError('Invalid job')
    return JOBS/key

class Handler(BaseHTTPRequestHandler):
    def check(self):
        host=self.headers.get('Host','')
        return re.fullmatch(r'(localhost|127\.0\.0\.1)(:\d+)?',host) and self.headers.get('Origin','http://'+host)=='http://'+host
    def send(self,data,mime='application/json'):
        if not isinstance(data,bytes):data=json.dumps(data,allow_nan=False).encode()
        self.send_response(200);self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if not self.check():return self.send_error(403)
        p=self.path.split('?')[0]
        if p=='/':p='/index.html'
        if p in ('/index.html','/ui.js','/ui.css','/three.js'):
            return self.send((WEB/p[1:]).read_bytes(),{'.js':'text/javascript','.css':'text/css','.html':'text/html; charset=utf-8'}[Path(p).suffix])
        if p in ('/hand.dae','/finger.dae','/FRANKA-NOTICE.txt','/FRANKA-LICENSE.txt'):
            return self.send((WEB/p[1:]).read_bytes(),'text/plain; charset=utf-8')
        if p=='/fr3.glb':
            return self.send((WEB/'fr3.glb').read_bytes(),'model/gltf-binary')
        if p in ('/v12a_adapter.stl','/v12a_hardware.stl','/v12a_bond.stl','/v12a_pads.stl','/v12a_silicone.stl'):
            return self.send((ROOT/'scenes/fr3/assets'/p[1:]).read_bytes(),'application/octet-stream')
        if p=='/example.stl':return self.send((ROOT/'tests/assets/stl/cylinder256.stl').read_bytes(),'application/octet-stream')
        if p=='/device':
            return self.send(dict(gpu=self.server.gpu,current=queue.current.name if queue.current else None))
        m=re.fullmatch(r'/jobs/([0-9a-f]{32})/(status|config.json|plan.json|replay.json|object_mm.stl|trajectory.json|motion.json|joints.json|source.stl|run.log|smoke_\d+_calibrated.json)',p)
        if not m:return self.send_error(404)
        job=job_path(m[1])
        if not (job/'status.json').exists():return self.send_error(404)
        if m[2]=='status':
            data=snapshot(job)
            if (job!=queue.current or queue.proc.poll() is not None) and data['phase'] in ('running','tuning','queued','checking'):
                data.update(phase='error',error='Worker stopped. Check run.log')
            return self.send(data)
        if m[2]=='joints.json':
            # Existing 50 Hz joint snapshots, with the exact last checkpoint if present.
            source=next(job.glob('smoke_*_calibrated_video_traj.npz'),None)
            if not source:return self.send([])
            with np.load(source,allow_pickle=False) as z:
                samples=[[int(step),q[:7].tolist()] for step,q in zip(z['step'],z['qpos'])]
            last=json.loads((job/'status.json').read_text()).get('done',0)-1
            final=next(job.glob(f'smoke_*_calibrated_f{last}.npz'),None)
            if final and samples and samples[-1][0]<last:
                with np.load(final,allow_pickle=False) as z:
                    samples.append([last,z['qpos'][:7].tolist()])
            return self.send(samples)
        file=job/m[2]
        if not file.is_file():return self.send_error(404)
        return self.send(file.read_bytes(),'application/json' if m[2].endswith('.json') else 'application/octet-stream')
    def do_POST(self):
        if not self.check() or self.headers.get('Content-Type')!='application/json' or self.headers.get('X-Studio')!='1':
            return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size<=0 or size>29*1024**2:return self.send_error(413)
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):raise ValueError('Expected a JSON object')
            if self.path=='/run':return self.send(queue.launch(data))
            if self.path=='/stop':return self.send(queue.stop(job_path(data['id'])))
            self.send_error(404)
        except (TypeError,ValueError,KeyError,AttributeError,OSError,OverflowError) as e:self.send({'error':str(e)})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--worker',type=Path)
    a=p.parse_args()
    if a.worker:
        try:worker(a.worker)
        except Exception as exc:
            status(a.worker,'error',error=str(exc))
            raise
    else:
        server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
        server.gpu=sp.check_output(['nvidia-smi','-i',gpu_uuid(),'--query-gpu=index,name,memory.total','--format=csv,noheader'],text=True).strip()
        signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
        print(f'http://127.0.0.1:{server.server_port}',flush=True)
        try:server.serve_forever()
        finally:
            if queue.current:queue.stop(queue.current)
            server.server_close()
if __name__=='__main__':main()
