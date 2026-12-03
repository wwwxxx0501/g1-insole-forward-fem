"""Unitree G1 dance observation and joint target, using the published CSV and ONNX."""
from pathlib import Path
import hashlib
import numpy as np
import onnxruntime as ort
import yaml
from scipy.spatial.transform import Rotation

START = {'dance_102': 2.8, 'gangnam_style': 5.2}
END = {'dance_102': 24., 'gangnam_style': 25.5}


def torso(base, joints):
    return base * Rotation.from_euler('ZXY', joints[[12,13,14]])


def yaw(rotation):
    r = rotation.as_matrix()
    return Rotation.from_euler('z',np.arctan2(r[1,0],r[0,0]))


class Dance:
    def __init__(self, root, case, options):
        path = Path(root) / case
        csv, = (path/'params').glob('*.csv')
        model = path/'exported/policy.onnx'
        self.cfg=yaml.safe_load((path/'params/deploy.yaml').read_text())
        self.session=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
        self.data=np.loadtxt(csv,delimiter=',')
        self.pos=self.data[:,7:]
        if self.pos.shape[1] != 29: raise ValueError('unexpected motion joint count')
        speed=np.diff(self.pos,axis=0)*60.
        self.vel=np.concatenate((speed,speed[-1:]))
        self.start=START[case]
        self.order=np.asarray(self.cfg['joint_ids_map'])
        self.nominal=np.asarray(self.cfg['default_joint_pos'])
        self.scale=np.asarray(self.cfg['actions']['JointPositionAction']['scale'])
        self.offset=np.asarray(self.cfg['actions']['JointPositionAction']['offset'])
        self.previous=np.zeros(29)
        self.rotation=None
        self.identity=dict(case=case,csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                           policy_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                           start_file_s=self.start,end_file_s=END[case],reference_Hz=60,policy_Hz=50)

    def initial_state(self):
        # Start the fixed-duration test at the published motion pose and velocity.
        j=int(round(60*self.start))
        q0=Rotation.from_quat(self.data[j,3:7])
        q1=Rotation.from_quat(self.data[j+1,3:7])
        return dict(joints=self.pos[j].copy(), joint_velocity=self.vel[j].copy(),
                    quaternion=self.data[j,[6,3,4,5]], root_velocity=60*(self.data[j+1,:3]-self.data[j,:3]),
                    angular_velocity=60*(q0.inv()*q1).as_rotvec())

    def target(self,t,root_wxyz,q,qd,omega):
        n=len(self.pos)
        tt=t+self.start
        if tt>END[self.identity['case']]+1.e-8: raise ValueError('dance exceeds published clip')
        j=min(n-1,int(np.floor(np.clip(tt*60/n,0.,1.)*(n-1)+.5)))
        b=round((tt*60-j)*1.e5)/1.e5
        j1=min(j+1,n-1)
        p=(1-b)*self.pos[j]+b*self.pos[j1]
        v=(1-b)*self.vel[j]+b*self.vel[j1]
        r0=Rotation.from_quat(self.data[j,3:7]);r1=Rotation.from_quat(self.data[j1,3:7])
        rref=r0*Rotation.from_rotvec(b*(r0.inv()*r1).as_rotvec())
        actual=torso(Rotation.from_quat(root_wxyz[[1,2,3,0]]),q)
        if self.rotation is None:
            self.rotation=yaw(actual)*yaw(Rotation.from_quat(self.data[0,3:7])).inv()
        anchor=actual.inv()*self.rotation*torso(rref,p)
        obs=np.concatenate((p[self.order],v[self.order],anchor.as_matrix()[:,:2].ravel(),
                            omega,q[self.order]-self.nominal,qd[self.order],self.previous))
        obs=obs.astype(np.float32)[None,:]
        self.previous=self.session.run(None,{self.session.get_inputs()[0].name:obs})[0].ravel()
        if self.previous.shape!=(29,) or not np.isfinite(self.previous).all():raise ValueError('invalid dance action')
        return self.offset+self.scale*self.previous
