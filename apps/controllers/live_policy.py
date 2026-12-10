"""Restore the real ONNX observation prefix, then use live MuJoCo states."""
from collections import deque
from pathlib import Path
import json
import numpy as np
class Policy:
    def __init__(self,base,case,k,m,cfg,targets):
        import onnxruntime as ort,mujoco as mj
        self.mj=mj;opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(base/'policy/policy.onnx'),opts,providers=['CPUExecutionProvider'])
        self.order=np.asarray(cfg['joint_ids_map']);j=m.actuator_trnid[:,0][self.order];self.qa=m.jnt_qposadr[j];self.va=m.jnt_dofadr[j]
        self.nom=np.asarray(cfg['default_joint_pos']);self.scale=np.array(cfg['actions']['JointPositionAction']['scale'])
        d=base/'bench'/case;self.knots=np.array(json.loads((d/'command.json').read_text())['knots'])
        self.history=[deque(maxlen=5) for _ in range(6)];self.live_calls=[]
        q=np.load(d/'qpos.npy',mmap_mode='r');v=np.load(d/'qvel.npy',mmap_mode='r')
        last=k//20*20
        self.last=np.zeros(len(self.nom))
        for tick in range(0,last+1,20):
            self.add(tick,q[tick],v[tick],self.last);self.last=self.infer()
        recorded=np.load(d/f'checkpoint_{k:04d}.npz')['ctrl']
        self.reference_max_error=float(np.max(abs(self.nom+self.scale*self.last-recorded[self.order])))
        if self.reference_max_error>1.e-4:raise ValueError(f'archived policy input mismatch {self.reference_max_error}')
    def add(self,tick,q,v,prior):
        R=np.empty(9);self.mj.mju_quat2Mat(R,q[3:7])
        c=np.array([np.interp(tick*.001,self.knots[:,0],self.knots[:,j]) for j in (1,2,3)])
        for buf,z in zip(self.history,[.2*v[3:6],-R.reshape(3,3)[2],c,q[self.qa]-self.nom,.05*v[self.va],prior]):
            if not buf:buf.extend(np.array(z,copy=True) for _ in range(4))
            buf.append(np.array(z,copy=True))
    def infer(self):
        return self.session.run(None,{'obs':np.concatenate([np.concatenate(h) for h in self.history]).astype('f')[None]})[0].ravel()
    def drive(self,tick,data):
        if tick%20:return
        self.add(tick,data.qpos,data.qvel,self.last);self.last=self.infer();data.ctrl[self.order]=self.nom+self.scale*self.last
        self.live_calls.append(dict(tick=tick,targets=data.ctrl.tolist()))

