"""Fixed-world terrain placement and swing-phase translation for G1."""
import ctypes as ct
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


class StaticTerrain:
    names = ['terrain_left','terrain_right']

    def __init__(self, root, path, angle, threshold):
        self.threshold = threshold
        phi = np.radians(angle)
        self.normal = np.array([-np.sin(phi),0,np.cos(phi)])
        self.forward = np.array([np.cos(phi),0,np.sin(phi)])
        self.zero = [0,0]
        self.loaded = [False,False]
        self.events = []
        quat = f'{np.cos(phi/2)} 0 {-np.sin(phi/2)} 0'
        ET.SubElement(root.find('asset'),'mesh',name='terrain_asset',file=str(Path(path).resolve()),scale='.001 .001 .001')
        world = root.find('worldbody')
        for name in self.names:
            ET.SubElement(world,'geom',type='mesh',mesh='terrain_asset',name=name,quat=quat,
                          pos='0 0 0',contype='0',conaffinity='0',rgba='0 0 0 0')
        center = -.007*self.normal
        ET.SubElement(world,'geom',type='box',name='visual_floor',size='3 .65 .007',
                      pos=' '.join(map(str,center)),quat=quat,contype='0',conaffinity='0',rgba='.46 .48 .50 1')
        if threshold:
            ET.SubElement(world,'geom',type='mesh',name='visible_threshold',mesh='terrain_asset',contype='0',
                          conaffinity='0',rgba='.55 .48 .39 1')

    def initialize(self, m, d, sites, surf, upright=False):
        self.ids = [m.geom(name).id for name in self.names]
        # Saved geom positions include the compiler's principal-frame transform.
        self.origin = m.geom_pos[self.ids].copy()
        self.surface = surf
        self.center = [0.,0.]
        tilt = np.arctan2(self.forward[2],self.forward[0])
        if upright:
            # Retain the policy's gravity-aligned torso while pitching the soles
            # up/down the terrain around the two ankle pitch joints.
            for side in ('left','right'):
                joint=m.joint(side+'_ankle_pitch_joint').id
                d.qpos[m.jnt_qposadr[joint]]-=tilt
        else:
            mj.mju_mulQuat(d.qpos[3:7],np.array([np.cos(tilt/2),0,-np.sin(tilt/2),0]),d.qpos[3:7].copy())
        mj.mj_kinematics(m,d)
        h = min(
            (self.corners(d,i)@self.normal).min() for i in sites)
        d.qpos[2] += (.00025-h)/self.normal[2]
        mj.mj_forward(m,d)

    def corners(self,d,site):
        return .001*self.surface@d.site_xmat[site].reshape(3,3).T+d.site_xpos[site]

    def update_load(self,forces):
        for side,force in enumerate(forces):
            if force==0:
                self.zero[side]+=1
            else:
                self.loaded[side]=True
                self.zero[side]=0

    def relocate(self,m,d,sites,lib,frame,command):
        if self.threshold:
            return []
        eligible=[j for j in (0,1) if self.loaded[j] and self.zero[j]>=5]
        if not eligible:
            return []
        mj.mj_kinematics(m,d)
        moved=[]
        for j in eligible:
            footprint=self.corners(d,sites[j])
            if (footprint@self.normal).min()<.002:
                continue
            extent=footprint@self.forward
            center=(extent.max()+extent.min())/2+np.clip(command*.2,-.065,.065)
            if abs(center-self.center[j])<.025:
                continue
            geom=self.ids[j]
            before=m.geom_pos[geom].copy()
            m.geom_pos[geom]=self.origin[j]+center*self.forward
            self.center[j]=float(center)
            mj.mj_kinematics(m,d)
            if not np.allclose(d.geom_xpos[geom],m.geom_pos[geom],rtol=0,atol=1e-12):
                raise RuntimeError('world geom failed to follow model position')
            lib.reset_relocated_mesh_pose.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
            if lib.reset_relocated_mesh_pose(m._address,d._address,j):
                raise RuntimeError('unloaded mesh pose reset rejected')
            moved.append(j)
            self.events.append(dict(frame=frame,side=j,zero_steps=self.zero[j],clearance_m=float((footprint@self.normal).min()),
                                    displacement_m=(m.geom_pos[geom]-before).tolist()))
        return moved

    def pose(self,d,sites,j):
        r=d.site_xmat[sites[j]].reshape(3,3)
        g=self.ids[j]
        return np.r_[(d.geom_xmat[g].reshape(3,3).T@r).ravel(),1000*r.T@(d.geom_xpos[g]-d.site_xpos[sites[j]])]
