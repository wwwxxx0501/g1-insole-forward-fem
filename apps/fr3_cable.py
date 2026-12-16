"""Native articulated cable and two independent, interacting h1.4 pads."""
import signal
import argparse,ctypes as ct,hashlib,json,os,sys,time,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from recording import VideoTrace
from task_scoring import harness,VERSION
import signal
def _timeout(signum,frame):raise TimeoutError("single step exceeded 180 s")
signal.signal(signal.SIGALRM,_timeout)
root=Path(__file__).resolve().parents[1];A=root/'scenes/fr3'
sys.path.insert(0,str(root/'adapters/python'))
import fr3_mount
from unified import NativePair,mesh_path,cp
import mujoco as mj
pa=argparse.ArgumentParser();pa.add_argument('links',type=int,choices=(16,24));pa.add_argument('--checkpoint',type=int,default=100);pa.add_argument('--resume',type=Path);pa.add_argument('--steps',type=int,default=385);pa.add_argument('--tag',default='run');pa.add_argument('--scenario',choices=['lift','slide','harness','wind'],default='lift');pa.add_argument('--force',type=float,default=2.5);pa.add_argument('--dt-ms',type=float,default=1.);pa.add_argument('--duration-s',type=float);pa.add_argument('--cable-material',choices=['legacy','real_copper_pvc'],default='legacy')
pa.add_argument('--cable-variant',choices=['low','mid','high'],default='mid')
pa.add_argument('--post-release-hold-s',type=float,default=0.,help='Explicit extra observation after opening; legacy duration unchanged')
pa.add_argument('--subdiv',type=int,choices=(7,8),help='Explicit comparison using the configured box or chain order')
args=pa.parse_args()
if not (0<args.dt_ms<=1):raise ValueError('dt-ms must be in (0,1]')
if args.duration_s is not None:args.steps=round(args.duration_s*1000/args.dt_ms)
original_requested_steps=args.steps
if args.cable_material=='real_copper_pvc' and args.post_release_hold_s>0:
    args.steps=max(args.steps,round((4.8+args.post_release_hold_s)*1000/args.dt_ms))

step_ratio=args.dt_ms
n=args.links
if args.scenario=='wind' and n!=24:raise ValueError('The audited winding fixture requires24 links; lift/slide/harness retain16/24 support')
dst=Path(os.environ['TACTILE_OUTPUT'])/f'{args.tag}_{n}_dual{os.getenv("DUAL_PAD","0")}.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
mesh=mesh_path('fr3','online');xml=A/f'cable_{n}.xml'
cable=ET.parse(xml).getroot()
# Effective material candidates, not an experimentally identified wire.
material_spec=dict(name='legacy',identification='archived elastic spring model; unchanged default')
if args.cable_material=='real_copper_pvc':
    if args.scenario!='wind':raise ValueError('material candidate currently audited only for wind')
    variants={'low':(.045,.0008,.0020,.0003),'mid':(.050,.0006,.0030,.00045),'high':(.055,.0004,.0040,.0006)}
    density,stiff,loss,damp=variants[args.cable_variant];link_mass=density*.300/n
    link=cable.find("worldbody/body[@name='link_0']")
    for body in link.iter('body'):
        inertial=body.find('inertial')
        if inertial is not None:
            old=float(inertial.get('mass'));inertial.set('mass',str(link_mass))
            inertial.set('diaginertia',' '.join(str(float(v)*link_mass/old)for v in inertial.get('diaginertia').split()))
        for joint in body.findall('joint'):
            if joint.get('type')=='ball':
                joint.set('stiffness',str(stiff));joint.set('damping',str(damp));joint.set('frictionloss',str(loss))
    material_spec=dict(name='real_copper_pvc',variant=args.cable_variant,identification='physics-informed candidate; no measured bending-cycle calibration',
        diameter_mm=5.,length_m=.300,linear_density_kg_m=density,total_mass_kg=n*link_mass,segment_mass_kg=link_mass,
        stiffness_Nm_rad=stiff,frictionloss_Nm=loss,damping_Nms_rad=damp,natural_reference='straight local ball quaternions',
        model='linear rotational spring + viscous damping + native per-DOF dry-friction stiction; not a full plastic constitutive law',
        parameter_basis='user-authorized ranges; catalogue scale reference in C/MATERIAL_BASIS.md; exact specimen needs weigh/bend/unload measurements',
        inertia_model='archived cylinder-link shape tensor scaled by mass; not artificial armature',external_end_tension_N=0.)

tree=ET.parse(A/fr3_mount.DYNAMIC_SCENE).getroot()
tree.find('compiler').set('meshdir',str(xml.parent/'assets'))
tree.find('option').set('timestep',str(args.dt_ms*.001))
world=tree.find('worldbody');world.append(cable.find("worldbody/body[@name='link_0']"))
home=np.array([0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4])
extension=ET.SubElement(tree,'extension');plugin=ET.SubElement(extension,'plugin',plugin='tactile.unified');sensor=ET.SubElement(tree,'sensor')
for s in ('left','right'):
    inst=ET.SubElement(plugin,'instance',name=s)
    for key,value in dict(face=s+'_face',profile='fr3',target='segment_0',nodes=str(len(np.load(mesh)['xyz_mm'])),segments=str(n)).items():ET.SubElement(inst,'config',key=key,value=value)
    ET.SubElement(sensor,'plugin',instance=s)
build=Path(os.environ.get('TACTILE_LIBRARY_DIR',root/'build'));core=build/'libtactile_sim.so';so=build/'libtactile_mujoco.so';ct.CDLL(str(core),mode=ct.RTLD_GLOBAL);mj.mj_loadPluginLibrary(str(so));lib=ct.CDLL(str(so));P=ct.c_void_p
lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.chain_wrenches.argtypes=[P,ct.c_int,ct.c_int,P]
doc=ET.tostring(tree,encoding='unicode')
m=mj.MjModel.from_xml_string(doc);d=mj.MjData(m);jaw=[m.joint(f'fr3_finger_joint{k}').qposadr[0] for k in (1,2)]
sites=[m.site(s+'_face').id for s in ('left','right')]
cmd=np.full(2,fr3_mount.CABLE_START_M);d.qpos[:7]=home;d.qpos[jaw]=cmd;d.ctrl[:7]=home;d.ctrl[7:9]=cmd;mj.mj_kinematics(m,d)
mid=d.site_xpos[sites].mean(0);pitch=.300/n;orientation=d.site_xmat[sites[0]].reshape(3,3).copy();axis=orientation[:,0]
world.find("body[@name='link_0']").set('pos',' '.join(map(str,mid-((10*np.cos(np.radians(78.))+8.5) if args.scenario=='wind' and n==24 else 12.25 if args.scenario=='harness' and n==24 else 1.25)*pitch*axis)))
from scipy.spatial.transform import Rotation
# Capsule roots point along local x; orient the tether along the pad tangent.
frame=orientation.copy()
if args.scenario=='wind':frame=Rotation.from_rotvec(np.array([0.,0.,np.radians(78.)])) .as_matrix()@frame
quat=Rotation.from_matrix(frame).as_quat()
world.find("body[@name='link_0']").set('quat',' '.join(map(str,quat[[3,0,1,2]])))
if args.scenario in ('harness','wind'):
    # A laid cable is acquired from a real table, rather than dropped while jaws close.
    for gg in world.findall(".//geom"):
        if gg.get('name','').startswith('segment_'):
            gg.set('contype','20' if args.scenario=='wind' else '4');gg.set('conaffinity','24' if args.scenario=='wind' else '8')
            if args.scenario=='wind':
                gg.set('solref','.001 1');gg.set('solimp','.99 .99 .001');gg.set('margin','.0002')
    if args.scenario=='wind':
        # Four disjoint boards form a bounded pickup notch, not an open strip.
        # Notch widened 1 mm per side from rounded request to keep exact PCB clearance >15 mm.
        notch=(.274,.339,-.038,.038)
        rectangles=[(.100,notch[0],-.200,.140),(notch[1],.560,-.200,.140),
                    (notch[0],notch[1],-.200,notch[2]),(notch[0],notch[1],notch[3],.140)]
        for j,(x0,x1,y0,y1) in enumerate(rectangles):
            ET.SubElement(world,'geom',name='cable_pickup_table_'+str(j),type='box',
                size=f'{(x1-x0)/2} {(y1-y0)/2} .01',
                pos=f'{(x0+x1)/2} {(y0+y1)/2} {mid[2]-.0125}',
                contype='8',conaffinity='4',friction='.5 .001 .001',rgba='.36 .39 .42 1')
    else:
        ET.SubElement(world,'geom',name='cable_pickup_table',type='box',size='.32 .15 .01',
            pos=' '.join(map(str,mid+np.array([0.,0.,-.0125]))),contype='8',conaffinity='4',
            friction='.5 .001 .001',rgba='.36 .39 .42 1')

# 4/8 cable-environment bits plus bit16 self collision. Pads remain 0/0.
# Native contact margin is explicit; the FEM barrier dh stays 0.005 mm.
if args.scenario=='wind':
    horizontal_axis=axis.copy();horizontal_axis[2]=0.;horizontal_axis/=np.linalg.norm(horizontal_axis)
    across=np.cross(np.array([0.,0.,1.]),horizontal_axis)
    pillar_center=mid-.045*horizontal_axis+.015*across+np.array([0.,0.,.020])
    ET.SubElement(world,'geom',name='cable_winding_pillar',type='cylinder',size='.012 .060',
        pos=' '.join(map(str,pillar_center)),contype='8',conaffinity='4',friction='.5 .001 .001',
        solref='.001 1',solimp='.99 .99 .001',margin='.0002',rgba='.22 .45 .65 1')
if args.scenario=='wind' and os.getenv('TACTILE_CABLE_EXIT_GUIDE')=='1':
    # Physical exit guide, same8/4 environmental masks and0.5 friction.
    ET.SubElement(world,'geom',name='cable_exit_guide',type='cylinder',size='.006 .030',
        pos=f'.368 -.034 {mid[2]-.0025+.030}',contype='8',conaffinity='4',friction='.5 .001 .001',
        solref='.001 1',solimp='.99 .99 .001',margin='.0002',rgba='.65 .45 .22 1')
doc=ET.tostring(tree,encoding='unicode');scene=dst.with_suffix('.xml');scene.write_text(doc)
m=mj.MjModel.from_xml_string(doc);d=mj.MjData(m);d.qpos[:7]=home;d.qpos[jaw]=cmd;d.ctrl[:7]=home;d.ctrl[7:9]=cmd;mj.mj_kinematics(m,d)
if args.scenario=='wind':
    # Initial slack shape is independent of the straight material reference.
    # link_0 already has no joint and is world-fixed in the archived model.
    assert not list(world.find("body[@name='link_0']").findall('joint'))
    bend_axis=frame.T@np.array([0.,0.,1.])
    for j,degrees in [(5,-156.),(10,78.)]:
        adr=m.joint('joint_'+str(j)).qposadr[0]
        qq=Rotation.from_rotvec(np.radians(degrees)*bend_axis).as_quat()[[3,0,1,2]]
        d.qpos[adr:adr+4]=qq
        m.qpos_spring[adr:adr+4]=qq if args.cable_material=='legacy' else np.array([1.,0.,0.,0.])
    mj.mj_kinematics(m,d)
    anchor=d.xpos[m.body('link_1').id].copy();available=17.5*pitch
    radius=.012+.0025;local_a=anchor[:2]-pillar_center[:2]
    a0=np.arctan2(local_a[1],local_a[0]);ra=np.linalg.norm(local_a)
    initial=mid[:2]-pillar_center[:2];rh=np.linalg.norm(initial);h0=np.arctan2(initial[1],initial[0])
    # Lower-side tangency followed in the commanded CCW winding direction.
    tangent_anchor=a0+np.arccos(radius/ra)
    paths=[]
    for ang in np.linspace(0,np.radians(175.),176):
        rh_upper=1.35*rh
        tangent_hand=h0+ang-np.arccos(radius/rh_upper)
        arc=(tangent_hand-tangent_anchor)%(2*np.pi)
        planar=np.sqrt(ra*ra-radius*radius)+np.sqrt(rh_upper*rh_upper-radius*radius)+radius*arc
        paths.append(np.hypot(planar,.035))
    assert max(paths)<=.90*available,(max(paths),.90*available)
    table_geoms=[g for g in range(m.ngeom) if 'table' in m.geom(g).name]
    clearance_geoms=[m.geom(side+'_'+part).id for side in ('left','right') for part in ('pcb','silicone')]
    def support_clearance():
        return {m.geom(g).name:1000*min(mj.mj_geomDistance(m,d,g,t,1.,None) for t in table_geoms) for g in clearance_geoms}
    initial_clearance=support_clearance()
    assert min(initial_clearance.values())>15.,initial_clearance
g=m.geom('segment_0').id;geoms=[m.geom(f'segment_{k}').id for k in range(n)];bodies=m.geom_bodyid[geoms];pitch_mm=1000*pitch
pillar=m.geom('cable_winding_pillar').id if args.scenario=='wind' else -1
guide=m.geom('cable_exit_guide').id if args.scenario=='wind' and os.getenv('TACTILE_CABLE_EXIT_GUIDE')=='1' else -1
pad_bodies={m.body('fr3_'+side+'finger').id for side in ('left','right')}
if pillar>=0:
    assert all((int(m.geom_contype[g]) & int(m.geom_conaffinity[pillar])) or (int(m.geom_contype[pillar]) & int(m.geom_conaffinity[g])) for g in geoms)
def pose(site):
    A0=d.site_xmat[site].reshape(3,3);B=d.geom_xmat[g].reshape(3,3);o=d.site_xpos[site]-.0074*A0[:,2];return np.r_[(B.T@A0).ravel(),1000*A0.T@(d.geom_xpos[g]-o)]
# Keep the historical cable default. Only explicit legacy replay consults the path.
options=json.loads((root/'configs/default_runtime.json').read_text())['fr3']
orders=options['surface_subdiv_by_kind']
legacy_subdiv=os.getenv('TACTILE_CABLE_SUBDIV_LEGACY')=='1'
key='chain' if legacy_subdiv and 'chain' in __file__ else 'box'
if args.subdiv is not None:
    key={7:'box',8:'chain'}[args.subdiv]
    if int(orders[key])!=args.subdiv:raise ValueError('requested subdivision disagrees with runtime configuration')
subdivision=int(orders[key])
subdivision_info=dict(subdivision_requested=args.subdiv if args.subdiv is not None else int(orders['chain']),
                      subdivision_resolved=subdivision,
                      subdivision_source=('explicit' if args.subdiv is not None else 'legacy_filename' if legacy_subdiv else 'cable_default')
                                         +'.surface_subdiv_by_kind.'+key)
if args.scenario=='wind' and os.getenv('TACTILE_CABLE_PREFLIGHT_ONLY')=='1':
    report=dict(initial_clearance_mm=initial_clearance,path_upper_mm=1000*max(paths),available_length_mm=1000*available,limit_mm=900*available,
                root_world_fixed=True,anchor_reference='fixed link_0 tip / joint_1',grip_segment=18,root_anchor=anchor.tolist(),all_table_geoms=[m.geom(g).name for g in table_geoms],initial_pillar_gap_mm=1000*min(mj.mj_geomDistance(m,d,int(g),pillar,.1,None) for g in geoms),grip_center_error_mm=(1000*(d.geom_xpos[geoms[18]]-mid)).tolist())
    report.update(**subdivision_info,cable_material=material_spec,segment_mass_kg=m.body_mass[bodies].tolist(),spring_reference=m.qpos_spring.tolist())
    dst.with_suffix('.preflight.json').write_text(json.dumps(report,indent=2))
    mj.mj_saveLastXML(str(scene),m)
    print(report,flush=True);sys.exit(0)
options['max_N']=float(os.getenv('FR3_TOL',str(options['max_N'])))
options['seed']=int(os.getenv('FR3_SEED',str(options['seed'])))
options['cached_lu']=int(os.getenv('FR3_CACHE_LU',str(options['cached_lu'])))
os.environ['TACTILE_FR3_NEAR_WITNESS']='1'
binding_start=time.perf_counter()
pair=NativePair(lib,m,d,solver_options=options,family='fr3',mode='online',kind='chain',seeds=[(pose(i),None) for i in sites],subdiv=subdivision,compensate=True)
binding_wall_ms=(time.perf_counter()-binding_start)*1000
if args.scenario=='wind':
    # Prove the reference silicone FEM domain is enclosed by its rigid box.
    # Subtracting the maximum nodal displacement then certifies the deformed
    # piecewise-linear volume, beyond the named rigid visual geom check.
    for side,pad in enumerate(pair.pads):
        site=sites[side];rr=d.site_xmat[site].reshape(3,3)
        origin=d.site_xpos[site]-.0074*rr[:,2]
        rest=pad.X[pad.X[:,2]<=7.+1e-10]
        wg=.001*rest@rr.T+origin
        gid=m.geom(('left','right')[side]+'_silicone').id
        loc=(wg-d.geom_xpos[gid])@d.geom_xmat[gid].reshape(3,3)
        assert np.max(np.abs(loc)-m.geom_size[gid])<1e-9


lib.set_chain_search_options.argtypes=[P,ct.c_int,ct.c_int]
for side in range(2):
    if lib.set_chain_search_options(d._address,side,int(os.getenv("CHAIN_CERT","0"))):raise RuntimeError("chain certificate setup")
mj.mj_saveLastXML(str(scene),m)  # bind the delivered canonical XML, before hashing
rows=[];result=dict(scoring_version=VERSION,inputs={str(f):sha(f) for f in (xml,scene,mesh,core,so,Path(__file__),root/'adapters/python/unified.py')},dt_s=m.opt.timestep,links=n,pitch_mm=pitch_mm,gravity=m.opt.gravity.tolist(),cable_total_mass_kg=float(m.body_mass[bodies].sum()),cable_segment_masses_kg=m.body_mass[bodies].tolist(),cable_joint_damping_Nms=m.dof_damping[[m.joint(f'joint_{j}').dofadr[0] for j in range(1,n)]].tolist(),setpoint_N=args.force,requested=args.steps,complete=False,rows=rows)
def save():
    t=dst.with_suffix('.part');t.write_text(json.dumps(result,allow_nan=False));t.replace(dst)
video=VideoTrace(dst.with_name(dst.stem+'_video_traj.npz'),scene,'fr3',dt_s=m.opt.timestep);video.bind_surface(pair)
from runtime_guard import StepWatchdog
watchdog=StepWatchdog(dst.with_suffix('.timeout.json'))
result['visualization_capture_only']=bool(video.surface_pair is not None)
result['cable_material']=material_spec
result['requested_base_steps']=original_requested_steps
result['explicit_observation_extension_s']=(args.steps-original_requested_steps)*m.opt.timestep
result['post_release_hold_requested_s']=args.post_release_hold_s

result['cable_material']['actual_segment_mass_kg']=m.body_mass[bodies].tolist()
result['cable_material']['actual_segment_inertia_kg_m2']=m.body_inertia[bodies].tolist()
result['cable_material']['actual_joint_stiffness_Nm_rad']=[float(m.jnt_stiffness[m.joint('joint_'+str(i)).id])for i in range(1,n)]
result['cable_material']['actual_joint_frictionloss_Nm']=[m.dof_frictionloss[m.joint('joint_'+str(i)).dofadr[0]:m.joint('joint_'+str(i)).dofadr[0]+3].tolist()for i in range(1,n)]
result['cable_material']['natural_qpos_spring']=m.qpos_spring.tolist()

result['scenario']=args.scenario
result['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip() if (root/'.git').exists() else (root/'SOURCE_COMMIT').read_text().strip()
if args.scenario=='wind':result.update(qpos_spring=m.qpos_spring.tolist(),pickup_rest_geometry=('world-fixed legacy link_0; initial78degree V; spring follows initial V' if args.cable_material=='legacy' else 'world-fixed legacy link_0; initial78degree V; straight local spring reference; zero extra end force'),anchor_to_grip_length_mm=1000*available,path_upper_mm=1000*max(paths),initial_table_clearances_mm=initial_clearance)
if args.scenario=='wind':result['native_masks']=dict(cable=[20,24],pillar=[8,4],table=[8,4],self_collision_bit=16,native_margin_mm=.2,native_solref_s=.001)
profile=os.environ.get('TACTILE_PROFILE_STAGES')=='1'
lib.native_stage_times.argtypes=[P,ct.c_int,P]
first=0
max_time=int(os.getenv('BATCH_S','1650'));start=time.monotonic();N=0.;loads=np.zeros(2);previous_mocap=0.
WIND_LOAD_N=3.4;WIND_ASYM_N=1.3;wind_progress=0.;radius_scale=1.;wind_gate=1.;wind_angle=0.;wind_jam=None;jam_target=None;release_start_cmd=None;wind_finish_ms=None
if args.resume:
    with np.load(args.resume) as ck:
        fr3_mount.check_snapshot(ck)
        first=int(ck['frame']);N=float(ck['normal']);cmd=np.broadcast_to(ck['cmd'],(2,)).copy();previous_mocap=float(ck['travel']);loads=np.full(2,N)
        if 'field_0' not in ck:raise ValueError('resident snapshot is missing FEM history')
        samples=[(ck[f'info_{i}'],ck[f'field_{i}'],ck[f'velocity_{i}'] if f'velocity_{i}' in ck else None) for i in range(2)]
        pair.set_state((ck['state'],samples))
    result['inputs'][str(args.resume)]=sha(args.resume)
result.update(fr3_mount=fr3_mount.MODEL,**subdivision_info,subdiv=subdivision,first=first,dual=int(os.getenv('DUAL_PAD','0')),profile=profile,flags={key:os.getenv(key) for key in ('CHAIN_CERT','TACTILE_SAMPLE32','TACTILE_LAZY_FAN','TACTILE_LAG_SPD','TACTILE_SKIP_AIR_POINTS','TACTILE_FR3_LOCAL_SEED','TACTILE_PARALLEL_CHAIN_CCD')},options=options)
try:
    for k in range(first,args.steps):
        if time.monotonic()-start>max_time:raise TimeoutError('batch limit')
        k_ms=k*step_ratio
        phase='close' if k_ms<28 else 'hold' if k_ms<200 else args.scenario
        if phase=='close':cmd-=.000010*step_ratio
        else:cmd+=step_ratio*np.clip(.000012*(loads-args.force),-.000008,.000008)
        cmd=np.clip(cmd,*fr3_mount.CABLE_LIMITS_M);d.ctrl[7:9]=cmd
        travel=float(np.clip((k_ms-700)/1200,0,1)*.04) if args.scenario=='slide' else 0.
        lphase=np.clip((k_ms-250)/650,0,1);lift=float(lphase**3*(10-15*lphase+6*lphase*lphase)*.035)
        target=mid+np.array([0.,0.,lift])+travel*axis
        desired_orientation=orientation
        if args.scenario=='wind':
            smooth=lambda t:np.clip(t,0.,1.)**3*(10-15*np.clip(t,0.,1.)+6*np.clip(t,0.,1.)**2)
            if k_ms>=950 and wind_jam is None and rows:
                last=rows[-1];reasons=[]
                if max(loads)>4.2:reasons.append('pad_load_gt4.2N')
                # A converged expensive step pauses progress; it is not a permanent physical jam.
                if reasons:
                    wind_jam=dict(time_s=float(d.time),reasons=reasons,loads_N=loads.tolist(),min_d_mm=last['min_d_mm'],newton=last['newton'])
                    jam_target=d.site_xpos[sites].mean(0).copy()
            load_gate=float(np.clip((WIND_LOAD_N-float(max(loads)))/.6,0,1)*np.clip((WIND_ASYM_N-float(abs(loads[0]-loads[1])))/.4,0,1))
            iteration_gate=0. if rows and max(rows[-1]['newton'])>18 else 1.
            wind_gate=load_gate*iteration_gate
            if k_ms<950:wind_gate=1.
            if wind_jam is not None:wind_gate=0.
            if k_ms>=950 and wind_jam is None:wind_progress=min(2500.,wind_progress+step_ratio*wind_gate)
            radius_scale+=(1-np.exp(-m.opt.timestep/.05))*(1+.35*(1-load_gate)-radius_scale)
            # Constant-speed middle, with 125 ms C1 acceleration/deceleration ramps.
            x=wind_progress;ramp_ms=125.;duration_ms=2500.
            distance=.5*x*x/ramp_ms if x<ramp_ms else duration_ms-ramp_ms-.5*(duration_ms-x)**2/ramp_ms if x>duration_ms-ramp_ms else x-.5*ramp_ms
            wind_angle=np.radians(175.)*distance/(duration_ms-ramp_ms)
            if wind_progress>=duration_ms and wind_finish_ms is None:wind_finish_ms=k_ms
            c,ss=np.cos(wind_angle),np.sin(wind_angle);rotation=np.array([[c,-ss],[ss,c]])
            target[:2]=pillar_center[:2]+radius_scale*rotation@(mid[:2]-pillar_center[:2])
            # Smooth placement follows the 2.5 s winding segment; force/CCD gates remain unchanged.
            target[2]=mid[2]+.015+(lift-.015)*(1.-smooth((k_ms-wind_finish_ms-100.)/650.)) if wind_finish_ms is not None else mid[2]+lift
            rz=np.array([[c,-ss,0.],[ss,c,0.],[0.,0.,1.]])
            desired_orientation=rz@orientation
            if wind_jam is not None:target=jam_target.copy()
            elif wind_finish_ms is not None and k_ms>=wind_finish_ms+750.:
                if release_start_cmd is None:release_start_cmd=cmd.copy()
                release=smooth((k_ms-wind_finish_ms-750.)/600.)
                cmd=(1.-release)*release_start_cmd+release*np.full(2,fr3_mount.JAW_ZERO_M+.0244)
                d.ctrl[7:9]=cmd
        midpoint=d.site_xpos[sites].mean(0);jac=np.zeros((3,m.nv));rotj=np.zeros_like(jac)
        mj.mj_jacSite(m,d,jac,rotj,sites[0])
        jac2=np.zeros_like(jac);rotj2=np.zeros_like(rotj);mj.mj_jacSite(m,d,jac2,rotj2,sites[1]);jac=(jac+jac2)*.5;rotj=(rotj+rotj2)*.5
        rot=d.site_xmat[sites[0]].reshape(3,3);angle=.5*sum(np.cross(rot[:,j],desired_orientation[:,j]) for j in range(3))
        matrix=np.concatenate([jac[:,:7],rotj[:,:7]])
        delta=matrix.T@np.linalg.solve(matrix@matrix.T+np.eye(6)*1e-5,np.r_[target-midpoint,angle])
        d.ctrl[:7]=d.qpos[:7]+np.clip(delta,-.07,.07);d.qfrc_applied[:7]=d.qfrc_bias[:7]
        tension=.6*min(k_ms/700,1.) if args.scenario!='slide' else (.2 if k_ms<2200 else 1.0)
        if args.scenario=='wind':tension*=1.-smooth((k_ms-650.)/250.)
        if args.cable_material=='real_copper_pvc':tension=0. # gravity + real jaw/fixture only
        d.xfrc_applied[bodies[-1],:3]=tension*axis
        audit=k+1 in tuple(round(x/step_ratio) for x in (20,70,300,1000))+ (args.steps,)
        if audit:
         from surface_witness import previous,score
         predecessor=previous(pair,m,d)
        dst.with_suffix('.attempt').write_text(str(k+1))
        watchdog.arm();signal.alarm(180)
        a,b=cp.cuda.Event(),cp.cuda.Event();a.record();a.synchronize();dq=d.qvel.copy();t=time.perf_counter();mj.mj_step(m,d);mj_ms=(time.perf_counter()-t)*1000;b.record();b.synchronize();wall=1000*(time.perf_counter()-t)
        watchdog.disarm();signal.alarm(0)
        w=d.sensordata.reshape(2,33);diag=np.empty((2,12));link=np.empty((2,n,6))
        rot=d.site_xmat[sites].reshape(2,3,3);F=np.einsum('pij,pj->pi',rot,w[:,:3]);loads=abs(w[:,2]);N=float(np.mean(loads))
        for s in (0,1):
            lib.pilot_trace(d._address,s,diag[s].ctypes.data);assert lib.chain_wrenches(d._address,s,n,link[s].ctypes.data)==0
        assert np.isfinite(w).all() and (diag[:,10:12]>0).all() and (diag[:,9]<=options['max_N']).all()
        assert np.max(abs(link.sum(1)-w[:,:6]))<1e-7
        native=0.;table_N=0.;pillar_N=0.;pillar_contacts=0;self_contacts=0;contact_angles=[]
        for i,c in enumerate(d.contact):
            ga,gb=map(int,c.geom)
            if not (ga in geoms or gb in geoms):continue
            z=np.zeros(6);mj.mj_contactForce(m,d,i,z)
            if ga in geoms and gb in geoms:self_contacts+=1;continue
            if pillar>=0 and pillar in (ga,gb):
                pillar_contacts+=1;pillar_N+=np.linalg.norm(z[:3]);v=c.pos[:2]-pillar_center[:2]
                contact_angles.append(float(np.arctan2(v[1],v[0])%(2*np.pi)));continue
            other=gb if ga in geoms else ga;name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,other) or ''
            if name.startswith('cable_pickup_table'):table_N+=np.linalg.norm(z[:3]);continue
            body=int(m.geom_bodyid[other])
            while body and body not in pad_bodies:body=int(m.body_parentid[body])
            if body in pad_bodies:native+=np.linalg.norm(z[:3])
        if native>0.:raise RuntimeError('native pad-cable support is forbidden')
        pillar_gap_mm=None;finger_pillar_gap_mm=None;arc=0.
        if pillar>=0:
            pillar_gap_mm=1000*min(mj.mj_geomDistance(m,d,int(g),pillar,.1,None) for g in geoms)
            finger_pillar_gap_mm=1000*min(mj.mj_geomDistance(m,d,m.geom(side+'_'+part).id,pillar,.1,None) for side in ('left','right') for part in ('silicone','film','pcb'))
            if len(contact_angles)>1:
                angles=np.sort(contact_angles);arc=float(np.degrees(2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max()))
        center=d.site_xpos[sites].mean(0);seams=d.xanchor[[m.joint(f'joint_{j}').id for j in range(1,n)]]
        work=0.;h=m.opt.timestep
        for j in range(2):
            origin=d.site_xpos[sites[j]]-.0074*rot[j,:,2]
            jacv=np.zeros((3,m.nv));jacw=np.zeros_like(jacv)
            for body,wl in zip(bodies,link[j]):
                mj.mj_jac(m,d,jacv,jacw,origin,body)
                work-=h*((rot[j]@wl[:3])@(jacv@dq)+(rot[j]@wl[3:])@(jacw@dq))
            mj.mj_jac(m,d,jacv,jacw,origin,m.site_bodyid[sites[j]])
            work+=h*((rot[j]@w[j,:3])@(jacv@dq)+(rot[j]@w[j,3:6])@(jacw@dq))
        work+=F[:,0].sum()*(travel-previous_mocap)
        stats=np.zeros((2,19))
        if profile:
            for j in (0,1):assert lib.native_stage_times(d._address,j,stats[j].ctypes.data)==0
        if args.scenario=='wind':
            clearances=support_clearance()
            displacement_bound=[]
            for pad in pair.pads:
                with pad.stream:displacement_bound.append(float(cp.sqrt(cp.max(cp.sum(pad.q*pad.q,axis=1))).get()))
            deformed_skin_clearance={side+'_silicone':clearances[side+'_silicone']-displacement_bound[j] for j,side in enumerate(('left','right'))}
            if min(clearances.values())<=0 or min(deformed_skin_clearance.values())<=0:raise RuntimeError('table clearance failed: '+str((clearances,deformed_skin_clearance)))
        rows.append(dict(**pair.jacobian_extrema(),step=k+1,time_s=float(d.time),dt_s=float(m.opt.timestep),mj_step_wall_ms=mj_ms,total_contact_work_J=float(work),stages_per_pad=stats.tolist() if profile else None,phase=phase,wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(a,b),carriage_x_mm=1000*travel,
          normal_N=N,pad_Fx_N=F[:,0].tolist(),carriage_tangential_work_J=float(F[:,0].sum()*(travel-previous_mocap)),individual_pad_load_N=np.abs(w[:,2]).tolist(),
          body_force_norm_N=np.linalg.norm(link[:,:,:3],axis=2).tolist(),wrench_closure_N_Nm=float(np.max(abs(link.sum(1)-w[:,:6]))),seam_offsets_mm=(1000*(center[0]-seams[:,0])).tolist(),
          pillar_contacts=pillar_contacts,pillar_contact_N=float(pillar_N),pillar_gap_mm=pillar_gap_mm,finger_pillar_gap_mm=finger_pillar_gap_mm,pillar_contact_arc_deg=arc,native_self_contacts=self_contacts,Hall_18_uT=(1e6*w[:,6:]).reshape(18,3).tolist(),native_N=native,native_table_N=table_N,min_J=float(diag[:,10].min()),min_d_mm=float(diag[:,11].min()),max_N=float(diag[:,9].max()),newton=diag[:,6].tolist()))
        if args.scenario=='wind':
            rows[-1]['table_clearances_mm']=clearances
            if guide>=0:
                guide_clear={m.geom(g).name:1000*mj.mj_geomDistance(m,d,g,guide,1.,None) for g in clearance_geoms}
                guide_skin={side+'_silicone':guide_clear[side+'_silicone']-displacement_bound[i] for i,side in enumerate(('left','right'))}
                if min(guide_clear.values())<=0. or min(guide_skin.values())<=0.:raise RuntimeError('exit guide/hand clearance failed')
                rows[-1]['guide_clearances_mm']=guide_clear;rows[-1]['deformed_skin_guide_lower_mm']=guide_skin
                rows[-1]['guide_cable_min_gap_mm']=1000*min(mj.mj_geomDistance(m,d,int(g),guide,.1,None) for g in geoms)
                rows[-1]['guide_contacts']=sum(int(c.geom1==guide or c.geom2==guide) for c in d.contact)
            rows[-1]['deformed_skin_table_lower_mm']=deformed_skin_clearance
            rows[-1]['FEM_displacement_bound_mm']=displacement_bound
            rows[-1].update(wind_progress_ms=float(wind_progress),wind_gate=float(wind_gate),radius_scale=float(radius_scale),commanded_wind_angle_deg=float(np.degrees(wind_angle)),wind_jam=wind_jam,end_tension_N=float(tension),wind_finish_ms=wind_finish_ms,iteration_gate=iteration_gate)
        video.add(k,d,w[:,:6],1e6*w[:,6:],slip_mm=float(travel*1000),native_N=float(native))
        rows[-1]['hand_position_m']=center.tolist();rows[-1]['joint_qpos']=d.qpos.tolist()
        rows[-1]['actual_cable_tip_m']=d.geom_xpos[geoms[-1]].tolist()
        rows[-1]['gripped_segment_lift_mm']=float(1000*(d.geom_xpos[geoms[18 if args.scenario=='wind' else n//2],2]-mid[2]))
        exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
        for side in (0,1):lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
        rows[-1]['primary_exit_info']=exits.tolist()
        if audit:
         rows[-1]['independent_cpu']=score(pair,predecessor,w,'chain')
         samples={}
         for side,pad in enumerate(pair.pads):
          samples[f'u_{side}']=pad.q.get();samples[f'previous_{side}']=predecessor[side][0];samples[f'prior_{side}']=predecessor[side][1];samples[f'anchor_{side}']=predecessor[side][2]
          samples[f'pose_{side}']=pad.pose.get();samples[f'rule_{side}']=pad.rule.get()
          size=7+30*24+pad.rule.shape[0]*pad.rule.shape[1]
          buf=[x for x in pad.memory if x.dtype==np.float64 and x.ndim==1 and x.size==size]
          samples[f'chain_{side}']=buf[0].get()[:7+24*24]
         np.savez_compressed(dst.with_name(dst.stem+f'_audit{k+1}.npz'),dt_s=m.opt.timestep,wrench=w[:,:6],**samples)
        if os.getenv('TRACE_WORK')=='1':
         rows[-1]['binding_wall_ms']=binding_wall_ms
         if os.getenv('TACTILE_PAIRED_GCR'):
          lib.paired_linear_calls.argtypes=[P];rows[-1]['pair_linear_calls']=lib.paired_linear_calls(d._address)
         for method,size,dtype in [('initial_seed_diagnostic',4,'d'),('native_lu_stats',4,'i'),('native_search_counts',4,'i'),('graph_phase_times',8,'d'),('lagged_cholesky_counts',2,'i')]:
          stats=np.zeros((2,size),dtype);fn=getattr(lib,method);fn.argtypes=[P,ct.c_int,P]
          for j in (0,1):fn(d._address,j,stats[j].ctypes.data)
          rows[-1][method]=stats.tolist()
        if k+1==args.checkpoint:
            state,samples=pair.get_state()
            extra={}
            for i,(info,field,velocity) in enumerate(samples):
                extra[f'info_{i}']=info;extra[f'field_{i}']=field
                if velocity is not None:extra[f'velocity_{i}']=velocity
            np.savez_compressed(dst.with_suffix('.npz'),fr3_mount=fr3_mount.MODEL,state=state,frame=k+1,cmd=cmd,normal=N,travel=travel,**extra)
        previous_mocap=travel
        if k%100==0:video.save(False);save()
    result['complete']=True
    result['scene_kind']='full_seven_axis_FR3_with_native_ball_joint_capsule_chain'
    result['scenario']=args.scenario
    result['task_score']=harness(rows)
    if args.scenario=='wind':
        cpu=[c for r in rows for c in r.get('independent_cpu',[])]
        tail=[r for r in rows if r['time_s']>=rows[-1]['time_s']-.1]
        r=result['task_score']
        r.update(task='CapsuleChain pickup/wind/place; NOT the mesh backend',
          pillar_contacts_total=sum(x['pillar_contacts'] for x in rows),
          pillar_min_gap_mm=min(x['pillar_gap_mm'] for x in rows),
          finger_pillar_min_gap_mm=min(x['finger_pillar_gap_mm'] for x in rows),
          maximum_contact_arc_deg=max(x['pillar_contact_arc_deg'] for x in rows),
          released=bool(tail and all(max(x['individual_pad_load_N'])<.1 for x in tail)),
          final_table_contact=bool(tail and any(x['native_table_N']>0 for x in tail)),
          CPU_checks=len(cpu),CPU_pass=sum(x['cpu_pass'] for x in cpu))
        r['pickup_held']=bool([x for x in rows if .65<=x['time_s']<=.9] and all(min(x['individual_pad_load_N'])>=1.2 for x in rows if .65<=x['time_s']<=.9))
        r['actual_cable_lift_mm']=max(x['gripped_segment_lift_mm'] for x in rows)
        r['placed_segment_near_table']=bool(tail and all(-2.<=x['gripped_segment_lift_mm']<=10. for x in tail))
        r['passed']=bool(r['pickup_held'] and r['actual_cable_lift_mm']>=30 and r['placed_segment_near_table'] and r['hand_lift_mm']>=30 and r['pillar_contacts_total']>0 and r['pillar_min_gap_mm']>0 and r['finger_pillar_min_gap_mm']>0 and r['maximum_contact_arc_deg']>=90 and r['released'] and r['final_table_contact'] and r['CPU_checks']==r['CPU_pass']==10)
        result['backend']='CapsuleChain (non-STL)';result['native_masks']=dict(cable=[20,24],pillar=[8,4],table=[8,4],self_collision_bit=16,native_margin_mm=.2,native_solref_s=.001)
    if args.scenario=='wind':
        result['wind_jam']=wind_jam;result['wind_controller']='load-limited 2.5s rotation with wrist Rz, drag zero by .9s, placement/release; unchanged physical thresholds'
        result['wind_limits']=dict(load_N=3.4,asym_N=1.3,jam_load_N=4.2,pause_newton_gt=18,wind_duration_ms=2500,command_final_deg=175,tail_force_zero_by_ms=900,release_end_ms=None,release_schedule='wind_finish_ms +1350; scoring uses final100ms, not a fixed4.8s cutoff')
        result['task_score']['legacy_full_wind_place_pass']=bool(result['task_score']['passed'])
        r=result['task_score']
        r['bounded_rescue_pass']=bool(result['complete'] and r['pickup_held'] and r['actual_cable_lift_mm']>=30 and r['held_final_1000ms'] and r['pillar_contacts_total']>0 and r['maximum_contact_arc_deg']>0 and r['pillar_min_gap_mm']>0 and r['finger_pillar_min_gap_mm']>0 and r['CPU_checks']==r['CPU_pass']==10)
        r['task']='pickup / measured 90–120 degree winding / table placement and release; partial rescue is separately reported'
        r['full_90deg_wrap']=bool(90.<=r['maximum_contact_arc_deg']<=120.)
        r['strict_rigid_pcb_clearance']=bool(all(min(x['table_clearances_mm'].values())>0. and min(x['deformed_skin_table_lower_mm'].values())>0. for x in rows))
        r['final_contact_arc_deg']=float(rows[-1]['pillar_contact_arc_deg'])
        r['commanded_angle_deg']=float(np.degrees(wind_angle))
        r['exit_guide_enabled']=guide>=0
        r['strict_guide_clearance']=bool(guide<0 or all(min(x['guide_clearances_mm'].values())>0 and min(x['deformed_skin_guide_lower_mm'].values())>0 and x['guide_cable_min_gap_mm']>0 for x in rows))
        r['retained_wrap_90deg']=bool(r['final_contact_arc_deg']>=90.)
        r['passed']=bool(r['legacy_full_wind_place_pass'] and r['strict_rigid_pcb_clearance'] and r['full_90deg_wrap'] and r['retained_wrap_90deg'] and r['strict_guide_clearance'])
        if args.cable_material=='real_copper_pvc':
            # Require the complete last1s window to be released/on table/wrapped.
            window=[x for x in rows if x['time_s']>=rows[-1]['time_s']-1.+1e-10]
            r['released_hold_duration_s']=len(window)*m.opt.timestep if window and all(max(x['individual_pad_load_N'])<.1 for x in window) else 0.
            r['held_on_table_wrapped_1s']=bool(window and len(window)*m.opt.timestep>=1.-1e-8 and all(max(x['individual_pad_load_N'])<.1 and -2<=x['gripped_segment_lift_mm']<=10 and x['pillar_contact_arc_deg']>=90 and x['native_table_N']>0 for x in window))
            # New task sets max-angle >=90 only; report the old <=120 gate separately.
            r['previous_max_le120']=r['full_90deg_wrap']
            r['passed']=bool(r['legacy_full_wind_place_pass'] and r['strict_rigid_pcb_clearance'] and r['retained_wrap_90deg'] and r['strict_guide_clearance'] and r['finger_pillar_min_gap_mm']>15 and r['held_on_table_wrapped_1s'])

    result['action_pass']=result['task_score']['passed']
    # Tactile-only alarm is compared with independent geometric motion after the run.
    result['slip_alarm_steps']=[r['step'] for r in rows if max(abs(np.array(r['pad_Fx_N'])))>.85*.3*max(r['normal_N'],1e-6)]

except BaseException as exc:
    result['failed_wall_ms']=1000*(time.perf_counter()-t)
    result['error']=repr(exc)
    class Row(ct.Structure):
        _fields_=[(name,ct.c_double) for name in 'max_N l2_N min_J gap_mm defect du alpha'.split()]+[('backtracks',ct.c_int)]
    class Log(ct.Structure):
        _fields_=[(name,ct.c_int) for name in 'status nit factors syncs'.split()]+[('iterations',Row*96)]
    result['failed_traces']=[]
    for side in (0,1):
        counters=(ct.c_int*8)();log=Log();lib.failure_trace.argtypes=[P,ct.c_int,ct.POINTER(Log),ct.POINTER(ct.c_int)]
        lib.failure_trace(d._address,side,ct.byref(log),counters)
        result['failed_traces'].append(dict(status=log.status,trace=[{name:(getattr(v,name) if np.isfinite(getattr(v,name)) else None) for name,_ in Row._fields_} for v in log.iterations[:log.nit]]))
finally:
    result['dispatch_wall_ms']=1000*(time.monotonic()-start)
    watchdog.disarm();signal.alarm(0);video.save(result['complete']);save();pair.close()
print(dst,len(rows),result.get('error','complete'),flush=True)
if not result['complete'] or not result.get('action_pass',False):raise SystemExit(2)
