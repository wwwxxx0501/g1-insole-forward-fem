"""Free-base MuJoCo G1 walking with the Unitree RL Lab velocity policy and both insole sensors."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

sys.path.append(str(Path(__file__).resolve().parents[2]))
from hall_export import hall_channels


def make_scene(plugin, host, run, mode, rate, solver, support_time, basis_spacing, zeta, support_only=False, native_friction=None, proxy_file=None, config_file=None, volume=None, audit=False):
    from prepare import prepare
    from mount import mounting

    source=(config_file or plugin/"settings.json").resolve()
    cfg=json.loads(source.read_text())
    if cfg["contact"].get("proxy_file"):
        cfg["contact"]["proxy_file"]=str((source.parent/cfg["contact"]["proxy_file"]).resolve())
    if cfg["hall"]["layout"]!="pcb":
        cfg["hall"]["layout"]=str((source.parent/cfg["hall"]["layout"]).resolve())
    if zeta is not None:
        cfg["contact"]["damping_ratio"] = zeta
    if proxy_file is not None:
        cfg["contact"]["proxy_file"]=str(proxy_file.resolve())
    cfg["contact"]["model"] = "proxy" if mode == "proxy" else "fem"
    cfg["mesh"]["solver"] = solver
    cfg["contact"]["fem_solver"] = solver
    cfg["mesh"]["basis_spacing_mm"] = basis_spacing
    cfg["contact"]["feedback"] = mode == "coupled" or (mode == "proxy" and not audit)
    # In audited proxy runs prepare must enable feedback from contact.model alone.
    cfg["contact"]["mechanics_Hz"] = 0 if mode in ("coupled","proxy") else rate
    cfg["hall"]["rate_Hz"] = 0.01 if support_only else rate
    (run / "settings.json").write_text(json.dumps(cfg, indent=2))
    prepare(run / "settings.json", run, volume)
    scene = host.with_name(f"walk_{run.name}.xml")
    mounts = json.loads(Path(__file__).with_name("g1_mounts.json").read_text())
    if audit:
        for mount in mounts:
            mount["outputs"].append("displacement")
    if mode in ("coupled", "proxy"):
        for mount in mounts:
            mount["outputs"].append("halldiagnostics")
    mounting(host, run, scene, mounts, add_ground=True, lift=.08)
    root = ET.parse(scene).getroot()
    # Native one-way dynamics uses the outer sole mesh at the actual sensing surface.
    # The coupled run instead receives both support wrenches directly from the plugin.
    if mode not in ("coupled","proxy"):
        for side in ("left", "right"):
            body = root.find(f".//body[@name='{side}_ankle_roll_link']")
            for g in body.findall("geom"):
                if g.get("class") == "foot":
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
                if g.get("mesh") == "insole_display":
                    g.set("contype", "1")
                    g.set("conaffinity", "1")
                    g.set("name", side + "_native_sole")
                    g.set("priority", "1")
                    if native_friction is not None:
                        g.set("friction",str(native_friction))
                    g.set("solref", f"{support_time} 1")
    if mode == "pilot":
        for tag in ("extension", "sensor"):
            for parent in root.findall(tag):
                for child in list(parent):
                    if child.tag == "plugin":
                        parent.remove(child)
    if os.environ.get('G1_MOTION_CASE') in ('dance_102','gangnam_style'):
        spec=ET.parse(Path(os.environ['G1_EXTERNAL_ASSETS']) / 'official_g1_29dof.xml').find('actuator')
        old=root.find('actuator')
        if [a.get('joint') for a in old] != [a.get('joint') for a in spec]:
            raise ValueError('official G1 motor joint order differs from project model')
        root.remove(old)
        root.append(spec)
    ET.ElementTree(root).write(scene)
    return scene


def run(args):
    if args.solver is None:
        args.solver = "grid_nonlinear" if args.mode in ("coupled","proxy") else "full"
    base = args.base.resolve()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    plugin = base if (base / "libinsole.so").is_file() else base / "plugin"
    host = dest / "host" / "g1.xml"
    scene = make_scene(plugin, host, dest, args.mode, args.rate, args.solver, args.support_time, args.basis_spacing, args.zeta, args.support_only,args.native_friction,args.proxy_file,args.config,args.volume,args.audit)
    from provenance import record as record_provenance
    record_provenance(dest,args.volume,dest/"settings.json",plugin/"libinsole.so")
    mj.mj_loadPluginLibrary(str(plugin / "libinsole.so"))
    m = mj.MjModel.from_xml_path(str(scene))
    m.opt.timestep = args.dt
    d = mj.MjData(m)
    import os
    case=os.environ.get('G1_MOTION_CASE')
    dance=None
    deploy = yaml.safe_load((args.policy_dir / "deploy.yaml").read_text())
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    policy = ort.InferenceSession(str(args.policy_dir / "policy.onnx"), opt, providers=["CPUExecutionProvider"])
    if case in ('dance_102','gangnam_style'):
        from mimic import Dance
        dance=Dance(Path(os.environ['G1_EXTERNAL_ASSETS']) / 'motions',case,opt)
        deploy=dance.cfg
        (dest/'command.json').write_text(json.dumps(dance.identity,indent=2))
    order = np.array(deploy["joint_ids_map"])
    assert m.nu == len(order) == 29
    idx = m.actuator_trnid[:, 0]
    qa, va = m.jnt_qposadr[idx], m.jnt_dofadr[idx]
    # JointPositionAction and observations are in Isaac Lab ordering. G1's MJCF
    # actuators are in the Unitree SDK order. Keep the published gain ordering.
    kp, kd = np.array(deploy["stiffness"]), np.array(deploy["damping"])
    if dance is None:
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_biasprm[:, 2] = -kd
    nominal = np.array(deploy["default_joint_pos"])
    d.qpos[qa[order]] = nominal
    target_sdk=np.zeros(29)
    target_sdk[order]=nominal
    if dance is None: d.ctrl[order]=nominal
    mj.mj_forward(m, d)
    with np.load(dest / "coordinates.npz") as c:
        top = c["nodes_mm"][c["top_node_ids"]]
        areas = c["area_mm2"]
    feet = ["left_insole", "right_insole"]
    with np.load(args.volume) as volume:
        node_count = len(volume["nodes"])
        film_nodes = np.unique(volume["cells"][volume["material"] > 0])
    observer_displacement = []
    for foot in feet:
        sensor_id = m.sensor(foot + "_hall").id
        plugin_id = m.sensor_plugin[sensor_id]
        state_size = int(m.plugin_statenum[plugin_id])
        assert state_size % 2 == 0 and state_size // 2 >= 3 * node_count
        offset = m.plugin_stateadr[plugin_id] + state_size // 2
        observer_displacement.append(d.plugin_state[offset:offset + 3 * node_count].reshape(node_count, 3))
    film_samples = []
    sites = [m.site(f+"_pcb").id for f in feet]
    def rest_gap():
        return np.stack([top @ d.site_xmat[s].reshape(3,3)[2] + 1000*d.site_xpos[s,2] for s in sites])
    # The sole starts 1 mm above the floor. Only this initial state is set.
    d.qpos[2] += (.001 - .001*rest_gap().min())
    mj.mj_forward(m,d)
    last = np.zeros(29)
    histories = [deque(maxlen=5) for _ in range(6)]
    policy_stride = round(deploy["step_dt"]/args.dt)
    stride = round(1/(args.rate*args.dt))
    assert abs(stride*args.dt*args.rate-1)<1e-8
    foot_ids = [m.body(s+"_ankle_roll_link").id for s in ("left","right")]
    hall_mode, hall_key, hall_ids = hall_channels(dest)
    hall_count = len(hall_ids)
    fields = {k:[] for k in ("time_s","root_qpos","foot_xyz_m","native_vertical_N","support_vertical_N",
                             hall_key,"pressure_MPa","wrench_PCB","diagnostics","hall_diagnostics","min_rest_gap_mm")}
    steps = round(args.duration / args.dt)
    if args.record_replay:
        replay_qpos = np.empty((steps, m.nq))
        replay_qvel = np.empty((steps, m.nv))
        replay_pos = np.empty((steps, 2, 3))
        replay_rot = np.empty((steps, 2, 3, 3))
    timings = []
    first_failure = None
    nonconverged = np.zeros(2)
    min_j = 1.
    diag_sensors = [d.sensor(f+"_diagnostics") for f in feet] if args.mode in ("coupled","proxy") else []
    if args.audit:
        dims = json.loads((dest / "metadata.json").read_text())["sizes"]
        sensor_dims = dict(hall=3*dims[2], gap=dims[1], pressure=dims[1], wrench=6,
                           diagnostics=6, displacement=3*dims[0])
        buffers = {key:[d.sensor(f+"_"+key).data for f in feet] for key in sensor_dims}
        for key, views in buffers.items():
            assert all(view.shape == (sensor_dims[key],) for view in views), key
        counts = np.zeros(steps,dtype=int)
        step_diag = np.zeros((steps,2,4))  # support minJ/failures and Hall minJ/failures
        hall_diag = [d.sensor(f+"_halldiagnostics").data for f in feet] if diag_sensors else buffers["diagnostics"]
        max_hall = max_wrench = 0.0
        def audit_dump(n):
            nonlocal min_j
            jj=step_diag[:n,:,[0,2]]
            min_j=float(jj.min())
            record=dict(steps=n, time_s=n*args.dt, sensor_dims=sensor_dims,
                        native_ncon_min=int(counts[:n].min()),native_ncon_max=int(counts[:n].max()),
                        max_hall_uT=max_hall,max_force_N=max_wrench,min_J=min_j,
                        support_failures=step_diag[n-1,:,1].tolist(),hall_failures=step_diag[n-1,:,3].tolist(),
                        finite=True)
            (dest/"audit.json").write_text(json.dumps(record,indent=2))
            return record
    def progress(t):
        rec = dict(time_s=t, first_failed_frame_s=first_failure, failed_foot_frames=nonconverged.tolist(),
                   min_J=min_j, median_step_ms=1000*float(np.median(timings)) if timings else None)
        (dest/"stability.json").write_text(json.dumps(rec, indent=2))
    import csv
    from pressure_stats import area_quantiles
    stream = (dest / 'per_step.csv').open('w', buffering=1)
    writer = csv.writer(stream)
    observables = ('Fz_N','contacts','gap_min_mm','pmax_MPa','pint_N',
                   'support_minJ','support_failures','support_residual_N',
                   'hall_minJ','hall_failures','hall_peak_uT','active_area_mm2','mean_active_kPa',
                   'p95_active_kPa','p99_active_kPa','p95_whole_kPa','p99_whole_kPa')
    writer.writerow(['t_s', 'root_z_m','native_ncon','step_wall_s'] +
                    [f'{side}_{q}' for side in ('left','right') for q in observables])
    # A crash preserves each completed pre-integration pose. Ignore unwritten rows beyond len(per_step.csv)-1.
    if args.record_replay:
        replay_qpos=np.lib.format.open_memmap(dest/'qpos.npy',mode='w+',dtype=np.float64,shape=replay_qpos.shape)
        replay_qvel=np.lib.format.open_memmap(dest/'qvel.npy',mode='w+',dtype=np.float64,shape=replay_qvel.shape)
    import os
    save_checkpoints = bool(os.environ.get("G1_DIAGNOSTIC_CHECKPOINTS"))
    case=os.environ.get("G1_MOTION_CASE")
    command_rows=None
    if case and dance is None:
        definitions=json.loads(Path(__file__).with_name("holdout_cases.json").read_text())
        command_rows=np.asarray(definitions[case],dtype=float)
        bounds=deploy["commands"]["base_velocity"]["ranges"]
        for j,key in enumerate(["lin_vel_x","lin_vel_y","ang_vel_z"]):
            if np.any(command_rows[:,j+1] < bounds[key][0]) or np.any(command_rows[:,j+1] > bounds[key][1]):
                raise ValueError(f"out-of-range G1 command {key}")
        (dest/"command.json").write_text(json.dumps({"case":case,"knots":definitions[case]}))
    interval = round(1. / (args.dt * args.rate))
    n_obs = len(range(0, steps, interval))
    w_history = np.lib.format.open_memmap(dest/'world_wrench.npy',mode='w+',dtype='float64',shape=(steps,2,6))
    h_history = np.lib.format.open_memmap(dest/'hall_uT.npy',mode='w+',dtype='float64',shape=(n_obs, len(feet), hall_count, 3))
    f_history = np.lib.format.open_memmap(dest/'film_mm.npy',mode='w+',dtype='float64',shape=(n_obs,2,len(film_nodes),3))
    prescribed=None
    if args.replay_motion:
        pres=np.load(args.replay_motion)
        times=pres['time_s']
        np.testing.assert_allclose(times,np.arange(steps)*args.dt,rtol=0,atol=1.e-9)
        prescribed=(pres['qpos'],pres['qvel'])
        if prescribed[0].shape!=(steps,m.nq) or prescribed[1].shape!=(steps,m.nv):
            raise ValueError('pose replay shape mismatch')
    start=time.perf_counter()
    for k in range(steps):
        t=k*args.dt
        if prescribed is not None:
            d.qpos[:]=prescribed[0][k]
            d.qvel[:]=prescribed[1][k]
        if dance is not None and k%policy_stride==0:
            target_sdk[order]=dance.target(t,d.qpos[3:7],d.qpos[qa],d.qvel[va],d.qvel[3:6])
        elif k%policy_stride==0:
            # Positions and velocities are the current generalized state; compute gravity from its quaternion.
            R=np.empty(9)
            mj.mju_quat2Mat(R, d.qpos[3:7])
            vcmd=args.speed*min(1,max(0,(t-.25)/.5))
            command=np.array([vcmd,0,0]) if command_rows is None else np.array([np.interp(t,command_rows[:,0],command_rows[:,j]) for j in (1,2,3)])
            terms=[.2*d.qvel[3:6],-R.reshape(3,3)[2],command,
                   d.qpos[qa[order]]-nominal,.05*d.qvel[va[order]],last]
            for hist,v in zip(histories,terms):
                if not hist: hist.extend([v.copy()]*4)
                hist.append(v.copy())
            observation=np.concatenate([np.concatenate(h) for h in histories]).astype(np.float32)[None]
            last=policy.run(None,{"obs":observation})[0].reshape(-1)
            d.ctrl[order]=nominal+np.asarray(deploy["actions"]["JointPositionAction"]["scale"])*last
        if dance is not None:
            d.ctrl[:]=kp*(target_sdk-d.qpos[qa])-kd*d.qvel[va]
        if args.record_replay:
            replay_qpos[k] = d.qpos
            replay_qvel[k] = d.qvel
        if k in (600,900,1180) and save_checkpoints:
            np.savez_compressed(dest/f"checkpoint_{k:04d}.npz", time_s=t, qpos=d.qpos,
                                qvel=d.qvel,ctrl=d.ctrl,plugin_state=d.plugin_state,
                                qacc_warmstart=d.qacc_warmstart)
        root_q=d.qpos[:7].copy()
        try:
            before = time.perf_counter()
            mj.mj_step(m,d)
            timings.append(time.perf_counter()-before)
        except Exception as e:
            print("simulation failure",k,t,root_q.tolist(),str(e),flush=True)
            raise
        row = [t,root_q[2],d.ncon,timings[-1]]
        for f, site in zip(feet, sites):
            w=d.sensor(f+'_wrench').data
            H=d.sensor(f+'_hall').data.reshape(-1,3)
            support=d.sensor(f+'_diagnostics').data
            hall=d.sensor(f+'_halldiagnostics').data
            p=d.sensor(f+'_pressure').data
            active = p > 0.0
            area = areas[active].sum()
            hot = area_quantiles(1000*p[active],areas[active]) if area>0 else ('','')
            whole = area_quantiles(1000*p,areas)
            row.extend((d.site_xmat[site].reshape(3,3)[2] @ w[:3], int(support[3]),
                        d.sensor(f+'_gap').data.min(),p.max(),p @ areas,
                        support[2],support[4],support[0],hall[2],hall[4],
                        np.linalg.norm(H,axis=1).max(),area,1000*(p@areas)/area if area>0 else '',*hot,*whole))
        for i, (foot, site) in enumerate(zip(feet, sites)):
            w = d.sensor(foot+'_wrench').data.reshape(2,3)
            w_history[k,i] = (w @ d.site_xmat[site].reshape(3,3).T).ravel()
            if k % interval == 0:
                h_history[k//interval,i] = d.sensor(foot+'_hall').data.reshape(hall_count, 3)
                f_history[k//interval,i] = observer_displacement[i][film_nodes]
        writer.writerow(row)
        if args.audit:
            counts[k]=d.ncon
            for key,views in buffers.items():
                if any(not np.isfinite(v).all() for v in views):
                    raise RuntimeError(f"nonfinite {key} at {t}")
            for i in range(2):
                step_diag[k,i]=[*buffers["diagnostics"][i][[2,4]],*hall_diag[i][[2,4]]]
            if not np.isfinite(step_diag[k]).all():
                raise RuntimeError(f"nonfinite diagnostics at {t}")
            max_hall=max(max_hall,*(abs(v).max() for v in buffers["hall"]))
            max_wrench=max(max_wrench,*(abs(v[:3]).max() for v in buffers["wrench"]))
            if k%20==0 or (step_diag[k,:,1::2]>0).any():
                audit_dump(k+1)
            if args.trial_seconds is not None and k+1 == round(args.trial_seconds/args.dt):
                trial = audit_dump(k+1)
                trial["status"] = "passed" if trial["min_J"]>0 and max(trial["support_failures"]+trial["hall_failures"])==0 and trial["max_force_N"]>0 and trial["max_hall_uT"]>0 else "failed"
                (dest/"trial.json").write_text(json.dumps(trial,indent=2))
                if trial["status"] != "passed":
                    raise RuntimeError("stability trial failed at the checkpoint")
            if args.stop_on_failure and ((step_diag[k,:,1::2]>0).any() or (step_diag[k,:,::2]<=0).any()):
                raise RuntimeError(f"FEM diagnostic failed at {t}: {step_diag[k].tolist()}")
        if diag_sensors and len(diag_sensors[0].data)>=6:
            count=np.array([v.data[4] for v in diag_sensors])
            if np.any(count>nonconverged) and first_failure is None:
                first_failure=t
            nonconverged=count
            min_j=min(min_j,*[float(v.data[2]) for v in diag_sensors])
            if k % 50 == 0 or first_failure == t:
                progress(t+args.dt)
            if args.stop_on_failure and first_failure is not None:
                raise RuntimeError(f"nonconverged foot at {first_failure} s")
        if args.record_replay:
            replay_pos[k] = d.site_xpos[sites]
            replay_rot[k] = d.site_xmat[sites].reshape(2, 3, 3)
        if k%stride==0:
            # mj_step's position-stage sensors and constraint forces correspond to the pre-integration state.
            fields["time_s"].append(t)
            film_samples.append(np.stack([field[film_nodes] for field in observer_displacement]))
            fields["root_qpos"].append(root_q)
            fields["foot_xyz_m"].append(d.site_xpos[sites].copy())
            fields["min_rest_gap_mm"].append(rest_gap().min(axis=1))
            native=np.zeros(2)
            for c in range(d.ncon):
                contact=d.contact[c]
                if m.geom("ground").id not in contact.geom: continue
                wrench=np.empty(6);mj.mj_contactForce(m,d,c,wrench)
                vec=contact.frame.reshape(3,3).T@wrench[:3]
                for foot,body in enumerate(foot_ids):
                    b=m.geom_bodyid[contact.geom]
                    if body in b: native[foot]+=vec[2]*(1 if b[1]==body else -1)
            fields["native_vertical_N"].append(native)
            if args.mode!="pilot":
                for key,short in ((hall_key,"hall"),("pressure_MPa","pressure"),("wrench_PCB","wrench"),("diagnostics","diagnostics")):
                    a=np.stack([d.sensor(f+"_"+short).data.copy() for f in feet])
                    fields[key].append(a.reshape(len(feet), hall_count, 3) if short=="hall" else a)
                if args.mode in ("coupled","proxy"):
                    fields["hall_diagnostics"].append(np.stack([
                        d.sensor(f+"_halldiagnostics").data.copy() for f in feet]))
                w=fields["wrench_PCB"][-1]
                fields["support_vertical_N"].append(np.array([
                    d.site_xmat[site].reshape(3,3)[2] @ wrench[:3] for site,wrench in zip(sites,w)]))
            if k%(round(1/args.dt))==0: print(f"t={t:.1f} xy={root_q[:2]} z={root_q[2]:.3f} native={native.round()} gap={fields['min_rest_gap_mm'][-1].round(2)}", flush=True)
            if root_q[2]<.5: raise RuntimeError("G1 fell")
    loop_wall = time.perf_counter() - start
    if diag_sensors: progress(steps*args.dt)
    if args.audit:
        audit=audit_dump(steps)
        ms=np.asarray(timings)*1000
        stab=dict(audit,dt_s=args.dt,step_minJ=step_diag[:,:,0].tolist(),hall_step_minJ=step_diag[:,:,2].tolist(),
                  failed_foot_frames=step_diag[:,:,1].astype(int).tolist(),hall_failed_foot_frames=step_diag[:,:,3].astype(int).tolist(),
                  step_ms=ms.tolist(),step_ms_percentiles=dict(zip(["p50","p90","p99","max"],np.percentile(ms,[50,90,99,100]))))
        (dest/"stability.json").write_text(json.dumps(stab))
    np.savez_compressed(dest/"walk.npz",**{k:np.asarray(v) for k,v in fields.items() if len(v)},hall_output=hall_mode,hall_ids=np.asarray(hall_ids),area_mm2=areas, film_node=film_nodes, film_mm=film_samples)
    if args.record_replay:
        np.savez_compressed(dest / "replay.npz", time_s=np.arange(steps)*args.dt,
                            qpos=replay_qpos, qvel=replay_qvel, pcb_xyz_m=replay_pos,
                            pcb_rotation_world=replay_rot)
    runtime = time.perf_counter() - start
    record = dict(mode=args.mode, hall_output=hall_mode, hall_chips_per_foot=hall_count, duration_s=args.duration, timestep_s=args.dt,
                  trajectory_kind="matched_motion" if prescribed is not None else "free_closed_loop",
                  support_only=args.support_only, hall_Hz=.01 if args.support_only else args.rate,
                  native_sliding_friction_override=args.native_friction,policy_Hz=1/deploy["step_dt"], sensor_Hz=args.rate,
                  commanded_speed_m_s=args.speed if command_rows is None and dance is None else None, motion_case=case, native_solref_s=args.support_time,
                  simulator_version=mj.__version__, onnxruntime_version=ort.__version__,
                  elapsed_wall_s=runtime, loop_wall_s=loop_wall, loop_steps_per_s=steps/loop_wall, final_base_xyz_m=d.qpos[:3].tolist())
    (dest/"run.json").write_text(json.dumps(record, indent=2))
    print("elapsed",runtime,"final",d.qpos[:3], flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--replay-motion",type=Path,help="use an entire pre-step pose/velocity trajectory, advancing this solver’s own contact histories")
    p.add_argument("--support-only", action="store_true",help="benchmark support with only an initial unloaded Hall sample")
    p.add_argument("--record-replay", action="store_true",
                   help="record full pre-integration state and both PCB poses at each physics step")
    p.add_argument("--base",type=Path,default=Path(".."))
    p.add_argument("--policy-dir",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["pilot","observer","coupled","proxy"],default="observer")
    p.add_argument("--duration",type=float,default=6)
    p.add_argument("--dt",type=float,default=.001)
    p.add_argument("--rate",type=int,default=50)
    p.add_argument("--basis-spacing",type=float,default=20)
    p.add_argument("--config",type=Path,help="starting sensor and material settings")
    p.add_argument("--proxy-file",type=Path,help="fitted mechanical proxy for this run")
    p.add_argument("--native-friction",type=float,help="optional rigid-only friction control experiment")
    p.add_argument("--support-time",type=float,default=.006,help="native mesh/ground contact time constant in seconds")
    p.add_argument("--zeta",type=float,help="override contact damping ratio")
    p.add_argument("--stop-on-failure",action="store_true",help="diagnostic short run only")
    p.add_argument("--speed",type=float,default=.35)
    p.add_argument("--solver",choices=["full","grid_nonlinear","grid_linear"])
    p.add_argument("--volume",type=Path,help="exact archived mechanical mesh used for this material fit")
    p.add_argument("--audit",action="store_true",help="inspect all six sensors and record every physics-step diagnostic")
    p.add_argument("--trial-seconds",type=float,help="gate continuation of the same uninterrupted walk at this time")
    run(p.parse_args())
