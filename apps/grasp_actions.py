"""Post-grasp world-Z yaw, placement and release. Distances mm, times ms."""
import numpy as np


def validate_motion(spec, path, duration):
    if not isinstance(spec, dict):
        raise ValueError("Invalid motion")
    angles = np.asarray(spec.get("yaw_deg"), dtype=float)
    end = spec.get("end")
    if end not in ("hold", "release") or angles.shape != (len(path),) or not np.isfinite(angles).all():
        raise ValueError("Choose hold or release and one yaw per waypoint")
    if angles[0] != 0 or np.max(abs(angles)) > 120 or np.any(abs(np.diff(angles)) > .12*np.diff(path[:, 0])):
        raise ValueError("Start at zero yaw. Limit yaw to ±120 degrees and 120 deg/s")
    if path[:, 3].max() < 5 or path[1, 3] <= 0:
        raise ValueError("Start by lifting and reach at least 5 mm")
    if end == "release":
        if path[-1, 3] != 0 or path[-1, 0] + 500 > duration:
            raise ValueError("Return to Z=0 and allow 500 ms for release")
    elif path[-1, 3] < 5 or path[-1, 0] + 200 > duration:
        raise ValueError("Hold at least 5 mm above the table for 200 ms")
    return dict(yaw_deg=angles.tolist(), end=end)


def yaw_of(quat_wxyz):
    w,x,y,z = quat_wxyz
    return float(np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))


def score_motion(rows, path, spec, complete):
    """Check the free payload, not the commanded jaw pose. Retain legacy score separately."""
    release = spec["end"] == "release"
    out = dict(task=spec["end"], passed=False, lifted=False, held=False, released=False,
               holding_window_s=0., relative_slip_mm=None)
    if not rows:
        return out
    dt = rows[0]["dt_s"]
    time = np.array([r["frame"]*dt*1000 for r in rows])
    pose = np.array([r["payload_motion_mm"] for r in rows])
    angles = np.array([yaw_of(r["payload_quat_wxyz"]) for r in rows])
    target = np.array([r["target_mm"] for r in rows])
    yaw = np.array([r["target_yaw_deg"] for r in rows])
    error = np.linalg.norm(pose-target, axis=1)
    angle_error = abs((angles-yaw+180)%360-180)
    # A toppled object can still have the requested yaw. Check the shortest
    # rotation between the complete payload quaternion and the yaw target.
    q = np.array([r["payload_quat_wxyz"] for r in rows])
    half = np.radians(yaw)/2
    dot = q[:,0]*np.cos(half)+q[:,3]*np.sin(half)
    orientation = np.degrees(2*np.arccos(np.clip(abs(dot),0,1)))
    normal = np.abs(np.array([r["wrench"] for r in rows])[:,:,2])
    table = np.array([r["native_table_N"] for r in rows])
    # Allow a closing transient and exclude approach to the support surface.
    carry = (target[:,2] >= 4) & (time >= path[0,0]+20)
    stable = time >= time[-1]-99
    lift = bool(pose[:,2].max() >= path[:,3].max()-2)
    held = bool(carry.any() and (normal[carry]>.1).all() and (table[carry]==0).all())
    opened = [i for i,r in enumerate(rows) if r['opening']]
    released = bool(release and opened and opened[0]>0 and table[opened[0]-1]>0 and (table[stable]>0).all() and (normal[stable]<.05).all())
    slip = np.array([r["relative_mm"][2] for r in rows])[carry]
    drift = float(np.ptp(slip)) if len(slip) else None
    tracked = bool(carry.any() and error.max()<=6 and orientation.max()<=8
                   and error[stable].max()<=2 and orientation[stable].max()<=3)
    settled = bool(np.linalg.norm(pose[stable]-pose[-1],axis=1).max()<.5)
    passed = bool(complete and held and lift and tracked and settled and drift is not None and drift<1
                  and (released if release else (normal[stable]>.1).all()))
    out.update(opening_ms=float(time[opened[0]]) if opened else None,
               max_tracking_error_mm=float(error.max()),max_tracking_error_deg=float(orientation.max()),
               passed=passed, lifted=lift, held=held, released=released,
               holding_window_s=float(carry.sum()*dt), relative_slip_mm=drift,
               settled=settled, tracked=tracked, final_error_mm=float(error[-1]),
               final_yaw_deg=float(angles[-1]), final_yaw_error_deg=float(angle_error[-1]),
               final_mm=pose[-1].tolist(), peak_height_mm=float(pose[:,2].max()))
    return out


def grip_centers(pair, data, sites, body, wrench, frame):
    """Read once at the lift boundary. Coordinates in the transformed STL frame."""
    centers=[]
    for i,(pad,site) in enumerate(zip(pair.pads,sites)):
        with pad.stream:
            local=pad.X[pad.surface_vertex_ids]+pad.q[pad.surface_index_gpu].get()
            force=pad.surface_primitive_force_buffer.get()
        closure=float(np.linalg.norm(force.sum(axis=(0,1))-wrench[i,:3]))
        # Project compressive nodal forces onto the nominal pad normal.
        weights=np.maximum(0.,-force[:,:,2])
        weight=float(weights.sum())
        if not np.isfinite(closure) or closure>1.e-7 or weight<.1:
            return dict(frame=frame,valid=False)
        point=np.einsum('ij,ijk->k',weights,local[pad.surface_triangles])/weight
        A=data.site_xmat[site].reshape(3,3)
        world=A@(point-[0,0,7.4])+1000*(data.site_xpos[site]-data.xpos[body])
        obj=data.xmat[body].reshape(3,3).T@world
        centers.append(dict(pad=i,object_mm=obj.tolist(),projected_load_N=weight,closure_N=closure))
    return dict(frame=frame,valid=True,centers=centers)
