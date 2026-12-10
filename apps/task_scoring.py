"""Independent terminal task criteria. Truth is consumed only here, not by controllers."""
import numpy as np
VERSION='waveE_strict_v2'
def insertion(corners,hole_center,half_opening,top_z,tilt_deg,forces,depth_mm=5.):
 corners=np.asarray(corners);center=corners.mean(0);xy=np.max(np.abs(corners[:,:2]-hole_center[:2]),axis=0)
 depth=(top_z-corners[:,2].max())*1000
 held=bool(np.min(np.abs(np.asarray(forces)[:,2]))>=1.)
 ok=bool((xy<=np.asarray(half_opening)+1e-9).all() and tilt_deg<=1. and depth>=depth_mm and held)
 return dict(passed=ok,depth_mm=float(depth),tip_xy_error_mm=(1000*(center[:2]-hole_center[:2])).tolist(),tilt_deg=float(tilt_deg),projected_tip_half_extent_mm=(1000*np.ptp(corners[:,:2],axis=0)/2).tolist(),held=held)
def harness(rows):
 dt=rows[-1].get('dt_s',.001) if rows else .001
 tail=rows[-min(round(1./dt),len(rows)):]
 held=bool(tail and all(min(r['individual_pad_load_N'])>=1.2 and r['min_d_mm']<.005 for r in tail))
 lift=max((r['hand_position_m'][2]-rows[0]['hand_position_m'][2] for r in rows),default=0)*1000
 return dict(passed=bool(len(tail)*dt>=1.-1e-9 and held and lift>=30),held_final_1000ms=held,holding_window_s=len(tail)*dt,hand_lift_mm=float(lift))
def grip(rows,complete,kind,first_hold=850):
 if not rows:return dict(passed=False,reason='no completed step')
 if kind.startswith('hold'):
  dt=rows[0].get('dt_s',.001);tail=rows[round(first_hold*.001/dt):]
  if not tail:return dict(passed=False,reason='No full holding window',slip_mm=None,airborne_hold_steps=0,held=False)
  delta=max((abs(r['relative_mm'][2]-tail[0]['relative_mm'][2]) for r in tail),default=float('inf'))
  held=bool(len(tail)*dt>=2.-1e-9 and all(r['native_table_N']==0 and r['payload_motion_mm'][2]>0 and min(abs(np.array(r['wrench'])[:,2]))>.1 for r in tail))
  return dict(passed=bool(complete and held and delta<1),slip_mm=float(delta),airborne_hold_steps=len(tail),held=held)
 if kind.startswith('pull'):
  dt=rows[0].get('dt_s',.001);tail=rows[round(.850/dt):]
  if not tail:return dict(passed=False,reason='No loaded window',downward_slip_mm=None,held_final=False)
  delta=max((tail[0]['relative_mm'][2]-r['relative_mm'][2] for r in tail),default=float('inf'))
  held=bool(tail and min(abs(np.array(tail[-1]['wrench'])[:,2]))>=1.)
  return dict(passed=bool(complete and held and delta<2 and not any(r['relative_mm'][2]<-25 for r in tail)),downward_slip_mm=float(delta),held_final=held)
 if kind=='sphere':
  impulse=sum(abs(r['applied_N'][0]) for r in rows)*.001
  moved=max((np.linalg.norm(np.array(r['relative_mm'])-np.array(rows[min(390,len(rows)-1)]['relative_mm'])) for r in rows[min(390,len(rows)-1):]),default=0.)
  held=bool(min(abs(np.array(rows[-1]['wrench'])[:,2]))>.1)
  return dict(passed=bool(complete and impulse>=.01-1e-12 and held and not any(r['relative_mm'][2]<-25 for r in rows)),impulse_Ns=float(impulse),relative_motion_mm=float(moved),held_final=held)
 if kind=='cylinder':
  distance=rows[-1]['payload_motion_mm'][0]
  airborne=sum(r['native_table_N']==0 and r['payload_motion_mm'][2]>0 for r in rows)*.001
  moved=max((np.linalg.norm(np.array(r['relative_mm'])-np.array(rows[min(390,len(rows)-1)]['relative_mm'])) for r in rows[min(390,len(rows)-1):]),default=0.)
  return dict(passed=bool(complete and distance>=50 and airborne>=.3 and moved<1),distance_mm=float(distance),airborne_s=float(airborne),relative_motion_mm=float(moved))
 return dict(passed=False,reason='No explicit task criterion')
