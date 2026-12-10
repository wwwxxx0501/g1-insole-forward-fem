from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK JP';plt.rcParams['axes.unicode_minus']=False
ROOT=Path(__file__).resolve().parents[2];b=ROOT/'deliverables/final_release/waveE_four_closure_20261209';old=ROOT/'deliverables/final_release/waveE_fix_20261209'
pairs=[('旧 1 ms',old/'results/captured/harness_24_dual1.json'),('新 0.5 ms',b/'results/harness_dt05/harness_24_dual1.json')]
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
for j,(label,p) in enumerate(pairs):
 d=json.loads(p.read_text());r=d['rows'];t=(np.arange(len(r))+1)*d['dt_s']*1000;f=np.array([x['individual_pad_load_N'] for x in r])
 ax[j].plot(t,f[:,0],label='左指');ax[j].plot(t,f[:,1],'--',label='右指');ax[j].set_xlim(70,150);ax[j].set_ylabel('夹力 (N)');ax[j].set_title(label);ax[j].legend();ax[j].grid(alpha=.2)
ax[-1].set_xlabel('物理时间 (ms)');fig.tight_layout();fig.savefig(b/'harness_timestep.png',dpi=180);plt.close(fig)
pulls=[('原控制器',old/'results/validated/pull_adaptive_2700_10N.json'),('提前触觉预夹 50 N',b/'results/pull_anticipatory_10_adaptive/pull_adaptive_2700_10N.json'),('提前触觉预夹 65 N',b/'results/pull_10_preload65/pull_adaptive_2700_10N.json')]
fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True);summary=[]
for label,p in pulls:
 d=json.loads(p.read_text());r=d['rows'];t=(np.arange(len(r))+1)*d['dt'];force=np.mean(abs(np.array([x['wrench'] for x in r])[:,:,2]),axis=1);rel=np.array([x['relative_mm'][2] for x in r]);slip=rel[850]-rel
 ax[0].plot(t,force,label=label);ax[1].plot(t,slip,label=label)
 summary.append(dict(label=label,slip_mm=d['task_score']['downward_slip_mm'],peak_normal_N=d['max_actual_clamp_N'],complete=d['complete'],action_pass=d['action_pass'],source=str(p)))
ax[1].axhline(2.,ls='--',color='black',label='2 mm 动作门');ax[0].set_ylabel('每指平均夹力 (N)');ax[1].set_ylabel('相对下滑 (mm)');ax[1].set_xlabel('物理时间 (s)')
for a in ax:a.legend();a.grid(alpha=.2)
fig.tight_layout();fig.savefig(b/'pull10_preload.png',dpi=180);plt.close(fig)
(b/'results/pull10_control_comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
