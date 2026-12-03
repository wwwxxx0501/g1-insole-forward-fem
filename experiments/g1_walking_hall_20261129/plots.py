"""Plot a bilateral G1 walk from raw, simultaneous insole outputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm

sys.path.append(str(Path(__file__).resolve().parents[2] / "deploy/mujoco_insole"))
from hall_export import read_walk_hall

plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
sides = ["左脚", "右脚"]
colors = ["#176c9e", "#b24b20"]


def complete_stances(force, t):
    # Reject startup standing and one-frame contact flicker. Each boundary is sampled.
    active = force > 10
    changes = np.diff(active.astype(int), prepend=0, append=0)
    return [(a, b) for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
            if a > 0 and b < len(t) and t[a] > .75 and t[b]-t[a] >= .12]


def analyse(run, policy):
    with np.load(run / "walk.npz") as d:
        hall, hall_mode, ids = read_walk_hall(d, run)
        t, root, p, diag, native = [d[k] for k in ("time_s","root_qpos",
                                                          "pressure_MPa","diagnostics","native_vertical_N")]
        support = d["support_vertical_N"] if "support_vertical_N" in d.files else None
    with np.load(run / "coordinates.npz") as c:
        top = c["top_node_ids"]
        xyz, area = c["nodes_mm"][top], c["area_mm2"]
        index = np.full(len(c["nodes_mm"]), -1)
        index[top] = np.arange(len(top))
        faces = index[c["top_triangles"]]
    assert faces.min() >= 0
    cfg = json.loads((run / "settings.json").read_text())
    symbol = "ΔB" if hall_mode == "delta" else "B"
    field_label = "相对无载的磁场变化 (µT)" if hall_mode == "delta" else "绝对磁场读数 (µT)"
    coupled = cfg["contact"]["feedback"]
    pressure_force = p @ area
    load = (pressure_force if support is None else support) if coupled else native
    assert np.isfinite(hall).all() and np.isfinite(p).all() and diag[:,:,2].min()>0
    assert np.all(p>=0)
    stances = [complete_stances(f,t) for f in load.T]
    if not all(len(seq)>=2 for seq in stances):
        raise ValueError(f"Insufficient complete steps: {stances}")
    # Adjacent opposite feet, nearest the middle of the recorded walking interval.
    events = sorted((a,b,i) for i, seq in enumerate(stances) for a,b in seq)
    pairs = [(u,v) for u,v in zip(events,events[1:]) if u[2]!=v[2]]
    chosen = sorted(min(pairs,key=lambda uv:abs((t[uv[0][0]]+t[uv[1][1]])/2-t[-1]/2)), key=lambda e:e[2])
    intervals = []
    for a,b,k in chosen:
        interval = slice(a,b+1)
        ip = a+int(np.argmax(load[a:b,k]))
        peak_idx = np.unravel_index(np.abs(hall[interval,k]).argmax(), hall[interval,k].shape)
        free = np.flatnonzero((p[b:,k].max(axis=1) == 0) & (load[b:,k] < 10))
        nxt = next((s for s,e in stances[k] if s>b),len(t))
        off = b+int(free[0]) if len(free) and b+free[0]<nxt else b
        intervals.append(dict(foot=sides[k],start_s=t[a],release_s=t[b],duration_s=t[b]-t[a],
                              peak_load_N=load[ip,k],peak_pressure_kPa=1000*p[interval,k].max(),
                              peak_abs_hall_uT=float(abs(hall[a+peak_idx[0],k,peak_idx[1],peak_idx[2]])),
                              peak_hall_id=ids[peak_idx[1]],peak_hall_axis="xyz"[peak_idx[2]],
                              peak_hall_signed_uT=hall[a+peak_idx[0],k,peak_idx[1],peak_idx[2]],
                              unloaded_frame_s=t[off],unloaded_pressure_max_kPa=1000*p[off,k].max(),
                              unloaded_abs_hall_max_uT=np.abs(hall[off,k]).max()))
    results = dict(hall_output=hall_mode,feedback=coupled,samples=len(t),sample_Hz=round(1/(t[1]-t[0])),stance_threshold_N=10,
                   root_displacement_m=(root[-1,:3]-root[0,:3]).tolist(),root_z_range_m=[root[:,2].min(),root[:,2].max()],
                   min_volume_ratio=diag[:,:,2].min(),max_equilibrium_residual_N=diag[:,:,0].max(),
                   policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),selected=intervals,
                   stances_s=[[[t[a],t[b]] for a,b in s] for s in stances],
                   mean_total_applied_support_N=load[t>=1].sum(axis=1).mean(),
                   mean_total_pressure_force_N=pressure_force[t>=1].sum(axis=1).mean(),
                   mean_total_native_foot_force_N=native[t>=1].sum(axis=1).mean())
    solver = cfg["mesh"]["solver"]
    if cfg["contact"].get("model") == "proxy":
        solver = "full"
    elif coupled:
        solver = cfg["contact"].get("fem_solver", solver)
    results["pressure_solver"] = solver
    if solver.startswith("grid_"):
        results["max_projected_residual_N"] = results["max_equilibrium_residual_N"]
    if not coupled:
        results["foot_force_rmse_N"]=(np.mean((pressure_force[t>=1]-native[t>=1])**2,axis=0)**.5).tolist()
    (run/"analysis.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
    fig,ax=plt.subplots(3,1,figsize=(10,6.7),sharex=True,layout="constrained")
    fig.suptitle("G1 平地行走 · 双脚承重与骨盆运动",fontweight="bold",fontsize=16)
    for k,(a,b,_) in enumerate(chosen):
        ax[0].plot(t,load[:,k],color=colors[k],label=sides[k],lw=1.4)
        if not coupled:
            ax[0].plot(t,pressure_force[:,k],color=colors[k],ls="--",lw=1,alpha=.75)
        ax[0].axvspan(t[a],t[b],color=colors[k],alpha=.14)
        ax[1].plot(t,1000*p[:,k].max(axis=1),color=colors[k],lw=1.3)
    ax[0].set_ylabel("垂直支撑力 (N)")
    if not coupled:
        ax[0].set_title("实线为机器人地面反力，虚线为鞋垫压力积分；阴影为放大的两步",fontsize=10)
    ax[1].set_ylabel("最大节点压力 (kPa)")
    ax[2].plot(t,root[:,0]-root[0,0],color="#267559",label="向前位移")
    ax[2].plot(t,root[:,2],color="#76738f",label="骨盆高度")
    ax[2].set_ylabel("距离 (m)")
    ax[2].set_xlabel("仿真时间 (s)")
    for a in ax: a.grid(axis="y",alpha=.2); a.set_xlim(0,t[-1])
    ax[0].legend(ncol=2,loc="upper left");ax[2].legend(ncol=2,loc="upper left")
    fig.savefig(run/"gait.png");plt.close(fig)

    win = [(max(0,a-2),min(len(t)-1,int(np.searchsorted(t,intervals[k]["unloaded_frame_s"]))+2))
           for a,b,k in chosen]
    fig,axes=plt.subplots(3,2,figsize=(11,7.7),layout="constrained")
    vmax=max(np.abs(hall[lo:hi+1,k]).max() for k,(lo,hi) in enumerate(win))
    norm=Normalize(-vmax,vmax)
    palette="RdBu_r"
    dt=t[1]-t[0]
    for k,(a,b,_) in enumerate(chosen):
        lo,hi=win[k]
        for axis in range(3):
            panel=axes[axis,k]
            im=panel.imshow(hall[lo:hi+1,k,:,axis].T,aspect="auto",origin="lower",interpolation="nearest",
                            extent=[t[lo]-dt/2,t[hi]+dt/2,.5,len(ids)+.5],cmap=palette,norm=norm)
            for j in [a,b]:
                panel.axvline(t[j],color="#222222",ls="--",lw=.9)
            panel.set_ylabel(f"{symbol}{'xyz'[axis]} · Hall 编号")
            ticks = np.linspace(0, len(ids)-1, min(5, len(ids)), dtype=int)
            panel.set_yticks(ticks+1, labels=[ids[i] for i in ticks])
            if axis==0: panel.set_title(f"{sides[k]}   {t[a]:.2f}–{t[b]:.2f} s",fontweight="bold")
            if axis==2: panel.set_xlabel("仿真时间 (s)")
    fig.suptitle(f"每脚 {len(ids)} 颗 Hall 三轴读数 · 虚线标出落地与离地阈值",fontsize=15,fontweight="bold")
    fig.colorbar(im,ax=axes.ravel().tolist(),label=field_label,shrink=.78)
    fig.savefig(run/"hall.png");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True,layout="constrained")
    for k,(a,b,_) in enumerate(chosen):
        lo,hi=win[k]
        name=intervals[k]["peak_hall_id"]
        chip=ids.index(name)
        for axis,color in zip(range(3),["#127c80","#ba4c28","#6350a0"]):
            axes[k].plot(t[lo:hi+1],hall[lo:hi+1,k,chip,axis],lw=1.6,marker=".",ms=4,
                         color=color,label=f"{symbol}{'xyz'[axis]}")
        axes[k].axvspan(t[a],t[b],color="#72828b",alpha=.09)
        axes[k].axhline(0,lw=.6,color="#8e98a4")
        axes[k].set_title(f"{sides[k]}  {name}")
        axes[k].set_xlabel("仿真时间 (s)")
        axes[k].grid(axis="y",alpha=.2)
    axes[0].set_ylabel(field_label)
    axes[0].legend(ncol=3,loc="upper left")
    fig.suptitle("单颗 Hall 的三轴波形 · 取该步响应幅值最大的芯片",fontsize=14,fontweight="bold")
    fig.savefig(run/"hall_trace.png");plt.close(fig)

    triang=mtri.Triangulation(xyz[:,0],xyz[:,1],faces)
    edges=np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
    e,cnt=np.unique(edges,axis=0,return_counts=True)
    outline=xyz[e[cnt==1],:2]
    cmap=LinearSegmentedColormap.from_list("sole_pressure",["#f4f6f5","#bee5d9","#5ab4ad","#2581a3","#2d4585","#3c105e"])
    fig,axes=plt.subplots(2,6,figsize=(10,7.8),layout="constrained")
    indices=[]
    for k,(a,b,_) in enumerate(chosen):
        off=int(np.searchsorted(t,intervals[k]["unloaded_frame_s"]))
        indices.append([a,round(a+.25*(b-1-a)),round(a+.5*(b-1-a)),round(a+.75*(b-1-a)),b-1,off])
    vmax=max(1000*p[ix,k].max() for k,ix in enumerate(indices))
    for k,row in enumerate(indices):
        for col,j in enumerate(row):
            pane=axes[k,col]
            im=pane.tripcolor(triang,1000*p[j,k],shading="gouraud",cmap=cmap,norm=PowerNorm(.4,vmin=0,vmax=vmax))
            pane.add_collection(LineCollection(outline,lw=.55,color="#617079"))
            if pressure_force[j,k] > 1:
                cop=np.average(xyz[:,:2],axis=0,weights=p[j,k]*area)
                pane.plot(*cop,marker="o",markersize=5,markeredgecolor="white",markeredgewidth=1,color="#151a23")
            pane.set_aspect("equal");pane.set_xticks([]);pane.set_yticks([])
            for spine in pane.spines.values(): spine.set_visible(False)
            pane.set_xlabel(f"{t[j]:.2f} s",fontsize=10)
            if col==0: pane.set_ylabel(sides[k],fontsize=14,fontweight="bold")
            if k==0: pane.set_title(["落地","支撑 25%","支撑 50%","支撑 75%","离地前","离地后"][col])
    fig.suptitle("足底接触压力 · 鞋尖朝上，圆点为压力中心",fontsize=14,fontweight="bold")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="节点压力 (kPa) · 非线性色标",ticks=[v for v in [0,1,5,20,50,100,200,400,800,1600] if v<vmax],shrink=.65)
    fig.savefig(run/"pressure.png");plt.close(fig)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--policy",type=Path,default=Path("policy.onnx"))
    args=parser.parse_args()
    analyse(args.run,args.policy)
