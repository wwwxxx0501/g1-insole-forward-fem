"""Closed-loop G1 stance, impulse and timing gates on the two raw walking trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

trapezoid = getattr(np, "trapezoid", None) or np.trapz


def stances(t, f, threshold):
    active = f > threshold
    crossings = np.flatnonzero(active[1:] != active[:-1])
    start = None
    result = []
    for i in crossings:
        tc = t[i] + (threshold - f[i]) * (t[i + 1] - t[i]) / (f[i + 1] - f[i])
        if not active[i]:
            start = float(tc)
        elif start is not None:
            times = np.r_[start, t[(t > start) & (t < tc)], tc]
            values = np.interp(times, t, f)
            result.append(
                dict(
                    start=start,
                    end=float(tc),
                    duration=float(tc - start),
                    impulse=float(trapezoid(values, times)),
                    peak=float(max(values)),
                )
            )
            start = None
    return result, start


def metrics(observer, proxy, threshold=10.0, start=1.0):
    with np.load(observer) as a, np.load(proxy) as b:
        t = a["time_s"]
        np.testing.assert_array_equal(t, b["time_s"])
        force = [a["native_vertical_N"], b["support_vertical_N"]]
        xyz = [a["foot_xyz_m"], b["foot_xyz_m"]]
        root = [a["root_qpos"], b["root_qpos"]]
    if not all(np.isfinite(v).all() for v in [t, *force, *root, *xyz]) or np.any(
        np.diff(t) <= 0
    ):
        raise ValueError("invalid trajectory")
    dt = float(np.median(np.diff(t)))
    rel = lambda v, ref: abs(v - ref) / abs(ref)
    walks = []
    rows = []
    for forces, foot, pos in zip(force, xyz, root):
        feet = []
        events = []
        initial = []
        censored = []
        startup = []
        for side in range(2):
            bouts, tail = stances(t, forces[:, side], threshold)
            initial.append(bouts[0]["start"])
            startup.append([s for s in bouts if s["start"] < start])
            bouts = [s for s in bouts if s["start"] >= start]
            feet.append(bouts)
            censored.append(tail)
            for onset in [s["start"] for s in bouts] + (
                [tail] if tail is not None and tail >= start else []
            ):
                events.append(
                    (onset, side, float(np.interp(onset, t, foot[:, side, 0])))
                )
        events = sorted(events)
        if any(a[1] == b[1] for a, b in zip(events, events[1:])):
            raise ValueError("non-alternating touchdown sequence")
        walks.append(
            dict(
                feet=feet,
                startup=startup,
                events=events,
                initial_ground_contact_s=initial,
                right_censored_start_s=censored,
                cadence_Hz=(len(events) - 1) / (events[-1][0] - events[0][0]),
                mean_step_length_m=float(np.mean(np.diff([v[2] for v in events]))),
                forward_distance_m=float(pos[-1, 0] - pos[0, 0]),
            )
        )
    feet = []
    for side in range(2):
        aa, bb = [walk["feet"][side] for walk in walks]
        rr = []
        drifts = []
        se = []
        lengths = []
        pre_a, pre_b = [walk["startup"][side] for walk in walks]
        paired_startup = list(zip(pre_a, pre_b))
        first_walk = len(paired_startup)
        for n, (a, b) in enumerate([*paired_startup, *zip(aa, bb)]):
            drift = b["start"] - a["start"]
            end = max(a["duration"], b["duration"])
            time = np.unique(
                np.r_[np.arange(0, end, dt / 4), a["duration"], b["duration"], end]
            )

            def wave(i, s):
                v = np.interp(s["start"] + time, t, force[i][:, side])
                return np.where(time <= s["duration"], v, 0.0)

            sq = (wave(1, b) - wave(0, a)) ** 2
            energy = float(trapezoid(sq, time))
            se.append(energy)
            lengths.append(end)
            rr.append(
                dict(
                    foot=side,
                    index=n - first_walk + 1,
                    phase="startup" if n < first_walk else "walking",
                    observer=a,
                    proxy=b,
                    onset_drift_s=drift,
                    impulse_rel=rel(b["impulse"], a["impulse"]),
                    duration_rel=rel(b["duration"], a["duration"]),
                    aligned_RMSE_N=(energy / end) ** 0.5,
                )
            )
            drifts.append(drift)
        if not rr:
            raise ValueError("missing paired complete stances")
        rows.extend(rr)
        all_peaks = np.array(
            [
                np.percentile([v["peak"] for v in data], [50, 90, 99])
                for data in (pre_a + aa, pre_b + bb)
            ]
        )
        all_support = dict(
            impulse_worst_rel=max(x["impulse_rel"] for x in rr),
            duration_worst_rel=max(x["duration_rel"] for x in rr),
            P50_P90_P99_N=all_peaks.tolist(),
            P90_rel=rel(all_peaks[1, 1], all_peaks[0, 1]),
            aligned_RMSE_N=(sum(se) / sum(lengths)) ** 0.5,
        )
        rr, se, lengths, drifts = (x[first_walk:] for x in (rr, se, lengths, drifts))
        if not rr:
            raise ValueError("missing walking stances")
        quant = np.array(
            [np.percentile([s["peak"] for s in bs], [50, 90, 99]) for bs in (aa, bb)]
        )
        delta_count = len(aa) - len(bb)
        # The final stance may finish in one trace and continue beyond the
        # other trace. Only that terminal pair is censored.
        incomplete = walks[int(delta_count > 0)]["right_censored_start_s"][side]
        covered = len(pre_a) == len(pre_b) and (
            delta_count == 0
            or (
                abs(delta_count) == 1 and incomplete is not None and incomplete >= start
            )
        )
        feet.append(
            dict(
                stance_pairing_covered=covered,
                all_complete_support=all_support,
                paired=len(rr),
                complete_counts=[len(aa), len(bb)],
                unpaired_complete=[aa[len(rr) :], bb[len(rr) :]],
                impulse_worst_rel=max(x["impulse_rel"] for x in rr),
                duration_worst_rel=max(x["duration_rel"] for x in rr),
                P50_P90_P99_N=quant.tolist(),
                P90_rel=rel(quant[1, 1], quant[0, 1]),
                aligned_RMSE_N=(sum(se) / sum(lengths)) ** 0.5,
                first_walking_touchdown_drift_s=drifts[0],
                final_paired_touchdown_drift_s=drifts[-1],
                all_walking_touchdown_drift_s=[
                    b[0] - a[0]
                    for a, b in zip(
                        *[[e for e in w["events"] if e[1] == side] for w in walks]
                    )
                ],
            )
        )
    global_rel = {
        k: rel(walks[1][k], walks[0][k])
        for k in ("cadence_Hz", "mean_step_length_m", "forward_distance_m")
    }
    limits = dict(
        impulse_worst_rel=0.1,
        duration_worst_rel=0.05,
        P90_rel=0.15,
        aligned_RMSE_N=120.0,
    )
    checks = {k: all(f[k] < v for f in feet) for k, v in limits.items()}
    checks["stance_pairing_covered"] = all(f["stance_pairing_covered"] for f in feet)
    checks.update(
        {
            "all_support_" + k: all(f["all_complete_support"][k] < limit for f in feet)
            for k, limit in limits.items()
        }
    )
    checks.update({k: v < 0.05 for k, v in global_rel.items()})
    return dict(
        status="passed" if all(checks.values()) else "failed",
        threshold_N=threshold,
        walk_start_s=start,
        alignment="chronological ipsilateral complete stances, first upward 10 N crossing, physical seconds, zero after release; no time stretch",
        unpaired_policy="Right/left window censoring recorded. Impulse, duration and aligned RMSE use pairs; peak quantiles use all complete stances.",
        checks=checks,
        limits=limits,
        step_metrics_relative=global_rel,
        feet=feet,
        paired_stances=rows,
        walks=[{k: v for k, v in w.items() if k != "feet"} for w in walks],
        unaligned_RMSE_N=np.sqrt(
            np.mean((force[1][t >= start] - force[0][t >= start]) ** 2, axis=0)
        ).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("observer", "proxy", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    r = metrics(a.observer, a.proxy)
    a.out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["status"], r["checks"])
