# External STL targets

Use the original closed, oriented surface for tactile contact. Only parametric boxes, ramps and thresholds support an explicitly certified analytical fillet. Keep scan geometry in its original frame. Scan preparation can repair bounded topology defects without rounding or smoothing.

Run from the repository root with the project Python environment. Build the CPU geometry validator with `cmake --build build --target mesh_audit_cpu`. A fresh JSON path preserves each certificate.

```sh
python tools/prepare_mesh_target.py audit scan.stl --unit m --mass-kg 0.118 --json audit.json
python tools/prepare_mesh_target.py prepare scan.stl --unit m --mass-kg 0.118 --repair --output prepared_mm.stl --json repaired.json
python tools/prepare_mesh_target.py parametric threshold --size-mm 80 40 12 --radius-mm 2.5 --mass-kg 0.12 --output threshold_mm.stl --json threshold.json
```

The largest extent must be 1–500 mm. Unspecified units are checked on the millimetre scale. The tool applies conversion only for explicit metre or micrometre inputs. Exported STL coordinates are millimetres. Use MJCF mesh scale `0.001 0.001 0.001` and zero asset position. Compiled MuJoCo vertices already include the scale. Parametric ramps have a 3° top. The JSON records the analytical radius and the chord error of the STL tessellation.

A clean model passes directly. A repairable result supplies edge diagnostics and an in-memory bidirectional surface bound. Pass `--repair` to publish a new mesh after validating the serialized surface. Repairs require a conservative Hausdorff upper bound of 0.15 mm. A rejected result identifies the obstruction. Reconstruct severely open or self-intersecting surfaces in the source editor. Original STL files are never overwritten.

Pass matching CoACD part files after `--proxy` to measure the surface of their Boolean union in the same frame. The coarse conservative proxy bound and the repair certificate are independent. Set `--pad-faces` to the number of contact triangles on one sensor and `--footprint-radius-mm` to a representative search radius. The density probes and allocation estimate help size the case. Actual feature occupancy depends on pose, contact and deformation.

For `apps/fr3_grasp.py --mesh-file`, Pure IPC is selected before pad binding. Use `--legacy-sampled` for the historical sampled backend. A mesh target must be a named `mjGEOM_MESH` backed by a valid mesh asset. G1 supports a world-fixed mesh with native contact disabled. For free payloads, provide finite positive mass and physical inertia in kg and kg m² through an object manifest.

Mesh failures stop the rejected episode before another command can consume it. The FR3 output JSON records the failing side, status, frame and Newton trace. The default `--on-failure structured_stop` writes diagnostics and ends the episode at the first rejected solver step or observed payload drop. A drop is recorded after its accepted physical step. Select `record_and_continue` to keep scoring a dropped payload through its remaining trajectory. A numerical rejection always ends that episode. The CLI returns exit code 2 for an incomplete episode or failed task. The Python entry accepts `run(args, return_result=True)`. Inspect `failure.kind`, `failure.status`, `failure.side` and `failed_frame`. Select `--on-failure raise` for a typed exception after recording diagnostics. A reported budget means the numerical solve reached its bound. A slip classification requires observed payload loss. Inspect the saved state and face table. Use `apps/verification/mesh_fem_cpu.py --object-geom NAME` when the saved XML uses a custom target name.

For the experimental recovery comparison, set `TACTILE_PURE_REFRESH32=1` for the outer refresh after 32 stalled inner rounds. Set `TACTILE_PURE_POSE_RETRY=1` to allow the four-part retry on a failed two-pose Pure IPC continuation. Inspect the separate left/right activation counts in the result JSON.

## RC1 import and deployment checklist

1. Declare the STL unit explicitly. Use `--unit m`, `--unit mm` or `--unit um` for µm. A 0.05 m part and a 50,000 µm part should both export at 50 mm. Check the bounding box before binding. The 1–500 mm limit applies to the largest extent. The physical jaw limit of 62 mm applies to the projected grasp width at the requested yaw. Recheck that projection after every rotation.
2. Use non-ferromagnetic rigid payloads. Check the unloaded Hall baseline while moving an unfamiliar part toward the sensor before relying on contact readings. The simulation does not model stray fields from the payload. The five-object blind trial scored 3/5 nominal and 13/25 across offsets and yaw. Even the gelatin box slipped at both ±5° yaw offsets.
3. Treat masses below roughly 10–15 g as a warning range. At the default 4 N per jaw, a light object may bounce, slip or produce a rejected step. The 6.2 g `026_sponge` rigid proxy scored 0/5. Verify measured mass, inertia and initial clearance. Start with a short run and a lower explicit `--clamp-N`, then check slip and load before attempting a lift. This is an unvalidated tuning suggestion. Keep the 4 N baseline and record each new setpoint separately.
4. Thin open shells remain experimental. The 24-part CoACD proxy for `065-b_cups` reached the 180 s single-step watchdog in all five trials. Inspect shell thickness, orientation, clearances and proxy overlap before launching a batch. Preserve the original tactile triangles. Check the timeout sidecar and last persisted frame after a hard kill. A checkpoint only bounds progress from below. A watchdog kill can bypass Python exception handling.
5. Use `--on-failure structured_stop` for the default diagnostic stop, `record_and_continue` for observing a physical drop through the remaining motion, or `raise` for typed exception handling. A rejected numerical step ends the episode in all modes. Inspect the return code, JSON completion flag and failure fields separately. Short reproduction windows do not certify the full lift or winding task.
6. P3-1 runs two Pure Mesh pads concurrently by default. Set `TACTILE_SERIAL_PAD_SOLVES=1` for a serial comparison. Keep the same binary, assets, starting state and tolerances. This switch controls pad solves within one environment.
7. For independent FR3 workers, a private CUDA MPS deployment on the tested RTX 3060 reached about 1.77–1.91× aggregate online throughput at 4–12 environments against the MPS single-worker baseline. Measure memory headroom and per-worker tail latency before scaling. The release does not start a daemon. G1 does not support MPS in this release. Its N=1 graph initialization failed with `cudaErrorInvalidValue`. Avoid G1 multiprocess `DUAL_PAD=1`. The first N=2 run failed at f283 with illegal memory access and a subsequent close synchronization error. The successful repeat does not establish stability.

For current slope examples use the infinite analytical plane at +1° or −1° with 0.003 N. The historical +3° example below reproduces a failure case. The current fixed-mesh default is Pure IPC. Select `--legacy-sampled` explicitly to study the earlier sampled path.

```sh
python apps/g1_walk.py walk 64 --analytic-slope --slope-deg 1 --solver-tolerance .003 --output /tmp/g1_up_short
```

See the [capability matrix](CAPABILITY_MATRIX_V1.md) for run-level timing, failures and evidence. Physical accuracy remains **未定**.

## Wave 3B saved-state verification

The G1 mesh runner uses the calibrated compact Z4B volume, its stored basal contact triangles, and two named world geoms. The sampled mesh law is the default G1 configuration used for this validation. FR3 external objects use Pure IPC by default. The run JSON records the contact law and coefficients. Set the shell environment with the project interpreter before starting the runner.

```sh
export PY=/mnt/hand-magnet-data/hand-magnet-force-data/tactile_delivery_check_20261210/venv/bin/python
source tools/env.sh
W=runs/WAVE3B_CLOSURE_V040_20261211
"$PY" apps/g1_walk.py walk 1500 --terrain-mesh "$W/geometry/slab_mm.stl" --slope-deg 3 --legacy-sampled --output /tmp/new_g1_up
"$PY" apps/verification/g1_mesh_cpu.py /tmp/new_g1_up/walk_mode3_Z4B_calibrated_1500.json
```

Use the negative slope angle for descent. The terrain STL uses millimetres and the top support plane of the flat slab is at local z = 0. The example slab measures 460 × 380 × 14 mm. The static world geoms carry the placement. The 6 m visual board has zero collision masks. Each foot tracks its own unloaded swing and the previous pose is reset on the translation step. The JSON lists actual relocation events. The separate threshold assembly uses an 8 mm closed filleted solid with 3 mm of exposed height and a 2.5 mm radius. The threshold runner takes the assembled STL with `--threshold` and a zero slope angle.

The CPU checker takes the run JSON, its sibling XML, and the named frame archives. Keep all referenced mesh assets available. Each saved foot needs displacement, previous displacement, relative poses, the material quadrature rule, friction anchor, site rotation, physical timestep and the published wrench. The output includes all six wrench components, residual norms, minimum volume Jacobian, signed triangle-surface separation at the saved endpoint, and input hashes. A partial episode can yield passing CPU witnesses for its saved frames.

The new hold-outs use official YCB Google 16k STLs in metres. The source inventory, download and prepared hashes, geometry certificates and nominal mass attribution are in `runs/WAVE3B_CLOSURE_V040_20261211/ycb/sources.json`. For the three selected objects the importer applies the same horizontal principal-axis registration, measures jaw width across a 20.2 mm footprint, computes inertia assuming uniform density at the published mass, and generates CoACD proxies for the table. It preserves the registered triangle surface for tactile contact. The initial clamp matches the default smoke task (4 N) for every hold-out. After preparing a new object in its own directory, use its manifest together with the mesh file.

```sh
D="$W/ycb/011_banana"
"$PY" apps/fr3_grasp.py smoke 1700 --mesh-file "$D/tactile_mm.stl" --object-manifest "$D/manifest.json" --tag 011_banana --output /tmp/new_banana
"$PY" apps/verification/mesh_fem_cpu.py --input /tmp/new_banana --name smoke_1700_011_banana --object-geom object_visual --tolerance .001
```

Record the maximum native table load over the whole episode and over the airborne hold separately. The payload initially rests on the table. The native finger load and zero-overflow gates apply throughout. For an interrupted run, point the FR3 checker to a directory containing the XML, JSON and committed frame snapshots named exactly `<run>_f<digits>.npz`. Keep rejected iterates in the original evidence directory.

## Wave 3B measured limits

The production 0.003 N slope runs accepted 739 uphill steps and 993 downhill steps out of 1,500. The 3 mm threshold run accepted 950 steps. Independent saved-state checks, the 0.001 N short windows and end-of-run diagnoses are in `docs/V040_RELEASE_REPORT.md`. Add `--terrain-upright-start` to reproduce the separately recorded gravity-aligned torso initialization. The default initializes the robot aligned with the slope.

The banana and foam brick completed the default free lift. The potted meat can stopped at frame 254. All three recorded native table load during initial support. Each result includes full-window and airborne-window evidence.

## Wave 3C external mesh defaults

The external FR3 mesh CLI selects Pure IPC before constructing either pad. Pure IPC enables a rigidly transported displacement seed and a bounded two-pose continuation by default. Native callers selecting Pure IPC receive the same default. Set `TACTILE_PURE_RIGID_SEED=0` to reproduce the unprotected path. Startup and the result JSON record `rigid_seed` and `pure_continuation`. Each numerical stage uses the committed physical history. The requested endpoint must pass the original certificate before its wrench is published.

`TACTILE_MESH_EXACT_IPC` selects the separate additive operator and is unset by default. Pure uses shared primitive workspaces internally. The separate four-pose retry, refresh after 32 inner iterations and alternate VF curvature remain experiments. A capsule or convex proxy used by the environment must keep its collision pairs separate from the tactile surface. Report pad-object native force magnitude and signed world Z over every recorded step. Report table support during approach separately from the last 1.0 s of an airborne hold. A shorter run has no complete hold window.

## Wave 3D fixed G1 targets

`apps/g1_walk.py walk 1500 --terrain-mesh PATH` selects Pure IPC and the rigid motion predictor before bilateral binding. Use `--legacy-sampled` or `TACTILE_MESH_PURE_IPC=0` for a sampled comparison. A fixed terrain requires world geometry with native collision masks disabled. The additive exact setting is incompatible with this entry point. Missing basal support or an invalid material-column map aborts binding.

Each swing relocation resets that foot's previous target pose for one step. The visual slope is stationary. The threshold stays at its surveyed world location. Verify a walk with `$PY apps/verification/g1_mesh_cpu.py PATH/TO/walk.json`. Both feet use the recorded contact law, coefficients, prior pose and physical timestep. A Pure impact may use continuation or temporary springs. Publication requires the original endpoint, zero spring stiffness and the original unlagged equilibrium witness. Inspect the independent residual, force, moment, signed gap and minimum material Jacobian in the output JSON.

The compact G1 profile contains 7,424 skin triangles per foot. The limits of 256 face candidates and 512 Pure keys apply per face. Frozen friction has a separate 256-entry limit. An overflow rejects the step. Import certificates cover a single rigid target spanning 1..500 mm. Scan certification uses the supplied sharp geometry (r=0). The original flat-ground walking policy has no terrain perception.

## Wave 3D external grasp control

For a Pure IPC external mesh, use the measured object's mass in kg. A manifest supplies mass, centre of mass and inertia. For a standalone STL, `--mass-kg` overrides the task's default payload mass. The default per-jaw normal-force target is `max(4.0, 2.5 * mass_kg * 9.81)` N. `--clamp-N` (alias `--initial-clamp-N`) accepts an explicit force in the supported interval (0, 70] N. The CLI rejects incompatible standalone and manifest masses. The terminal JSON records the declared mass and starting setpoint.

The default 35 mm smoke lift ramps gravity support over the lift interval. It applies the declared payload weight at the jaw midpoint through the average of the two translational Jacobians. The measured height and the measured table force determine the task score. The score requires every sample in the hold window to clear 30 mm, both jaws to carry load and the table to carry zero load. Changing only the clamp to 9.07425 N held the 370 g can for 1.051 s, but the payload settled to 28.63 mm. The force-only control and its independent eight-pad/frame check are in `runs/WAVE3D_G1_PURE_IPC_V040_20261212/clamp_only/ycb/010_potted_meat_can/run/`. The Wave 3C 4 N physical slip is archived separately. The sampled comparison entry point retains its historical clamp and lift behavior.

```sh
python apps/fr3_grasp.py smoke 1700 --object-manifest path/to/manifest.json --output /tmp/my_grasp
python apps/fr3_grasp.py smoke 1700 --mesh-file scan_mm.stl --mass-kg 0.37 --mesh-scale 0.001 --output /tmp/my_standalone_grasp
```
