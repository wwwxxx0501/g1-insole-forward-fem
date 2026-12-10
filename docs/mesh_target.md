# Current pause checkpoint (2026-12-10)

See `docs/mesh_target_closure_20261210.md` and
`deliverables/mesh_target_20261209/p2_p5/report.md`.
P2–P5 have advanced beyond the historical P1 snapshot below, but general-STL
acceptance is NOT complete. The small sharp box (status6), cylinder (1.162%)
and dense sphere (3.20%,4.33s/step) remain UNPASSED. The user requested rollback
of unverified experiments after00:49, a clean11/11CTest checkpoint and pause.

The candidate workspace now holds the complete input triangle count per skin
face (196608-triangle asset tested);8 simultaneous contact-pair slots remain
fail-closed. Explicit convex decomposition is supported as a declared
environment policy, with convexity/mask checks; decomposition fidelity still
requires its own report. No automatic arbitrary-asset decomposition is claimed.

The following P1 description is historical; its sealed delivery is unchanged.

# STL mesh-target backend: P1 checkpoint (experimental)

Authority: STL plan V1.1 plus the user's V1.2 amendments.
Baseline: b7e6d1fc59ba7d3a28f179dda1f2cfdbee0fffde.
Branch: feat/mesh-target. Frozen baseline branch unchanged.

## Scope and stage gates

- P0: Mesh=6 and fail-closed unbound dispatch.
- P1a: original triangles, manifold/orientation/degenerate/self-intersection
  checks, pseudonormals, nested-shell orientation and median BVH.
- P1b: exact face/edge/vertex jets; independent local-minimum feature pairs;
  connected coplanar-patch deduplication; raw residual/tangent checks.
  Virtual curvature cap only scales SEARCH H by d/max(d,dh), preserving
  feature projector, physical d/n/residual. TACTILE_MESH_CURVATURE_CAP=0
  disables it for controlled A/B.
- P1c: hull/triangle GJK intervals, reverse features and conservative
  advancement. A zero/uncertain lower bound NEVER proves nonpenetration.
- P2: experimental original-mesh import and prescribed full-pad tests.
- P3/P4/P5: NOT released. Free grasp, environment/decomposition reports,
  input/performance hardening and matched A/B speed gates remain.

No geometry chamfering, convex tactile surrogate, material change or new
FEM unknowns. Existing Newton/linear algorithms are reused. ccd_interval32
changes only exclude Mesh from unsupported analytic convex shortcuts.

## Corrections to the initial minimal architecture

Single-nearest SDF can omit a wall in a concave corner and have no local
zero of its residual. The retained counterexample demonstrates this. We sum
independent physical features with the existing IPC/friction law instead.
Coplanar triangles share a stable key; triangulation edges add no force.

Compiled mjModel.mesh_vert is already scaled, recentered and reoriented.
Use geom_xpos/geom_xmat and convert m to mm once. Do not apply mesh_scale,
mesh_pos or mesh_quat again.

Shape keeps its six-scalar ABI. Instead of a process-wide GPU slot symbol
shared across CUDA DSOs, Shape.half carries the exactly representable device
address of a per-pad context whose first member is immutable MeshView.
Both pads share geometry for the same target geom, but have separate face
workspaces. Ownership belongs to mjData; no mutable GPU global registry.

## Input and limitations

- FR3 h1.4_z4f1 only; G1+Mesh explicitly rejected in v1.
- Rigid closed orientable two-manifold, finite coordinates, maximum extent
  1..500 mm, <=200000 triangles. Degenerates are removed and counted.
  Open/nonmanifold meshes, impossible winding and intersections are rejected.
- Geometry comes from mjModel original triangles; no second STL parser.
- Only the existing FR3 TOP skin contact surface is used. Side/PCB collision
  and whole-gripper geometric completeness are not newly certified.
- Prototype limits: 256 candidate triangles/skin face and 8 simultaneous
  target features/sample. Overflow fails closed; it is never truncated.
  General dense-asset support is not yet P5-certified.
- Noncoplanar per-feature friction history transitions still need P3.
- Multi-target cup/table requires P6; no automatic grasp planning, soft-object
  FEM, G1 terrain, Wave F or geometry chamfering.

## Explicit environment policy

mesh_environment is mandatory:
- disabled: native target masks and explicit target pairs must be absent.
- exact_convex: actual convexity checked; nonconvex meshes rejected.
- convex_hull_proxy: explicit opt-in; env_collision_proxy=true in diagnostics.
  Tactile geometry remains original triangles.

Automatic convex decomposition and full hole/proxy reports remain P3/P5.
Native pad/target masks and explicit pad/target pairs must be disabled.

## Experimental entry

Use NativePair with kind="auto", object_geom_name, mesh_environment,
family="fr3", mode="online", initial seeds and solver_options.
Until all gates pass, TACTILE_EXPERIMENTAL_MESH=1 is required.
No default runtime config/profile changes. Units, mass/inertia and initial
grasp pose remain explicit scene inputs, not properties provided by STL.

Reproduction after sourcing tools/env.sh:

    cmake --build build -j 6
    ctest --test-dir build --output-on-failure
    build/mesh_convergence_probe /tmp/single_nearest.json
    $PY tests/make_mesh_fixtures.py /tmp/dense_box_mm.stl --subdiv 16
    timeout 180 $PY apps/verify_mesh_target.py mesh --stl /tmp/dense_box_mm.stl --slide-mm 1 --save-all --steps 30 --subdiv 3 --graph 1 --output /tmp/mesh_slide
    timeout 180 $PY apps/verification/mesh_static_cpu.py --input /tmp/mesh_slide

The runner uses a prescribed rigid target: NOT a free grasp task.
Analytic CPU plane/slab auditing is restricted to the independently checked
interior footprint of the generated square-box fixture.
mesh_fem_cpu.py supplies a separate NumPy triangle-feature audit for the
concave fixture, reusing the existing independent CPU material reassembly.

## Timing

CUDA Event SPAN and complete mj_step wall time are reported separately.
Event span can include idle gaps during CPU scheduling/synchronization:
it is NOT summed kernel compute time and NOT pure PCIe transfer time.
Geometry microbenchmarks are not whole-FEM FPS. Cold setup is retained.
No 40 FPS, <=15% overhead or hardware-limit claim.

## S2 certificate/cache correction (2026-12-10)

The closest exterior vertex distances initialize the hull distance upper bound,
with an outward FP64 rounding guard. The original triangle surface and lower-bound
construction are unchanged. Cache certification may be reused only after subtracting
the maximum corresponding skin-vertex displacement and an outward guard from the
old positive lower bound; a separate containing-ball proof still controls candidate
reuse. Nonpositive/unresolved certificates fail closed.

Shape.half stores the device context address as an exactly representable double.
ContextOwner explicitly enforces address < (1ull << 53) at runtime; no dereference
is allowed before geometry/context binding. No mutable device-global state.

Coplanar duplicate contacts use the same CoplanarNormalTolerance as patch building.
The closest representative is retained deterministically, never summed or averaged.
Independent concave features retain their full original area weights.

Diagnostic APIs mesh_probe_bounds and mesh_face_stats are explicit offline calls.
They distinguish support-plane exits, BVH/GJK counts, true per-sample pair counts,
face failure codes, lower bounds and overflow. Newton count is NOT pair count.

A planar-patch jet uses d = dot(p-v0, n), n = face normal and H = 0,
including canonical coplanar seam features. This avoids subtracting rounded closest
points in the 5 um barrier. The independent NumPy reference uses its own plane
projection; no GPU query is reused. The frozen cylinder CPU force agreement improves
from 2.95e-9 N to 4.03e-12 N without changing the surface or equilibrium tolerances.
