from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import HallConfig, MagneticConfig, MaterialConfig, MeshConfig
from .contact import SphereIndentation
from .hall import HallArray
from .inverse import calibrate_hall
from .magnetics import (MU0, dipole_field, dipole_field_magpylib, polar_rotation,
                        transform_moment)
from .presets import yan_2024_single_layer
from .pipeline import MagneticSkinSimulator


@dataclass
class Check:
    name: str
    passed: bool
    metric: float
    threshold: float
    note: str

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)
        self.metric = float(self.metric)
        self.threshold = float(self.threshold)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


def run_magnetic_checks() -> list[Check]:
    checks: list[Check] = []
    moment = np.array([[0.0, 0.0, 0.01]])
    a = 0.02
    obs = np.array([[0.0, 0.0, a], [a, 0.0, 0.0]])
    got = dipole_field(np.zeros((1, 3)), moment, obs)
    expected = np.array([[0, 0, MU0/(4*np.pi)*2*moment[0, 2]/a**3],
                         [0, 0, -MU0/(4*np.pi)*moment[0, 2]/a**3]])
    err = np.max(np.abs(got-expected)) / np.max(np.abs(expected))
    checks.append(Check("single_dipole_analytic", err < 1e-12, float(err), 1e-12,
                        "axial and equatorial closed forms"))

    rng = np.random.default_rng(4)
    pos = rng.uniform(-0.01, 0.01, (9, 3))
    mom = rng.normal(0, 0.002, (9, 3))
    observers = rng.uniform(-0.025, 0.025, (7, 3))
    r = _rotation(np.array([1, 2, -1]), 0.71)
    b0 = dipole_field(pos, mom, observers)
    b1 = dipole_field(pos@r.T, mom@r.T, observers@r.T)
    err = np.linalg.norm(b1-b0@r.T)/np.linalg.norm(b0)
    checks.append(Check("rigid_rotation_equivariance", err < 1e-12, float(err), 1e-12,
                        "rotating source and observer rotates B, without changing norm"))

    # Known uniaxial stretch with an arbitrary rigid rotation: polar rotation
    # must exclude stretch, while push-forward must retain it.
    rotation = _rotation(np.array([0.3, -0.2, 1.0]), 0.53)
    stretch = np.diag([1.25, 0.8, 1.0])
    f = rotation @ stretch
    m0 = np.array([0.2, -0.1, 0.7])
    errors = [np.linalg.norm(polar_rotation(f)-rotation),
              np.linalg.norm(transform_moment(f, m0, "rotate_only")-rotation@m0),
              np.linalg.norm(transform_moment(f, m0, "push_forward")-f@m0)]
    err = max(errors)
    checks.append(Check("known_stretch_update_laws", err < 1e-12, float(err), 1e-12,
                        "separates pure rotation M=R M0 from Br=J^-1 F Br0"))

    # Numerical surface discretization compared with a deliberately finer reference.
    sensor = np.array([[0.002, -0.001, -0.006]])
    def sheet(n: int) -> np.ndarray:
        width, thick, br = 0.024, 0.0005, 0.08
        d = width/n
        xy = np.linspace(-width/2+d/2, width/2-d/2, n)
        p = np.array([[x, y, 0] for y in xy for x in xy])
        m = np.tile([0, 0, br/MU0*d*d*thick], (n*n, 1))
        return dipole_field(p, m, sensor)[0]
    reference = sheet(96)
    errors = [np.linalg.norm(sheet(n)-reference)/np.linalg.norm(reference) for n in (8, 16, 32)]
    ratio = errors[-1] / errors[0]
    checks.append(Check("magnetic_mesh_convergence", ratio < 0.2, float(ratio), 0.2,
                        f"relative errors 8/16/32 cells: {errors}"))

    # A sheet wrapped onto a known cylinder bypasses mechanics entirely.
    def cylinder(n: int) -> np.ndarray:
        width, radius, thick, br = 0.024, 0.035, 0.0005, 0.08
        d = width/n
        uv = np.linspace(-width/2+d/2, width/2-d/2, n)
        p, m = [], []
        magnitude = br/MU0*d*d*thick
        for y in uv:
            for x in uv:
                theta = x/radius
                p.append([radius*np.sin(theta), y, radius*(1-np.cos(theta))])
                m.append([magnitude*np.sin(theta), 0, magnitude*np.cos(theta)])
        return dipole_field(np.asarray(p), np.asarray(m), sensor)[0]
    reference = cylinder(96)
    curve_errors = [np.linalg.norm(cylinder(n)-reference)/np.linalg.norm(reference)
                    for n in (8, 16, 32)]
    ratio = curve_errors[-1]/curve_errors[0]
    checks.append(Check("known_cylinder_convergence", ratio < 0.2, float(ratio), 0.2,
                        f"curved-sheet relative errors 8/16/32: {curve_errors}"))

    # Independent affine data generator for Hall inversion.
    true = rng.normal(0, 2e-3, (80, 4, 3))
    gain = np.array([[1.02, .01, -.02], [-.01, .97, .015], [.005, -.012, 1.04]])
    bias = np.array([30e-6, -20e-6, 11e-6])
    measured = true@gain.T + bias + rng.normal(0, 2e-6, true.shape)
    fit = calibrate_hall(true, measured)
    parameter_error = max(np.linalg.norm(fit.gain-gain)/np.linalg.norm(gain),
                          np.linalg.norm(fit.bias_t-bias)/np.linalg.norm(bias))
    checks.append(Check("hall_inverse_recovery", parameter_error < 0.02,
                        float(parameter_error), 0.02,
                        f"design condition number={fit.condition_number:.2f}"))
    return checks


def run_mechanics_checks(quick: bool = False) -> list[Check]:
    mesh = MeshConfig(nx=5 if quick else 7, ny=5 if quick else 7, nz=3)
    material = MaterialConfig(max_iterations=350 if quick else 450)
    sim = MagneticSkinSimulator(mesh, material, MagneticConfig(cells_x=8, cells_y=8), HallConfig())
    zero = sim.simulate(SphereIndentation(depth=0.0))
    checks = [Check("zero_load_equilibrium", abs(zero.deformation.energy_j) < 1e-10,
                    abs(zero.deformation.energy_j), 1e-10, "undeformed state has zero energy")]
    depths = (0.00035, 0.0007) if quick else (0.00025, 0.0005, 0.0009)
    forces, min_j, state = [], [], None
    for d in depths:
        result = sim.simulate(SphereIndentation(depth=d), state)
        state = result.deformation
        forces.append(result.deformation.reaction_force_n)
        min_j.append(result.deformation.min_jacobian)
    monotonic_margin = min(np.diff(forces)) if len(forces) > 1 else forces[0]
    checks.append(Check("indentation_force_monotonic", monotonic_margin > 0,
                        float(monotonic_margin), 0.0, f"forces[N]={forces}"))
    checks.append(Check("positive_element_jacobian", min(min_j) > 0.15,
                        float(min(min_j)), 0.15, f"minimum J by depth={min_j}"))
    checks.append(Check("solver_convergence", bool(state and state.converged),
                        1.0 if state and state.converged else 0.0, 1.0,
                        "L-BFGS equilibrium termination"))
    if not quick:
        convergence_forces = []
        for n in (11, 13, 15):
            solver = MagneticSkinSimulator(
                MeshConfig(nx=n, ny=n, nz=3),
                MaterialConfig(max_iterations=600),
                MagneticConfig(cells_x=4, cells_y=4), HallConfig())
            convergence_forces.append(
                solver.mechanics.solve(SphereIndentation(depth=0.0005)).reaction_force_n)
        differences = np.abs(np.diff(convergence_forces))
        ratio = differences[1]/differences[0]
        checks.append(Check("mechanical_mesh_convergence", ratio < 0.8, float(ratio), 0.8,
                            f"force[N] at 11/13/15 nodes: {convergence_forces}"))
    return checks


def run_composite_checks() -> list[Check]:
    simulator = yan_2024_single_layer(nx=9, silicone_nz=3, film_nz=2,
                                      magnetic_cells_xy=8)
    result = simulator.simulate(SphereIndentation(depth=0.0002, radius=0.004))
    state = result.deformation
    elements, barycentric = simulator.magnetic.mapping
    mapping_error = max(float(np.max(np.abs(barycentric.sum(axis=1)-1))),
                        max(0.0, float(-barycentric.min())))
    all_film = np.all(state.element_material[elements] == "magnetic_film")
    f_error = np.max(np.abs(result.dipoles.deformation_gradients-
                            state.deformation_gradients[elements]))
    direct = dipole_field(result.dipoles.positions, result.dipoles.moments,
                          simulator.hall.config.positions)
    magpy = dipole_field_magpylib(result.dipoles.positions, result.dipoles.moments,
                                  simulator.hall.config.positions)
    field_error = np.linalg.norm(direct-magpy)/np.linalg.norm(magpy)
    return [
        Check("composite_fem_equilibrium", state.converged and state.min_jacobian > 0.15,
              state.min_jacobian, 0.15, "two material regions, shared interface, positive J"),
        Check("mechanical_to_magnetic_mapping", all_film and mapping_error < 1e-12,
              mapping_error, 1e-12, "every magnetic cell maps into a magnetic-film tetrahedron"),
        Check("magnetic_f_gradient_provenance", f_error < 1e-14, f_error, 1e-14,
              "dipole F is exactly selected from mapped film FEM elements"),
        Check("direct_vs_magpylib", field_error < 1e-8, field_error, 1e-8,
              "same point dipoles and observers"),
    ]


def run_all(output: str | Path | None = None, quick: bool = False) -> dict:
    checks = run_magnetic_checks() + run_mechanics_checks(quick) + run_composite_checks()
    report = {"passed": all(c.passed for c in checks), "checks": [asdict(c) for c in checks],
              "scope": "synthetic verification only; not experimental validation"}
    if output:
        Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
