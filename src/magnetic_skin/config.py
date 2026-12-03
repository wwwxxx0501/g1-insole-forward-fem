from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MeshConfig:
    size_x: float = 0.024
    size_y: float = 0.024
    thickness: float = 0.003
    nx: int = 11
    ny: int = 11
    nz: int = 3

    def __post_init__(self) -> None:
        if not all(isinstance(value, int) and not isinstance(value, bool)
                   for value in (self.nx, self.ny, self.nz)):
            raise ValueError("mesh node counts must be integers")
        if min(self.nx, self.ny) < 3 or self.nz < 2:
            raise ValueError("mesh requires nx, ny >= 3 and nz >= 2")
        dimensions = (self.size_x, self.size_y, self.thickness)
        if not all(np.isfinite(value) for value in dimensions):
            raise ValueError("mesh dimensions must be finite")
        if min(dimensions) <= 0:
            raise ValueError("mesh dimensions must be positive")


@dataclass(frozen=True)
class MaterialConfig:
    young_modulus: float = 2.0e5
    poisson_ratio: float = 0.45
    # Normal penalty modulus per gap, in Pa/m. It is integrated over the
    # top-surface nodal control area, so it is mesh-size independent.
    contact_stiffness: float = 2.0e10
    max_iterations: int = 250
    constitutive: str = "log_neo_hookean"
    volumetric_mode: str = "fbar_patch"
    contact_refinement: int = 2
    adaptive_contact: bool = True
    max_contact_refinement: int = 7
    quadrature_relative_tolerance: float = .01
    force_tolerance_n: float = 1e-5
    relative_force_tolerance: float = 2e-3

    def __post_init__(self) -> None:
        if self.constitutive not in {"stable_neo_hookean", "log_neo_hookean"}:
            raise ValueError("unknown constitutive model")
        if self.volumetric_mode not in {"element", "fbar_patch"}:
            raise ValueError("volumetric_mode must be element or fbar_patch")
        if (not isinstance(self.contact_refinement, int) or
                isinstance(self.contact_refinement, bool) or not 0 <= self.contact_refinement <= 8):
            raise ValueError("contact_refinement must be an integer in [0, 8]")
        if (not isinstance(self.adaptive_contact, bool) or
                not isinstance(self.max_contact_refinement, int) or
                isinstance(self.max_contact_refinement, bool) or
                not self.contact_refinement <= self.max_contact_refinement <= 8):
            raise ValueError("max_contact_refinement must be an integer between contact_refinement and 8")
        if not np.isfinite(self.quadrature_relative_tolerance) or self.quadrature_relative_tolerance <= 0:
            raise ValueError("quadrature tolerance must be finite and positive")
        if not all(np.isfinite(v) and v > 0 for v in
                   (self.force_tolerance_n, self.relative_force_tolerance)):
            raise ValueError("force tolerances must be finite and positive")
        values = (self.young_modulus, self.poisson_ratio, self.contact_stiffness)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("material parameters must be finite")
        if self.young_modulus <= 0:
            raise ValueError("young_modulus must be positive")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")
        if self.contact_stiffness <= 0:
            raise ValueError("contact_stiffness must be positive")
        if not isinstance(self.max_iterations, int) or isinstance(self.max_iterations, bool):
            raise ValueError("max_iterations must be a positive integer")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")

    @property
    def lame_mu(self) -> float:
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lame_lambda(self) -> float:
        e, nu = self.young_modulus, self.poisson_ratio
        return e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


@dataclass(frozen=True)
class MagneticConfig:
    remanence_t: float = 0.08
    magnetic_thickness: float = 0.0005
    cells_x: int = 12
    cells_y: int = 12
    cells_z: int = 1
    update_law: str = "push_forward"
    pattern: str = "uniform_normal"
    period_m: float = 0.006
    # Yan et al. point-dipole scale interpreted as mT*mm^3 for SI conversion.
    # The article typesets mT*mm^-3 despite calling m a dipole moment; preserve
    # that ambiguity in reports instead of treating the printed unit as SI.
    moment_scale_mt_mm3: float = 1.0
    source_mode: str = "continuous"

    def __post_init__(self) -> None:
        if self.source_mode not in {"continuous", "legacy_discrete"}:
            raise ValueError("source_mode must be continuous or legacy_discrete")
        if self.update_law not in {"rotate_only", "push_forward"}:
            raise ValueError("update_law must be rotate_only or push_forward")
        if self.pattern not in {"uniform_normal", "halbach_x"}:
            raise ValueError("pattern must be uniform_normal or halbach_x")
        if min(self.cells_x, self.cells_y, self.cells_z) < 1:
            raise ValueError("magnetic cell counts must be positive")
        if not all(isinstance(value, int) and not isinstance(value, bool)
                   for value in (self.cells_x, self.cells_y, self.cells_z)):
            raise ValueError("magnetic cell counts must be integers")
        scalars = (self.remanence_t, self.magnetic_thickness,
                   self.period_m, self.moment_scale_mt_mm3)
        if not all(np.isfinite(value) for value in scalars):
            raise ValueError("magnetic parameters must be finite")
        if self.magnetic_thickness <= 0:
            raise ValueError("magnetic_thickness must be positive")
        if self.period_m <= 0 or self.moment_scale_mt_mm3 <= 0:
            raise ValueError("magnetic period and moment scale must be positive")


@dataclass(frozen=True)
class HallConfig:
    positions: np.ndarray = field(
        default_factory=lambda: np.array(
            [[-0.006, -0.006, -0.004], [0.006, -0.006, -0.004],
             [-0.006, 0.006, -0.004], [0.006, 0.006, -0.004]], dtype=float
        )
    )
    gain: np.ndarray = field(default_factory=lambda: np.eye(3))
    bias_t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    noise_std_t: float = 0.0
    saturation_t: float | None = None
    resolution_t: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", np.array(self.positions, dtype=float, copy=True))
        object.__setattr__(self, "gain", np.array(self.gain, dtype=float, copy=True))
        object.__setattr__(self, "bias_t", np.array(self.bias_t, dtype=float, copy=True))
        if self.resolution_t is not None:
            object.__setattr__(self, "resolution_t",
                               np.array(self.resolution_t, dtype=float, copy=True))
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("Hall positions must have shape (n, 3)")
        if len(self.positions) == 0:
            raise ValueError("at least one Hall position is required")
        if self.gain.shape != (3, 3) or self.bias_t.shape != (3,):
            raise ValueError("gain must be 3x3 and bias_t must have length 3")
        if self.resolution_t is not None and self.resolution_t.shape != (3,):
            raise ValueError("resolution_t must have length 3")
        arrays = [self.positions, self.gain, self.bias_t]
        if self.resolution_t is not None:
            arrays.append(self.resolution_t)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Hall array parameters must be finite")
        if not np.isfinite(self.noise_std_t) or self.noise_std_t < 0:
            raise ValueError("noise_std_t must be finite and non-negative")
        if self.saturation_t is not None:
            if not np.isfinite(self.saturation_t) or self.saturation_t <= 0:
                raise ValueError("saturation_t must be finite and positive")
        if self.resolution_t is not None and np.any(self.resolution_t <= 0):
            raise ValueError("resolution_t values must be positive")
        # Frozen dataclasses do not make contained ndarrays immutable. Mark them
        # read-only so one experiment cannot mutate another experiment's config.
        for array in arrays:
            array.setflags(write=False)
