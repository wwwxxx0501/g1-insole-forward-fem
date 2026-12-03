from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import HallConfig, MagneticConfig, MaterialConfig, MeshConfig
from .contact import ContactCondition
from .hall import HallArray
from .magnetics import DipoleCloud, MagneticLayer, dipole_field
from .mechanics import DeformationState, NeoHookeanFEM


@dataclass
class SimulationResult:
    deformation: DeformationState
    dipoles: DipoleCloud
    magnetic_field_t: np.ndarray
    hall_output_t: np.ndarray


class MechanicsModel(Protocol):
    """Standard deformation-module output consumed by the magnetic layer."""

    def solve(self, contact: ContactCondition,
              initial: DeformationState | None = None) -> DeformationState:
        """Return reference/current meshes and element deformation gradients."""


class MagneticSkinSimulator:
    def __init__(self, mesh: MeshConfig | None = None, material: MaterialConfig | None = None,
                 magnetic: MagneticConfig | None = None, hall: HallConfig | None = None,
                 mechanics: MechanicsModel | None = None):
        if mechanics is None:
            self.mechanics = NeoHookeanFEM(mesh or MeshConfig(), material or MaterialConfig())
        else:
            mechanics_mesh = getattr(mechanics, "mesh", None)
            if mesh is not None and mechanics_mesh is not None and mesh != mechanics_mesh:
                raise ValueError("mesh and mechanics.mesh must match when both are provided")
            self.mechanics = mechanics
        self.magnetic = MagneticLayer(magnetic or MagneticConfig())
        self.hall = HallArray(hall or HallConfig())

    def simulate(self, contact: ContactCondition, initial: DeformationState | None = None,
                 rng: np.random.Generator | None = None) -> SimulationResult:
        deformation = self.mechanics.solve(contact, initial)
        dipoles = self.magnetic.from_deformation(deformation)
        field = dipole_field(dipoles.positions, dipoles.moments, self.hall.config.positions)
        return SimulationResult(deformation, dipoles, field, self.hall.read(field, rng))
