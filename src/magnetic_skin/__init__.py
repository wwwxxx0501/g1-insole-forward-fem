"""First-generation magnetic tactile-skin simulator."""

from .config import HallConfig, MaterialConfig, MeshConfig, MagneticConfig
from .contact import FlatPunchIndentation, SphereIndentation
from .boundary import BottomFixedBoundary
from .pipeline import MagneticSkinSimulator, SimulationResult

__all__ = [
    "HallConfig",
    "MaterialConfig",
    "MeshConfig",
    "MagneticConfig",
    "MagneticSkinSimulator",
    "SimulationResult",
    "SphereIndentation",
    "FlatPunchIndentation",
    "BottomFixedBoundary",
]
