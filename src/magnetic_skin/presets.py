"""Reproducible parameter sets tied to published sensor configurations."""

import numpy as np

from .config import HallConfig, MagneticConfig, MaterialConfig, MeshConfig
from .pipeline import MagneticSkinSimulator
from .mechanics import CompositeNeoHookeanFEM


def yan_2024_single_layer(nx: int = 11, silicone_nz: int = 3, film_nz: int = 3,
                          film_young_modulus: float = 2.0e6,
                          magnetic_cells_xy: int = 20,
                          constitutive: str = "log_neo_hookean",
                          volumetric_mode: str = "fbar_patch",
                          contact_refinement: int = 2) -> MagneticSkinSimulator:
    """One x-z Halbach film on the 15 mm square Dragon Skin taxel.

    Paper values: 15x15 mm sensing area, 3 mm Dragon Skin 20 at
    E=337.86 kPa, 0.5 mm film, T=6 mm, M0=1 (paper convention),
    MLX90393 at GAIN_SEL=5 and RES_XYZ=0. Poisson ratio (0.49), the
    centered Hall depth, contact penalty, and interpreting the dimensionally
    inconsistent printed M0 unit as mT*mm^3 are simulation assumptions.
    """
    mesh = MeshConfig(size_x=0.015, size_y=0.015, thickness=0.003,
                      nx=nx, ny=nx, nz=silicone_nz)
    material = MaterialConfig(young_modulus=337.86e3, poisson_ratio=0.49,
                              contact_stiffness=3.0e10, max_iterations=200,
                              constitutive=constitutive, volumetric_mode=volumetric_mode,
                              contact_refinement=contact_refinement)
    film_material = MaterialConfig(young_modulus=film_young_modulus, poisson_ratio=0.49,
                                   contact_stiffness=3.0e10, max_iterations=200,
                                   constitutive=constitutive, volumetric_mode=volumetric_mode,
                                   contact_refinement=contact_refinement)
    mechanics = CompositeNeoHookeanFEM(mesh, material, film_material,
                                       film_thickness=0.0005, film_nz=film_nz)
    # Continuous source calibrated to the old 20x20 nominal discretization.
    # Refining magnetic cells now preserves total reference moment magnitude.
    magnetic = MagneticConfig(remanence_t=400*1e-12/(.015*.015*.0005),
                              magnetic_thickness=0.0005, cells_x=magnetic_cells_xy,
                              cells_y=magnetic_cells_xy, cells_z=max(1, film_nz-1),
                              update_law="push_forward", pattern="halbach_x",
                              period_m=0.006, moment_scale_mt_mm3=1.0)
    hall = HallConfig(
        positions=np.array([[0.0, 0.0, -0.00325]]),
        saturation_t=0.05,
        resolution_t=np.array([0.25e-6, 0.25e-6, 0.403e-6]),
    )
    return MagneticSkinSimulator(magnetic=magnetic, hall=hall, mechanics=mechanics)
