"""Explicit 5x5 MLX90393 study assumptions, independent of historical presets."""
from dataclasses import replace
from pathlib import Path
import hashlib
import numpy as np
from .config import MeshConfig, MaterialConfig, MagneticConfig, HallConfig
from .surface_loads import TractionFEM
from .pipeline import MagneticSkinSimulator
from .mechanics import model_signature

STUDY_VERSION = 'pcb-surface-v1'


def study_signature():
    h = hashlib.sha256(model_signature().encode())
    for name in ('pcb_study.py', 'surface_loads.py', 'surface_inverse.py'):
        h.update((Path(__file__).parent/name).read_bytes())
    return h.hexdigest()


def pcb_layout(pitch_mm=7.):
    if not np.isfinite(pitch_mm) or pitch_mm < 7:
        raise ValueError('Hall center spacing must be at least 7 mm')
    return dict(name=f'magnetic_skin_5x5_{pitch_mm:g}mm',
        rules=dict(min_sensor_spacing_mm=7.), mold=dict(inner_margin_mm=4.),
        sensors=[dict(id=f'H{j*5+i+1:02}', x_mm=(i-2)*pitch_mm,
                      y_mm=(j-2)*pitch_mm, rotation_deg=0.) for j in range(5) for i in range(5)])


def make_study_simulator(period_mm=3., nx=17, cells=72, pitch_mm=7., hall_z_m=-.00325,
                         remanence_t=400e-12/(.015*.015*.0005), silicone_nz=3):
    if period_mm not in (3., 5.):
        raise ValueError('study periods are 3 and 5 mm')
    layout = pcb_layout(pitch_mm)
    size = (4*pitch_mm+8)*1e-3
    mesh = MeshConfig(size_x=size,size_y=size,thickness=.003,nx=nx,ny=nx,nz=silicone_nz)
    material = MaterialConfig(young_modulus=337860.,poisson_ratio=.49,max_iterations=150)
    mechanics = TractionFEM(mesh,material,replace(material,young_modulus=2e6),film_thickness=.0005,film_nz=3)
    positions = np.array([[s['x_mm']*1e-3,s['y_mm']*1e-3,hall_z_m] for s in layout['sensors']])
    magnetic = MagneticConfig(remanence_t=remanence_t,magnetic_thickness=.0005,
        cells_x=cells,cells_y=cells,cells_z=2,pattern='halbach_x',period_m=period_mm*1e-3,update_law='push_forward')
    hall = HallConfig(positions=positions,resolution_t=np.array([.250,.250,.403])*1e-6,
        noise_std_t=.1e-6,saturation_t=.008)
    return MagneticSkinSimulator(mechanics=mechanics,magnetic=magnetic,hall=hall)
