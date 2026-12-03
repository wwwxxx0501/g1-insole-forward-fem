from dataclasses import dataclass

import numpy as np

from .config import MagneticConfig
from .mechanics import DeformationState

MU0 = 4.0e-7 * np.pi


@dataclass
class DipoleCloud:
    positions: np.ndarray
    moments: np.ndarray
    deformation_gradients: np.ndarray


def polar_rotation(f: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(f)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def transform_moment(f: np.ndarray, reference_moment: np.ndarray, law: str) -> np.ndarray:
    """Update one cell's dipole moment under a deformation gradient.

    ``push_forward`` follows Br=J^-1 F Br0. Multiplication by the current
    volume J*V0 cancels J, hence the dipole moment is F@m0.
    """
    if law == "rotate_only":
        return polar_rotation(f) @ reference_moment
    if law == "push_forward":
        return f @ reference_moment
    raise ValueError("unknown magnetic update law")


def dipole_field(positions: np.ndarray, moments: np.ndarray, observers: np.ndarray) -> np.ndarray:
    """Vectorized point-dipole field in tesla."""
    r = np.asarray(observers)[:, None, :] - np.asarray(positions)[None, :, :]
    r2 = np.sum(r * r, axis=2)
    if np.any(r2 < 1e-18):
        raise ValueError("observer cannot coincide with a dipole")
    rnorm = np.sqrt(r2)
    mdotr = np.sum(np.asarray(moments)[None, :, :] * r, axis=2)
    b = (3.0 * r * mdotr[:, :, None] / r2[:, :, None] - moments[None, :, :]) / rnorm[:, :, None]**3
    return MU0 / (4.0 * np.pi) * b.sum(axis=1)


def dipole_field_magpylib(positions: np.ndarray, moments: np.ndarray,
                          observers: np.ndarray) -> np.ndarray:
    """Reference implementation through Magpylib, imported only on demand."""
    import magpylib as magpy
    sources = magpy.Collection(*[
        magpy.misc.Dipole(position=position, moment=moment)
        for position, moment in zip(np.asarray(positions), np.asarray(moments))
    ])
    return np.asarray(sources.getB(np.asarray(observers)), dtype=float)


class MagneticLayer:
    def __init__(self, config: MagneticConfig):
        self.config = config
        self._map_elements: np.ndarray | None = None
        self._map_barycentric: np.ndarray | None = None
        self._reference_centers: np.ndarray | None = None
        self._reference_nodes: np.ndarray | None = None
        self._reference_tetrahedra: np.ndarray | None = None
        self._reference_cell_area: float | None = None

    def _build_mapping(self, state: DeformationState) -> None:
        """Map every magnetic cell centre into a reference mechanical tetrahedron."""
        m = self.config
        labels = state.element_material
        if labels is not None and np.any(labels == "magnetic_film"):
            region_elements = np.flatnonzero(labels == "magnetic_film")
        else:
            region_elements = np.arange(len(state.tetrahedra))
        region_nodes = np.unique(state.tetrahedra[region_elements])
        region_reference = state.reference_nodes[region_nodes]
        xmin, ymin, bottom_z = region_reference.min(axis=0)
        xmax, ymax, top_z = region_reference.max(axis=0)
        available_thickness = float(top_z-bottom_z)
        tolerance = max(1e-12, available_thickness*1e-9)
        if m.magnetic_thickness > available_thickness+tolerance:
            raise ValueError(
                f"magnetic_thickness={m.magnetic_thickness:g} exceeds the "
                f"mechanical magnetic region thickness={available_thickness:g}"
            )
        size_x, size_y = float(xmax-xmin), float(ymax-ymin)
        if size_x <= 0 or size_y <= 0 or available_thickness <= 0:
            raise ValueError("mechanical magnetic region must have positive 3D extent")
        dx, dy = size_x/m.cells_x, size_y/m.cells_y
        dz = m.magnetic_thickness/m.cells_z
        xs = np.linspace(xmin+dx/2, xmax-dx/2, m.cells_x)
        ys = np.linspace(ymin+dy/2, ymax-dy/2, m.cells_y)
        zs = np.linspace(top_z-m.magnetic_thickness+dz/2, top_z-dz/2, m.cells_z)
        centers = np.array([[x, y, z] for z in zs for y in ys for x in xs])
        ref_tets = state.reference_nodes[state.tetrahedra]
        origins = ref_tets[:, 0]
        dm = np.stack((ref_tets[:, 1]-origins, ref_tets[:, 2]-origins,
                       ref_tets[:, 3]-origins), axis=2)
        dm_inv = np.linalg.inv(dm)
        elements, barycentric = [], []
        for point in centers:
            local = np.einsum("eij,ej->ei", dm_inv, point-origins)
            bary = np.column_stack((1.0-local.sum(axis=1), local))
            inside = np.flatnonzero(np.min(bary, axis=1) >= -1e-9)
            if not len(inside):
                raise ValueError(f"magnetic cell {point} is outside the mechanical FEM mesh")
            # Prefer a tetrahedron explicitly labelled as magnetic film.
            if state.element_material is not None:
                film_inside = inside[state.element_material[inside] == "magnetic_film"]
                element = int(film_inside[0] if len(film_inside) else inside[0])
            else:
                element = int(inside[0])
            elements.append(element)
            barycentric.append(bary[element])
        self._reference_centers = centers
        self._map_elements = np.asarray(elements, dtype=int)
        self._map_barycentric = np.asarray(barycentric)
        self._reference_nodes = state.reference_nodes.copy()
        self._reference_tetrahedra = state.tetrahedra.copy()
        self._reference_cell_area = dx*dy

    @property
    def mapping(self) -> tuple[np.ndarray, np.ndarray]:
        if self._map_elements is None or self._map_barycentric is None:
            raise RuntimeError("mapping is built on the first deformation conversion")
        return self._map_elements.copy(), self._map_barycentric.copy()

    def from_deformation(self, state: DeformationState) -> DipoleCloud:
        m = self.config
        topology_changed = (
            self._reference_nodes is None or self._reference_tetrahedra is None or
            not np.array_equal(self._reference_nodes, state.reference_nodes) or
            not np.array_equal(self._reference_tetrahedra, state.tetrahedra)
        )
        if self._map_elements is None or topology_changed:
            self._build_mapping(state)
        assert self._map_elements is not None and self._map_barycentric is not None
        assert self._reference_centers is not None
        assert self._reference_cell_area is not None
        mapped_tets = state.tetrahedra[self._map_elements]
        positions_array = np.einsum("ea,ead->ed", self._map_barycentric, state.nodes[mapped_tets])
        fs_array = state.deformation_gradients[self._map_elements]
        positions, moments, fs = [], [], []
        for reference, pos, f in zip(self._reference_centers, positions_array, fs_array):
            if m.pattern == "uniform_normal":
                volume = self._reference_cell_area*m.magnetic_thickness/m.cells_z
                m0 = np.array([0.0, 0.0, m.remanence_t/MU0*volume])
            else:
                phase = 2.0*np.pi*reference[0]/m.period_m
                if m.source_mode == "legacy_discrete":
                    scale = m.moment_scale_mt_mm3*1e-12/MU0/m.cells_z
                else:
                    volume = self._reference_cell_area*m.magnetic_thickness/m.cells_z
                    scale = m.remanence_t/MU0*volume
                m0 = scale*np.array([np.sin(phase), 0.0, np.cos(phase)])
            moment = transform_moment(f, m0, m.update_law)
            positions.append(pos)
            moments.append(moment)
            fs.append(f)
        return DipoleCloud(np.asarray(positions), np.asarray(moments), np.asarray(fs))
