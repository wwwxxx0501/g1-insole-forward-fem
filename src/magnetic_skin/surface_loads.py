"""Reference-area (dead) surface tractions for controlled normal/shear tests.

These are prescribed loads, not a Coulomb friction or sliding contact law.
The load follows material points but its vector stays in global coordinates.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from .mechanics import CompositeNeoHookeanFEM, DeformationState, triangle_quadrature


@dataclass(frozen=True)
class TractionPatch:
    x: float
    y: float
    radius_x: float
    radius_y: float
    force_n: tuple[float, float, float]
    shape: str = 'bell'
    angle: float = 0.

    def __post_init__(self):
        if self.shape not in ('bell', 'hertz', 'flat'):
            raise ValueError('unknown traction footprint')
        if min(self.radius_x, self.radius_y) <= 0 or not np.isfinite(
                [self.x, self.y, self.radius_x, self.radius_y, self.angle, *self.force_n]).all():
            raise ValueError('invalid patch parameters')
        if len(self.force_n) != 3:
            raise ValueError('force_n must have three global components')

    def weights(self, xy):
        c, s = np.cos(self.angle), np.sin(self.angle)
        v = (xy-[self.x, self.y]) @ np.array([[c, -s], [s, c]])
        r2 = (v[:, 0]/self.radius_x)**2+(v[:, 1]/self.radius_y)**2
        if self.shape == 'flat':
            return (r2 < 1).astype(float)
        return np.maximum(1-r2, 0)**(.5 if self.shape == 'hertz' else 2)


@dataclass
class NodalSurfaceLoad:
    nodal_force_n: np.ndarray  # force ON the skin, compression negative z


def assemble_patches(mechanics, patches, refinement=3):
    """Consistent shape-function loads, normalized to each patch's given force.

    Normalization is over the intersected reference surface. Patch clipping
    therefore retains total force; it does not imply constant pressure.
    """
    bary, weight = triangle_quadrature(refinement)
    faces = mechanics._surface_triangles
    force = np.zeros_like(mechanics.reference_nodes)
    for patch in patches:
        # Integrate in bounded chunks without changing points or normalization.
        scalar = np.zeros(len(force))
        total = 0.
        for start in range(0, len(faces), 128):
            chunk = faces[start:start+128]
            points = np.einsum('qa,tai->tqi', bary, mechanics.reference_nodes[chunk])
            area = mechanics._surface_areas[start:start+128, None]*weight
            w = patch.weights(points.reshape(-1, 3)[:, :2]).reshape(area.shape)*area
            total += w.sum()
            np.add.at(scalar, chunk.ravel(), (w@bary).ravel())
        if total <= 0:
            raise ValueError('traction patch is outside surface or unresolved')
        force += scalar[:, None]/total*np.asarray(patch.force_n)
    return NodalSurfaceLoad(force)


class TractionFEM(CompositeNeoHookeanFEM):
    """Existing finite-strain FEM with an energy-consistent Neumann load."""

    def _contact_terms(self, nodes, contact, tangent=False):
        if not isinstance(contact, NodalSurfaceLoad):
            return super()._contact_terms(nodes, contact, tangent)
        load = contact.nodal_force_n
        self._max_active_separation = 0.
        energy = -float(np.sum(load*(nodes-self.reference_nodes)))
        h = csr_matrix((nodes.size, nodes.size)) if tangent else None
        return energy, -load, -load.sum(axis=0), 0., h

    def solve_load(self, load, initial=None):
        """Solve all free displacements; load cutbacks preserve positive J."""
        fext = np.asarray(load.nodal_force_n, float)
        if fext.shape != self.reference_nodes.shape or not np.isfinite(fext).all():
            raise ValueError('invalid nodal load')
        if np.any(fext[self.fixed]):
            raise ValueError('loads on fixed nodes are not supported')
        q = np.zeros(len(self.free_ids)*3)
        trace, iterations = [], 0
        success = False
        if initial is not None:
            if not np.array_equal(initial.reference_nodes, self.reference_nodes) or initial.min_jacobian <= 0:
                raise ValueError('invalid warm-start mesh')
            q = (initial.nodes-self.reference_nodes)[self.free_ids].ravel()
            q, success, status, iterations = self._newton(q, load, trace)
        if not success:
            q[:] = 0
            fraction, step = 0., .25
            while fraction < 1-1e-12:
                target = min(1., fraction+step)
                candidate, success, status, count = self._newton(
                    q.copy(), NodalSurfaceLoad(target*fext), trace)
                iterations += count
                if success:
                    q, fraction = candidate, target
                    step = min(1-fraction, step*1.5)
                else:
                    step *= .5
                    if step < 1e-3:
                        break
            success = success and fraction >= 1-1e-12
        energy, residual, reaction, _, f, _ = self._objective(q, load)
        nodes = self._unpack(q)
        _, internal = self.elastic_energy_gradient(nodes)
        bottom = internal[self.fixed].sum(axis=0)
        balance = float(np.linalg.norm(bottom+fext.sum(axis=0)))
        tolerance = self.material.force_tolerance_n+self.material.relative_force_tolerance*np.linalg.norm(reaction)
        success = bool(success and self._equilibrium(residual, reaction) and balance <= tolerance and np.linalg.det(f).min()>0)
        return DeformationState(self.reference_nodes.copy(), nodes, self.tetrahedra.copy(), f,
            float(reaction[2]), success, energy, self.element_material.copy(),
            'traction_equilibrium' if success else 'failed:'+status,
            float(np.linalg.norm(residual)), float(np.abs(residual).max(initial=0)),
            reaction, 0., iterations,
            dict(load_kind='reference_area_dead_traction', force_on_skin_n=fext.sum(axis=0).tolist(),
                 bottom_reaction_n=bottom.tolist(), balance_error_n=balance,
                 external_moment_nm=np.cross(nodes,fext).sum(axis=0).tolist(),
                 bottom_moment_nm=np.cross(nodes[self.fixed],internal[self.fixed]).sum(axis=0).tolist(),
                 trace=trace, friction_model=False))

    def solve_patches(self, patches, initial=None, max_refinement=5):
        """Check load integration and independently resolved surface changes."""
        history, previous = [], None
        for level in range(2, max_refinement+1):
            load = assemble_patches(self, patches, level)
            state = self.solve_load(load, initial)
            row = dict(level=level, converged=state.converged)
            passed = False
            if previous is not None:
                top = np.unique(self._surface_triangles)
                change = float(np.sqrt(np.mean(np.sum((state.nodes[top]-previous.nodes[top])**2,axis=1))))
                load_change = float(np.linalg.norm(load.nodal_force_n-old_load.nodal_force_n))
                tolerance = 1e-4+.005*np.linalg.norm(load.nodal_force_n)
                passed = change <= 2e-6 and load_change <= tolerance
                row.update(surface_change_m=change, nodal_load_change_n=load_change, load_tolerance_n=tolerance)
            history.append(row)
            if not state.converged or passed:
                break
            previous, initial, old_load = state, state, load
        state.converged = bool(state.converged and passed)
        if not passed:
            state.solver_status = 'traction_quadrature_limit' if state.solver_status=='traction_equilibrium' else state.solver_status
        state.diagnostics['quadrature_history'] = history
        return state
