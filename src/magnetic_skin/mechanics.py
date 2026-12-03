from dataclasses import dataclass, field
from itertools import combinations
from collections import Counter
from pathlib import Path
import hashlib

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .boundary import BottomFixedBoundary, BoundaryCondition
from .config import MaterialConfig, MeshConfig
from .contact import ContactCondition, FlatPunchIndentation, scaled_contact, contact_depth
from .constitutive import response

MODEL_VERSION = "fem-v2-stable-contact"


def require_model_version(metadata):
    if (metadata.get("model_version") != MODEL_VERSION or
            metadata.get("model_signature") != model_signature()):
        raise ValueError("Dataset/model version mismatch: regenerate with the current FEM in a new directory")


def model_signature():
    digest = hashlib.sha256()
    for name in ('mechanics.py', 'constitutive.py', 'contact.py', 'research_contacts.py',
                 'config.py', 'magnetics.py', 'presets.py'):
        digest.update((Path(__file__).parent/name).read_bytes())
    return digest.hexdigest()


def triangle_quadrature(refinement=0):
    """Positive degree-two rule on uniformly subdivided reference triangles.

    Weights sum to one (multiply by reference area). Subdivision is fixed
    during each solve, so quadrature selection cannot change its objective.
    """
    triangles = np.eye(3)[None]
    for _ in range(refinement):
        a, b, c = np.moveaxis(triangles, 1, 0)
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        triangles = np.concatenate([np.stack(v, axis=1) for v in
                                    ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    rule = np.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
    bary = np.einsum('qa,tai->tqi', rule, triangles).reshape(-1, 3)
    return bary, np.full(len(bary), 1/len(bary))


@dataclass
class DeformationState:
    reference_nodes: np.ndarray
    nodes: np.ndarray
    tetrahedra: np.ndarray
    deformation_gradients: np.ndarray
    reaction_force_n: float
    converged: bool
    energy_j: float
    element_material: np.ndarray | None = None
    solver_status: str = "not_solved"
    residual_l2_n: float = float("nan")
    residual_max_n: float = float("nan")
    contact_force_vector_n: np.ndarray | None = None
    max_penetration_m: float = float("nan")
    iterations: int = 0
    diagnostics: dict = field(default_factory=dict)
    model_version: str = MODEL_VERSION

    @property
    def min_jacobian(self) -> float:
        return float(np.min(np.linalg.det(self.deformation_gradients)))


class NeoHookeanFEM:
    """Small-strain-mesh, finite-deformation tetrahedral FEM baseline.

    The material is compressible Neo-Hookean. Replaceable contact geometry is
    integrated as a frictionless surface-quadrature penalty. The default
    boundary fully clamps the bottom nodes and can be replaced by a selector.
    """

    def __init__(self, mesh: MeshConfig, material: MaterialConfig,
                 z_levels: np.ndarray | None = None,
                 boundary: BoundaryCondition | None = None):
        self.mesh = mesh
        self.material = material
        self.z_levels = (np.linspace(-mesh.thickness, 0.0, mesh.nz) if z_levels is None
                         else np.asarray(z_levels, dtype=float))
        if (self.z_levels.ndim != 1 or len(self.z_levels) < 2 or
                not np.all(np.isfinite(self.z_levels)) or
                np.any(np.diff(self.z_levels) <= 0)):
            raise ValueError("z_levels must be a finite, strictly increasing 1D array")
        self.nz_total = len(self.z_levels)
        self.reference_nodes, self.tetrahedra = self._structured_mesh(mesh, self.z_levels)
        self.boundary = boundary or BottomFixedBoundary()
        self.fixed = np.asarray(self.boundary.fixed_nodes(self.reference_nodes), dtype=bool)
        if self.fixed.shape != (len(self.reference_nodes),):
            raise ValueError("boundary fixed_nodes must return one boolean per node")
        if not np.any(self.fixed):
            raise ValueError("boundary condition must fix at least one node")
        self.free_ids = np.flatnonzero(~self.fixed)
        self._dm_inv, self._volumes = self._precompute_tets()
        self._surface_triangles = self._top_surface_triangles()
        self.element_mu = np.full(len(self.tetrahedra), material.lame_mu)
        self.element_lambda = np.full(len(self.tetrahedra), material.lame_lambda)
        self.element_material = np.full(len(self.tetrahedra), "bulk", dtype="U16")
        self.element_stable = np.full(len(self.tetrahedra), material.constitutive == "stable_neo_hookean")
        self._shape_gradients = np.concatenate((-self._dm_inv.sum(axis=1)[:, None], self._dm_inv), axis=1)
        self._b = np.einsum('ik,eaJ->eiJak', np.eye(3), self._shape_gradients).reshape(-1, 9, 12)
        self._tet_dofs = (3*self.tetrahedra[:, :, None]+np.arange(3)).reshape(-1, 12)
        self._surface_dofs = (3*self._surface_triangles[:, :, None]+np.arange(3)).reshape(-1, 9)
        self._free_dofs = (3*self.free_ids[:, None]+np.arange(3)).ravel()
        tri = self.reference_nodes[self._surface_triangles]
        self._surface_areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
        self._set_quadrature(material.contact_refinement)
        self._penalty_scale = 1.
        # Each six-tet voxel is a patch, wholly inside one material layer.
        self._patch_nodes = np.array([np.unique(t) for t in self.tetrahedra.reshape(-1, 24)])
        self._patch_dofs = (3*self._patch_nodes[:, :, None]+np.arange(3)).reshape(-1, 24)
        self._patch_b = np.zeros((len(self.tetrahedra), 9, 24))
        for e, tet in enumerate(self.tetrahedra):
            local = np.searchsorted(self._patch_nodes[e//6], tet)
            ids = (3*local[:, None]+np.arange(3)).ravel()
            self._patch_b[e][:, ids] = self._b[e]

    def _top_surface_triangles(self) -> np.ndarray:
        faces = Counter(tuple(sorted(face)) for tet in self.tetrahedra for face in combinations(tet, 3))
        return np.array([face for face, count in faces.items() if count == 1 and
            np.all(np.abs(self.reference_nodes[list(face), 2]-self.z_levels[-1]) < 1e-12)], int)

    @staticmethod
    def _structured_mesh(c: MeshConfig, z_levels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(-c.size_x / 2, c.size_x / 2, c.nx)
        ys = np.linspace(-c.size_y / 2, c.size_y / 2, c.ny)
        zs = np.linspace(-c.thickness, 0.0, c.nz) if z_levels is None else z_levels
        nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])

        def idx(i: int, j: int, k: int) -> int:
            return k * c.ny * c.nx + j * c.nx + i

        local_tets = ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7),
                      (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7))
        tets = []
        for k in range(len(zs) - 1):
            for j in range(c.ny - 1):
                for i in range(c.nx - 1):
                    v = (idx(i, j, k), idx(i + 1, j, k),
                         idx(i, j + 1, k), idx(i + 1, j + 1, k),
                         idx(i, j, k + 1), idx(i + 1, j, k + 1),
                         idx(i, j + 1, k + 1), idx(i + 1, j + 1, k + 1))
                    tets.extend(tuple(v[q] for q in tet) for tet in local_tets)
        tets = np.asarray(tets, dtype=int)
        for n, tet in enumerate(tets):
            x = nodes[tet]
            if np.linalg.det(np.column_stack((x[1] - x[0], x[2] - x[0], x[3] - x[0]))) < 0:
                tets[n, 1], tets[n, 2] = tets[n, 2], tets[n, 1]
        return nodes, tets

    def _precompute_tets(self) -> tuple[np.ndarray, np.ndarray]:
        inv, vol = [], []
        for tet in self.tetrahedra:
            x = self.reference_nodes[tet]
            dm = np.column_stack((x[1] - x[0], x[2] - x[0], x[3] - x[0]))
            inv.append(np.linalg.inv(dm))
            vol.append(np.linalg.det(dm) / 6.0)
        return np.asarray(inv), np.asarray(vol)

    def _unpack(self, q: np.ndarray) -> np.ndarray:
        x = self.reference_nodes.copy()
        x[self.free_ids] += q.reshape(-1, 3)
        return x

    def deformation_gradients(self, nodes):
        xe = nodes[self.tetrahedra]
        return np.stack((xe[:, 1]-xe[:, 0], xe[:, 2]-xe[:, 0],
                         xe[:, 3]-xe[:, 0]), axis=2) @ self._dm_inv

    def elastic_response(self, f, tangent=False):
        if self.material.volumetric_mode == 'fbar_patch':
            return self._patch_response(f, tangent)
        return response(f, self.element_mu, self.element_lambda, self.element_stable, tangent)

    def _patch_response(self, f, tangent=False):
        # Bound tangent workspace on refined meshes. A chunk contains complete
        # six-tet patches, so no averaging or coupling is cut at its boundary.
        chunk = 6*256
        parts = [self._patch_response_batch(f[start:start+chunk], tangent,
                    self._volumes[start:start+chunk],
                    self.element_mu[start:start+chunk],
                    self.element_lambda[start:start+chunk],
                    self.element_stable[start:start+chunk],
                    self._patch_b[start:start+chunk])
                 for start in range(0, len(f), chunk)]
        return tuple(np.concatenate(values, axis=0) for values in zip(*parts))

    @staticmethod
    def _patch_response_batch(f, tangent, volumes, mu, lam, stable, patch_b):
        """Energy-consistent F-bar over each six-tet voxel (de Souza Neto 2005).

        Integrate W((J_patch/J_e)^(1/3) F_e) in reference volume. Differentiate
        the entire patch energy, including its mean-volume dependence. The
        returned P is its derivative with respect to the original F, and must
        also be used by the inverse force decoder. The tangent is patch-local.
        """
        j = np.linalg.det(f)
        if np.any(j <= 0) or not np.all(np.isfinite(f)):
            raise ValueError('inverted or nonfinite deformation gradient')
        v = volumes.reshape(-1, 6)
        total = v.sum(axis=1)

        def average(values):
            trailing = values.shape[1:]
            weighted = values.reshape(-1, 6, *trailing)*v.reshape(*v.shape, *([1]*len(trailing)))
            mean = weighted.sum(axis=1)/total.reshape(-1, *([1]*len(trailing)))
            return np.repeat(mean, 6, axis=0)

        jb = average(j)
        s = (jb/j)**(1/3)
        fb = s[:, None, None]*f
        r = response(fb, mu, lam, stable, tangent)
        w, pb = r[:2]
        invt = np.swapaxes(np.linalg.inv(f), 1, 2)
        cof = j[:, None, None]*invt
        a = s*np.sum(pb*f, axis=(1, 2))/3
        pressure = average(a)/jb
        p = s[:, None, None]*pb-a[:, None, None]*invt+pressure[:, None, None]*cof
        if not tangent:
            return w, p
        df = patch_b.transpose(0, 2, 1).reshape(-1, 24, 3, 3)
        dj = np.einsum('eij,ekij->ek', cof, df)
        djb = average(dj)
        ds = s[:, None]/3*(djb/jb[:, None]-dj/j[:, None])
        dfb = ds[:, :, None, None]*f[:, None]+s[:, None, None, None]*df
        dpb = np.einsum('eij,ekj->eki', r[2], dfb.reshape(-1, 24, 9)).reshape(-1, 24, 3, 3)
        da = (ds*np.sum(pb*f, axis=(1, 2))[:, None]+
              s[:, None]*np.einsum('ekij,eij->ek', dpb, f)+
              s[:, None]*np.einsum('eij,ekij->ek', pb, df))/3
        dinvt = -invt[:, None] @ df.swapaxes(2, 3) @ invt[:, None]
        dcof = dj[:, :, None, None]*invt[:, None]+j[:, None, None, None]*dinvt
        dpmean = average(da)/jb[:, None]-pressure[:, None]*djb/jb[:, None]
        dp = (ds[:, :, None, None]*pb[:, None]+s[:, None, None, None]*dpb-
              da[:, :, None, None]*invt[:, None]-a[:, None, None, None]*dinvt+
              dpmean[:, :, None, None]*cof[:, None]+pressure[:, None, None, None]*dcof)
        local = patch_b.transpose(0, 2, 1) @ dp.reshape(-1, 24, 9).transpose(0, 2, 1)
        local *= volumes[:, None, None]
        local = local.reshape(-1, 6, 24, 24).sum(axis=1)
        return w, p, .5*(local+local.transpose(0, 2, 1))

    def elastic_energy_gradient(self, nodes):
        w, p = self.elastic_response(self.deformation_gradients(nodes))
        local = self._volumes[:, None, None]*np.einsum('eij,eaj->eai', p, self._shape_gradients)
        gradient = np.zeros_like(nodes)
        np.add.at(gradient, self.tetrahedra.ravel(), local.reshape(-1, 3))
        return float(self._volumes @ w), gradient

    def _sparse(self, local, dofs):
        n = len(self.reference_nodes)*3
        rows = np.broadcast_to(dofs[:, :, None], local.shape).ravel()
        cols = np.broadcast_to(dofs[:, None, :], local.shape).ravel()
        return coo_matrix((local.ravel(), (rows, cols)), shape=(n, n)).tocsr()

    def _set_quadrature(self, level, contact=None, nodes=None):
        """Refine contact boundaries, freezing the rule during each equilibrium solve."""
        base = self.material.contact_refinement
        if contact is None or level <= base:
            b, w = triangle_quadrature(level)
            self._bary = np.tile(b, (len(self._surface_triangles), 1))
            self._quad_faces = np.repeat(np.arange(len(self._surface_triangles)), len(b))
            self._quad_weights = np.repeat(self._surface_areas, len(b))*np.tile(w, len(self._surface_triangles))
        else:
            nodes = self.reference_nodes if nodes is None else nodes
            triangles = self._surface_triangles
            pieces = np.broadcast_to(np.eye(3), (len(triangles), 3, 3)).copy()
            owners = np.arange(len(triangles))
            fractions = np.ones(len(owners))
            saved_b, saved_owner, saved_fraction = [], [], []
            for depth in range(level+1):
                if depth < base:
                    split = np.ones(len(owners), bool)
                elif depth == level:
                    split = np.zeros(len(owners), bool)
                else:
                    xyz = np.einsum('qab,qbi->qai', pieces, nodes[triangles[owners]])
                    mid = xyz.mean(axis=1)
                    query = np.concatenate((xyz.reshape(-1, 3), mid))
                    # Built-in obstacles have concave interior gap functions.
                    # Vertex minima are lower bounds; a tangent plane at the
                    # centroid bounds the gap above over the entire triangle.
                    # Bound each obstacle separately before taking their union.
                    lower = np.full(len(xyz), -np.inf)
                    upper = np.full(len(xyz), -np.inf)
                    flat_boundary = np.zeros(len(xyz), bool)
                    pending = list(getattr(contact, 'contacts', (contact,)))
                    while pending:
                        obstacle = pending.pop()
                        if hasattr(obstacle, 'contacts'):
                            pending.extend(obstacle.contacts)
                            continue
                        if isinstance(obstacle, FlatPunchIndentation):
                            # Resolve an entire band around the cylinder edge,
                            # including its lateral motion during Newton. A
                            # vanishingly narrow moving band can chase the edge
                            # between outer iterations instead of converging.
                            ref = np.einsum('qab,qbi->qai', pieces,
                                self.reference_nodes[triangles[owners]])[:, :, :2]
                            center_xy = ref.mean(axis=1)-[obstacle.x, obstacle.y]
                            radius = np.linalg.norm(center_xy, axis=1)
                            side_center = obstacle.radius-radius
                            side_vertex = obstacle.radius-np.linalg.norm(ref-[obstacle.x, obstacle.y], axis=2)
                            tangent_side = side_center+np.einsum('qi,qvi->qv',
                                -center_xy/np.maximum(radius[:, None], 1e-15),
                                ref-ref.mean(axis=1)[:, None]).max(axis=1)
                            margin = max(.5*obstacle.depth+5e-5,
                                float(np.linalg.norm(nodes[:, :2]-self.reference_nodes[:, :2], axis=1).max())+5e-5)
                            flat_boundary |= (side_vertex.min(axis=1) <= margin) & (tangent_side >= -margin)
                        ev = obstacle.evaluate(query, float(self.z_levels[-1]))
                        signed = ev.penetration if ev.signed_gap is None else ev.signed_gap
                        vertex = signed[:len(xyz)*3].reshape(-1, 3)
                        center = signed[len(xyz)*3:]
                        grad, _ = ev.derivatives()
                        tangent = center+np.einsum('qi,qvi->qv',
                            grad[len(xyz)*3:], xyz-mid[:, None]).max(axis=1)
                        lower = np.maximum(lower, vertex.min(axis=1))
                        upper = np.maximum(upper, tangent)
                    split = ((lower <= 0) & (upper >= 0)) | flat_boundary
                keep = ~split
                saved_b.append(pieces[keep]); saved_owner.append(owners[keep]); saved_fraction.append(fractions[keep])
                if not np.any(split):
                    break
                a, b, c = np.moveaxis(pieces[split], 1, 0)
                ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
                pieces = np.concatenate([np.stack(v, axis=1) for v in
                    ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
                owners = np.tile(owners[split], 4)
                fractions = np.tile(fractions[split]/4, 4)
            pieces = np.concatenate(saved_b)
            owners = np.concatenate(saved_owner)
            fractions = np.concatenate(saved_fraction)
            rule, _ = triangle_quadrature(0)
            self._bary = np.einsum('qa,tab->tqb', rule, pieces).reshape(-1, 3)
            self._quad_faces = np.repeat(owners, 3)
            self._quad_weights = np.repeat(fractions*self._surface_areas[owners]/3, 3)
            order = np.argsort(self._quad_faces, kind='stable')
            self._bary, self._quad_faces, self._quad_weights = (
                self._bary[order], self._quad_faces[order], self._quad_weights[order])
        counts = np.bincount(self._quad_faces, minlength=len(self._surface_triangles))
        self._quad_offsets = np.r_[0, np.cumsum(counts)]
        self._contact_pressure = np.zeros(len(self._bary))

    def _quadrature_points(self, nodes):
        return np.einsum('qa,qai->qi', self._bary, nodes[self._surface_triangles[self._quad_faces]])

    def _contact_terms(self, nodes, contact, tangent=False):
        bary = self._bary
        points = self._quadrature_points(nodes)
        evaluation = contact.evaluate(points, float(self.z_levels[-1]))
        gap = np.asarray(evaluation.penetration, float)
        dg, ddg = evaluation.derivatives()
        if (gap.shape != (len(points),) or
                dg.shape != (len(gap), 3) or ddg.shape != (len(gap), 3, 3)):
            raise ValueError('contact evaluation returned incompatible array shapes')
        if not all(np.all(np.isfinite(v)) for v in (gap, dg, ddg)) or np.any(gap < 0):
            raise ValueError('contact evaluation must be finite and penetration non-negative')
        area = self._quad_weights
        k = self.material.contact_stiffness*self._penalty_scale
        kw = k*area
        g = gap
        signed = gap if evaluation.signed_gap is None else evaluation.signed_gap
        pressure = np.maximum(self._contact_pressure+k*signed, 0)
        self._max_active_separation = float(np.maximum(-signed[pressure > 0], 0).max(initial=0))
        d = dg
        point_gradient = (area*pressure)[:, None]*d
        gradient = np.zeros_like(nodes)
        local = np.einsum('qa,qi->qai', bary, point_gradient)
        np.add.at(gradient, self._surface_triangles[self._quad_faces].ravel(), local.reshape(-1, 3))
        force = point_gradient.sum(axis=0)  # force on the rigid obstacle
        energy = .5*float(np.sum(area/k*(pressure**2-self._contact_pressure**2)))
        hessian = None
        if tangent:
            point_h = k*d[:, :, None]*d[:, None, :]+pressure[:, None, None]*ddg
            point_h *= (area*(pressure > 0))[:, None, None]
            local_h = np.zeros((len(self._surface_triangles), 9, 9))
            for t, (start, end) in enumerate(zip(self._quad_offsets[:-1], self._quad_offsets[1:])):
                b = bary[start:end]
                local_h[t] = np.einsum('qa,qij,qb->aibj', b, point_h[start:end], b, optimize=True).reshape(9, 9)
            hessian = self._sparse(local_h.reshape(-1, 9, 9), self._surface_dofs)
        return energy, gradient, force, float(g.max(initial=0)), hessian

    def _contact(self, x, contact):
        energy, gradient, force, _, _ = self._contact_terms(x, contact)
        return energy, gradient, float(force[2])

    def _energy_gradient(self, q, contact):
        nodes = self._unpack(q)
        try:
            energy, gradient = self.elastic_energy_gradient(nodes)
        except ValueError:
            # An invalid point is not a stationary point. The solver below
            # prevents these evaluations and never interprets this as success.
            return np.inf, np.full_like(q, np.nan)
        ec, gc, _ = self._contact(nodes, contact)
        return energy+ec, (gradient+gc)[self.free_ids].ravel()

    def _objective(self, q, contact, tangent=False):
        nodes = self._unpack(q)
        f = self.deformation_gradients(nodes)
        r = self.elastic_response(f, tangent)
        w, p = r[:2]
        local = self._volumes[:, None, None]*np.einsum('eij,eaj->eai', p, self._shape_gradients)
        grad = np.zeros_like(nodes)
        np.add.at(grad, self.tetrahedra.ravel(), local.reshape(-1, 3))
        ec, gc, force, penetration, hc = self._contact_terms(nodes, contact, tangent)
        grad += gc
        hessian = None
        if tangent:
            if self.material.volumetric_mode == 'fbar_patch':
                elastic_h = self._sparse(r[2], self._patch_dofs)
            else:
                local_h = self._volumes[:, None, None]*(self._b.transpose(0, 2, 1) @ r[2] @ self._b)
                elastic_h = self._sparse(local_h, self._tet_dofs)
            hessian = (elastic_h+hc)[self._free_dofs][:, self._free_dofs]
        return float(self._volumes @ w)+ec, grad[self.free_ids].ravel(), force, penetration, f, hessian

    def _equilibrium(self, gradient, force):
        tolerance = self.material.force_tolerance_n+self.material.relative_force_tolerance*np.linalg.norm(force)
        # Also bound the sum: many individually small nodal errors must not
        # silently accumulate into a large error in the decoded total force.
        return bool(np.linalg.norm(gradient) <= tolerance and
                np.linalg.norm(gradient.reshape(-1, 3).sum(axis=0)) <= tolerance)

    def _newton(self, q, contact, trace):
        energy_scale = self.material.young_modulus*float(self._volumes.sum())
        length_scale = float(self.z_levels[-1]-self.z_levels[0])
        for iteration in range(self.material.max_iterations+1):
            energy, gradient, force, penetration, f, h = self._objective(q, contact, tangent=True)
            trace.append(dict(energy_j=energy, residual_l2_n=float(np.linalg.norm(gradient)),
                              force_n=float(force[2]), min_j=float(np.linalg.det(f).min())))
            if self._equilibrium(gradient, force):
                return q, True, 'equilibrium', iteration
            if iteration == self.material.max_iterations:
                return q, False, 'iteration_limit', iteration
            # Solve in dimensionless energy/displacement units. A diagonal
            # shift makes indefinite Newton systems usable as descent models.
            gs = gradient*length_scale/energy_scale
            hs = h*(length_scale**2/energy_scale)
            shift = 0.
            step = None
            for _ in range(12):
                candidate = spsolve(hs+shift*eye(len(q), format='csr'), -gs)*length_scale
                if np.all(np.isfinite(candidate)) and gradient@candidate < 0:
                    step = candidate
                    break
                shift = max(1e-6, shift*10) if shift else max(1e-6, float(np.abs(hs.diagonal()).mean())*.001)
            if step is None:
                return q, False, 'no_descent_direction', iteration
            delta_nodes = np.zeros_like(self.reference_nodes)
            delta_nodes[self.free_ids] = step.reshape(-1, 3)
            df = self.deformation_gradients(self.reference_nodes+delta_nodes)-np.eye(3)
            # ||alpha F^-1 dF||_2 < 1 ensures I+alpha F^-1 dF cannot
            # become singular anywhere along the step. Frobenius bounds ||.||_2.
            bound = float(np.linalg.norm(np.linalg.solve(f, df), axis=(1, 2)).max())
            alpha = min(1., .9/max(bound, 1e-30))
            slope = float(gradient@step)
            accepted = False
            for _ in range(45):
                proposed = q+alpha*step
                trial_energy, trial_gradient = self._energy_gradient(proposed, contact)
                if (np.isfinite(trial_energy) and trial_energy <=
                        energy+1e-4*alpha*slope+1e-14*energy_scale):
                    q = proposed
                    accepted = True
                    break
                alpha *= .5
            if not accepted:
                return q, False, 'line_search_failed', iteration
        return q, False, 'iteration_limit', self.material.max_iterations

    def _solve_fixed_quadrature(self, contact: ContactCondition, initial: DeformationState | None = None,
                                retain_pressure=False) -> DeformationState:
        if not retain_pressure:
            self._contact_pressure.fill(0.)
            self._penalty_scale = 1.
        q = np.zeros(len(self.free_ids)*3)
        if initial is not None:
            if (initial.nodes.shape != self.reference_nodes.shape or
                    not np.array_equal(initial.reference_nodes, self.reference_nodes)):
                raise ValueError('initial deformation state belongs to a different reference mesh')
            if np.any(np.linalg.det(self.deformation_gradients(initial.nodes)) <= 0):
                raise ValueError('initial state has inverted elements')
            q = (initial.nodes-self.reference_nodes)[self.free_ids].ravel()
        trace = []
        total_iterations = 0
        success = False
        if initial is not None:
            q, success, status, count = self._newton(q, contact, trace)
            total_iterations += count
        if not success:
            # Restart from the unloaded configuration, adaptively ramping depth.
            # Failed increments are rolled back, never used as converged states.
            q = np.zeros_like(q)
            self._contact_pressure.fill(0.)
            self._penalty_scale = 1.
            fraction = 0.
            increment = min(1., .00015/max(contact_depth(contact), .00015))
            cutbacks = 0
            while fraction < 1-1e-12:
                target = min(1., fraction+increment)
                candidate, success, status, count = self._newton(q.copy(), scaled_contact(contact, target), trace)
                total_iterations += count
                if success:
                    q = candidate
                    fraction = target
                    increment = min(1-fraction, increment*1.5)
                else:
                    increment *= .5
                    cutbacks += 1
                    if increment < 1e-3 or cutbacks >= 10:
                        break
            success = success and fraction >= 1-1e-12
            if not success:
                status = 'load_continuation_failed:'+status
        # Augmented Lagrangian: finite contact stiffness with explicit gap
        # control. Hold multipliers fixed throughout each Newton solve.
        gap_tolerance = max(1e-6, .002*contact_depth(contact))
        augmentation_steps = 0
        previous_penetration = np.inf
        if success:
            for augmentation_steps in range(16):
                _, _, _, penetration, _, _ = self._objective(q, contact)
                contact_error = max(penetration, self._max_active_separation)
                if contact_error <= gap_tolerance:
                    break
                points = self._quadrature_points(self._unpack(q))
                ev = contact.evaluate(points, float(self.z_levels[-1]))
                if ev.signed_gap is None:
                    status = 'legacy_contact_without_signed_gap'
                    success = False
                    break
                self._contact_pressure = np.maximum(self._contact_pressure+
                    self.material.contact_stiffness*self._penalty_scale*
                    ev.signed_gap.reshape(self._contact_pressure.shape), 0.)
                if contact_error > .5*previous_penetration:
                    self._penalty_scale = min(1e6, 4*self._penalty_scale)
                previous_penetration = contact_error
                q, success, status, count = self._newton(q, contact, trace)
                total_iterations += count
                if not success:
                    break
        nodes = self._unpack(q)
        energy, gradient, force, penetration, f, _ = self._objective(q, contact)
        success = bool(success and self._equilibrium(gradient, force) and
                       max(penetration, self._max_active_separation) <= gap_tolerance and
                       np.linalg.det(f).min() > 0)
        if max(penetration, self._max_active_separation) > gap_tolerance:
            status = 'contact_gap_tolerance'
        return DeformationState(self.reference_nodes.copy(), nodes, self.tetrahedra.copy(), f,
            float(force[2]), success, energy, self.element_material.copy(),
            status if success else 'failed:'+status, float(np.linalg.norm(gradient)),
            float(np.abs(gradient).max(initial=0)), force, penetration, total_iterations,
            dict(trace=trace, contact_refinement=self.material.contact_refinement,
                 equilibrium_ok=self._equilibrium(gradient, force),
                 contact_ok=max(penetration, self._max_active_separation) <= gap_tolerance,
                 max_active_separation_m=self._max_active_separation,
                 geometry_ok=bool(np.linalg.det(f).min() > 0),
                 augmentation_steps=augmentation_steps, gap_tolerance_m=gap_tolerance,
                 penalty_scale=self._penalty_scale,
                 model_version=MODEL_VERSION))

    def solve(self, contact: ContactCondition, initial: DeformationState | None = None,
              *, refine_contact: bool | None = None) -> DeformationState:
        pending = [contact]
        while pending:
            obstacle = pending.pop()
            pending.extend(getattr(obstacle, 'contacts', ()))
            if getattr(obstacle, 'friction', 0) != 0:
                raise NotImplementedError('Friction requires a history-dependent tangential contact model')
        adaptive = self.material.adaptive_contact if refine_contact is None else refine_contact
        start = self.material.contact_refinement
        stop = self.material.max_contact_refinement if adaptive else start
        previous = None
        history = []
        iterations = 0
        for level in range(start, stop+1):
            if previous is not None:
                old_bary = self._bary.copy()
                old_offsets = self._quad_offsets.copy()
                old_pressure = self._contact_pressure.copy()
                old_scale = self._penalty_scale
            self._set_quadrature(level, contact, None if initial is None else initial.nodes)
            if previous is not None:
                # Multipliers are a warm start, not a transferred force label:
                # every new rule must independently satisfy equilibrium/gap.
                for t, (a, b) in enumerate(zip(self._quad_offsets[:-1], self._quad_offsets[1:])):
                    oa, ob = old_offsets[t:t+2]
                    nearest = cKDTree(old_bary[oa:ob, 1:]).query(self._bary[a:b, 1:])[1]
                    self._contact_pressure[a:b] = old_pressure[oa+nearest]
                self._penalty_scale = old_scale
            state = self._solve_fixed_quadrature(contact, initial, retain_pressure=previous is not None)
            iterations += state.iterations
            record = dict(level=level, force_n=state.reaction_force_n, equilibrium=state.converged,
                          quadrature_points=len(self._bary))
            passed = False
            if previous is not None:
                change = np.linalg.norm(state.contact_force_vector_n-previous.contact_force_vector_n)
                tolerance = .001+self.material.quadrature_relative_tolerance*np.linalg.norm(state.contact_force_vector_n)
                surface = np.unique(self._surface_triangles)
                displacement_change = float(np.sqrt(np.mean(np.sum(
                    (state.nodes[surface]-previous.nodes[surface])**2, axis=1))))
                record.update(force_change_n=float(change), force_tolerance_n=float(tolerance),
                              surface_change_m=displacement_change)
                passed = change <= tolerance and displacement_change <= 5e-6
                if state.reaction_force_n == 0 and contact_depth(contact) > 0:
                    # Two quadrature rules can both miss a sub-cell contact.
                    # Keep refining instead of calling two zeros convergence.
                    passed = False
            history.append(record)
            if not state.converged or passed or not adaptive:
                break
            # A zero-load state has exactly zero contact energy on any rule.
            if contact_depth(contact) == 0 and state.reaction_force_n == 0 and state.max_penetration_m == 0:
                passed = True
                break
            previous, initial = state, state
        state.iterations = iterations
        state.diagnostics.update(contact_refinement=level, quadrature_history=history,
                                 quadrature_checked=adaptive, quadrature_ok=passed if adaptive else None)
        if adaptive and state.converged and not passed:
            state.converged = False
            state.solver_status = 'contact_quadrature_limit'
        return state


class CompositeNeoHookeanFEM(NeoHookeanFEM):
    """Conforming two-material FEM for silicone plus magnetic composite film."""

    def __init__(self, mesh: MeshConfig, silicone: MaterialConfig,
                 magnetic_film: MaterialConfig, film_thickness: float = 0.0005,
                 film_nz: int = 3, boundary: BoundaryCondition | None = None):
        if silicone.volumetric_mode != magnetic_film.volumetric_mode:
            raise ValueError('both materials must use the same volumetric discretization')
        if not isinstance(film_nz, int) or isinstance(film_nz, bool):
            raise ValueError("film_nz must be an integer >= 2")
        if film_nz < 2 or not np.isfinite(film_thickness) or film_thickness <= 0:
            raise ValueError("film_nz must be >=2 and film thickness positive")
        silicone_z = np.linspace(-mesh.thickness, 0.0, mesh.nz)
        film_z = np.linspace(0.0, film_thickness, film_nz)[1:]
        super().__init__(mesh, silicone, np.concatenate((silicone_z, film_z)), boundary)
        self.silicone_material = silicone
        self.film_material = magnetic_film
        self.film_thickness = film_thickness
        self.film_nz = film_nz
        centroids_z = self.reference_nodes[self.tetrahedra, 2].mean(axis=1)
        film = centroids_z > 0.0
        self.element_mu[film] = magnetic_film.lame_mu
        self.element_lambda[film] = magnetic_film.lame_lambda
        self.element_material[:] = "silicone"
        self.element_material[film] = "magnetic_film"
        self.element_stable[film] = magnetic_film.constitutive == "stable_neo_hookean"
