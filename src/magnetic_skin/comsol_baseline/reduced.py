"""Nonlinear Galerkin mechanics and energy-consistent sampled quadrature.

All geometry/mode interpolation is offline. Online residuals and tangents
are assembled directly in reduced coordinates, without global FE assembly.
The material law and analytic penalty obstacles match BaselineFEM exactly.
"""
from dataclasses import dataclass
import numpy as np
import ngsolve as ng
from .profiling import Profile
from .contact import indenters, obstacle_numpy


def _cell_rule(model, surface=False):
    c = model.config
    count = len(next(iter((model.contact_rule if surface else model.bulk_rule).values())))
    dimension = 2 if surface else 3
    n = round(count ** (1 / dimension))
    if n ** dimension != count:
        raise ValueError("only tensor-product Gauss quadrature is supported")
    x, w = np.polynomial.legendre.leggauss(n)
    grid = np.meshgrid(*([x] * dimension), indexing="ij")
    weights = np.prod(np.array(np.meshgrid(*([w] * dimension), indexing="ij")), axis=0).ravel()
    local = np.stack([g.ravel() for g in grid], axis=1)
    levels = (np.linspace(-c.width_m/2, c.width_m/2, c.nx+1) if c.domain == "full"
              else np.linspace(0., c.width_m/2, c.nx//2+1))
    points, values, ids = [], [], []
    for k in range(1 if surface else len(model.zlevels) - 1):
        for j in range(len(levels) - 1):
            for i in range(len(levels) - 1):
                lo = np.array([levels[i], levels[j]])
                hi = np.array([levels[i + 1], levels[j + 1]])
                if not surface:
                    lo = np.r_[lo, model.zlevels[k]]
                    hi = np.r_[hi, model.zlevels[k + 1]]
                p = lo + (local + 1) * (hi - lo) / 2
                if surface:
                    p = np.column_stack([p, np.full(len(p), .0005)])
                points.append(p)
                values.append(weights * np.prod((hi - lo) / 2))
                ids.append(np.full(len(p), len(points) - 1, dtype=int))
    return np.concatenate(points), np.concatenate(values), np.concatenate(ids)


def _interpolate(model, coefficients, points, gradient):
    gf = ng.GridFunction(model.space)
    gf.vec.FV().NumPy()[:] = coefficients
    mip = model.mesh(points[:, 0], points[:, 1], points[:, 2])
    cf = ng.Grad(gf) if gradient else gf
    shape = (len(points), 3, 3) if gradient else (len(points), 3)
    return np.asarray(cf(mip)).reshape(shape).copy()


@dataclass
class QuadratureData:
    points: np.ndarray
    weights: np.ndarray
    cells: np.ndarray
    reference: np.ndarray
    modes: np.ndarray

    def select(self, indices, multipliers):
        return QuadratureData(self.points[indices], self.weights[indices] * multipliers,
                              self.cells[indices], self.reference[indices], self.modes[indices])


class ReducedOperators:
    def __init__(self, model, basis):
        if basis.vectors.shape[0] != model.space.ndof:
            raise ValueError("basis and FE space differ")
        self.basis = basis
        self.config = model.config
        self.rank = basis.rank
        self.profile = Profile()
        self.n_cells = model.mesh.ne
        self.bulk = self._prepare(model, basis, False)
        self.contact = self._prepare(model, basis, True)
        self.full_bulk = self.bulk
        self.sampling_mode = "full"
        self.sample_cells = np.arange(self.n_cells)
        self.sample_weights = np.ones(self.n_cells)
        self.reference_energy_correction = 0.
        self.reference_force_correction = np.zeros(self.rank)

    @staticmethod
    def _prepare(model, basis, surface):
        p, w, cells = _cell_rule(model, surface)
        reference = _interpolate(model, basis.reference, p, not surface)
        modes = np.stack([_interpolate(model, basis.vectors[:, i], p, not surface)
                          for i in range(basis.rank)], axis=-1)
        return QuadratureData(p, w, cells, reference, np.ascontiguousarray(modes))

    def sampled(self, cells, weights, mode="all"):
        """Keep every contact point; sample all material terms or only I1 terms."""
        from copy import copy
        cells, weights = np.asarray(cells, int), np.asarray(weights, float)
        if (mode not in ("all", "i1") or cells.ndim != 1 or cells.shape != weights.shape
                or len(cells) == 0 or len(set(cells.tolist())) != len(cells)
                or np.any(cells < 0) or np.any(cells >= self.n_cells)
                or not np.all(np.isfinite(weights)) or np.any(weights < 0)):
            raise ValueError("invalid sample cells, nonnegative weights, or mode")
        result = copy(self)
        multipliers = np.zeros(self.n_cells)
        multipliers[cells] = weights
        take = np.flatnonzero(np.isin(self.full_bulk.cells, cells))
        result.bulk = self.full_bulk.select(take, multipliers[self.full_bulk.cells[take]])
        result.profile = Profile()
        result.sampling_mode = mode
        result.sample_cells, result.sample_weights = cells.copy(), weights.copy()
        if mode == "i1":
            # I1 and J stresses cancel at rest. Sampling only one part must not
            # introduce a fictitious initial load. A constant+linear energy
            # correction exactly restores reference energy and first derivative.
            zero = np.zeros(self.rank)
            full_e, full_r, _ = self._material(zero, self.full_bulk, "i1", derivatives=1)
            sampled_e, sampled_r, _ = self._material(zero, result.bulk, "i1", derivatives=1)
            result.reference_energy_correction = full_e - sampled_e
            result.reference_force_correction = full_r - sampled_r
        else:
            result.reference_energy_correction = 0.
            result.reference_force_correction = np.zeros(self.rank)
        return result

    def _material(self, q, data, part="all", derivatives=2, cell_contributions=False):
        b = data.modes
        f = np.eye(3) + data.reference + np.einsum("pijr,r->pij", b, q, optimize=True)
        cof = np.empty_like(f)
        cof[:, :, 0] = np.cross(f[:, :, 1], f[:, :, 2])
        cof[:, :, 1] = np.cross(f[:, :, 2], f[:, :, 0])
        cof[:, :, 2] = np.cross(f[:, :, 0], f[:, :, 1])
        j = np.einsum("pi,pi->p", f[:, :, 0], cof[:, :, 0])
        if not np.all(np.isfinite(f)) or np.any(j <= 0):
            raise ValueError("inverted or nonfinite sampled deformation")
        invariant = np.einsum("pij,pij->p", f, f)
        young = np.where(data.points[:, 2] > 0, 2e6, 83000.)
        mu = young / (2 * 1.49)
        lam = young * .49 / (1.49 * .02)
        mh, lh = 4 * mu / 3, lam + 5 * mu / 6
        use_i = part in ("all", "i1")
        use_j = part in ("all", "j")
        energy_density = np.zeros(len(f))
        stress = np.zeros_like(f)
        if use_i:
            energy_density += .5 * mh * (invariant - 3 - np.log((invariant + 1) / 4))
            ai = mh * (1 - 1 / (invariant + 1))
            if derivatives:
                stress += ai[:, None, None] * f
        if use_j:
            energy_density += .5 * lh * (j - 1) ** 2 - .75 * mh * (j - 1)
            aj = lh * (j - 1) - .75 * mh
            if derivatives:
                stress += aj[:, None, None] * cof
        energy = float(data.weights @ energy_density)
        if derivatives == 0:
            return energy, None, None
        per_point = np.einsum("pij,pijr->pr", stress, b, optimize=True) * data.weights[:, None]
        residual = per_point.sum(axis=0)
        if cell_contributions:
            contributions = np.zeros((self.n_cells, self.rank))
            np.add.at(contributions, data.cells, per_point)
            return contributions
        if derivatives == 1:
            return energy, residual, None
        # Directional material tangent applied to every retained mode.
        dp = np.zeros_like(b)
        if use_i:
            df = np.einsum("pij,pijr->pr", f, b, optimize=True)
            dp += ai[:, None, None, None] * b
            dp += (2 * mh / (invariant + 1) ** 2)[:, None, None, None] * f[:, :, :, None] * df[:, None, None, :]
        if use_j:
            dj = np.einsum("pij,pijr->pr", cof, b, optimize=True)
            dc = np.empty_like(b)
            for column, a, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
                dc[:, :, column, :] = (
                    np.cross(b[:, :, a, :], f[:, :, c, None], axisa=1, axisb=1, axisc=1)
                    + np.cross(f[:, :, a, None], b[:, :, c, :], axisa=1, axisb=1, axisc=1))
            dp += lh[:, None, None, None] * cof[:, :, :, None] * dj[:, None, None, :]
            dp += aj[:, None, None, None] * dc
        weighted = dp * data.weights[:, None, None, None]
        tangent = b.reshape(-1, self.rank).T @ weighted.reshape(-1, self.rank)
        return energy, residual, .5 * (tangent + tangent.T)

    def material_contributions(self, q, part="all"):
        return self._material(q, self.full_bulk, part, derivatives=1, cell_contributions=True)

    def _contact_single(self, q, depth, derivatives=2, diagnostics=False, head=None):
        data = self.contact
        position = data.points + data.reference + np.einsum("pir,r->pi", data.modes, q, optimize=True)
        head = head or indenters(self.config)[0]
        gap, grad, hess, depth_derivative = obstacle_numpy(position, depth, head, derivatives == 2 and not diagnostics)
        penetration = np.maximum(gap, 0.)
        stiffness_weights = self.config.penalty * data.weights
        energy = float(.5 * stiffness_weights @ penetration ** 2)
        if diagnostics:
            return dict(force_N=float((4 if self.config.domain == "quarter" else 1) * np.sum(stiffness_weights * penetration * depth_derivative/head.depth_scale)),
                        penetration_m=penetration, reference_penalty_traction_Pa=self.config.penalty * penetration,
                        contact_area_m2=float((4 if self.config.domain == "quarter" else 1) * data.weights @ (gap > 0)))
        if derivatives == 0:
            return energy, None, None
        active = gap > 0
        a = data.modes[active]
        dg = np.einsum("pi,pir->pr", grad[active], a, optimize=True)
        residual = dg.T @ (stiffness_weights[active] * penetration[active])
        if derivatives == 1:
            return energy, residual, None
        ha = np.einsum("pij,pjr->pir", hess[active], a, optimize=True)
        tangent = dg.T @ (stiffness_weights[active, None] * dg)
        tangent += a.reshape(-1, self.rank).T @ (
            ha * (stiffness_weights[active] * penetration[active])[:, None, None]).reshape(-1, self.rank)
        return energy, residual, .5 * (tangent + tangent.T)

    def _contact(self, q, depth, derivatives=2, diagnostics=False):
        values=[self._contact_single(q,depth,derivatives,diagnostics,h) for h in indenters(self.config)]
        if diagnostics:
            forces=[v['force_N'] for v in values]
            penetration=np.max([v['penetration_m'] for v in values],axis=0)
            return dict(force_N=sum(forces),per_head_force_N=forces,penetration_m=penetration,
                        reference_penalty_traction_Pa=np.sum([v['reference_penalty_traction_Pa'] for v in values],axis=0),
                        contact_area_m2=float((4 if self.config.domain=='quarter' else 1)*self.contact.weights@(penetration>0)))
        return tuple(sum(v[i] for v in values) if i <= derivatives else None for i in range(3))

    def evaluate(self, q, depth, derivatives=2):
        q = np.asarray(q, float)
        if q.shape != (self.rank,):
            raise ValueError("incorrect reduced-coordinate shape")
        suffix = ("energy", "residual", "tangent")[derivatives]
        with self.profile.measure("material_" + suffix):
            part = "i1" if self.sampling_mode == "i1" else "all"
            e, r, k = self._material(q, self.bulk, part, derivatives)
            self.profile.counts["bulk_point_evaluations"] += len(self.bulk.points)
            if self.sampling_mode == "i1":
                ej, rj, kj = self._material(q, self.full_bulk, "j", derivatives)
                e += ej
                if derivatives > 0:
                    r += rj
                if derivatives > 1:
                    k += kj
                self.profile.counts["bulk_point_evaluations"] += len(self.full_bulk.points)
                e += self.reference_energy_correction + self.reference_force_correction @ q
                if derivatives:
                    r += self.reference_force_correction
        with self.profile.measure("contact_" + suffix):
            ec, rc, kc = self._contact(q, depth, derivatives)
            self.profile.counts["contact_point_evaluations"] += len(self.contact.points)*len(indenters(self.config))
        return e + ec, None if derivatives == 0 else r + rc, None if derivatives < 2 else k + kc

    def diagnostics(self, q, depth):
        return self._contact(q, depth, diagnostics=True)


class ReducedSolver:
    def __init__(self, operators, residual_tol=1e-8):
        self.operators = operators
        self.q = np.zeros(operators.rank)
        self.depth = 0.
        self.residual_tol = residual_tol
        self.logs = []
        self.profile = operators.profile

    def newton(self, depth, maxit=60):
        self.profile.counts["newton_attempts"] += 1
        for iteration in range(maxit):
            energy, residual, _ = self.operators.evaluate(self.q, depth, derivatives=1)
            norm = float(np.max(np.abs(residual)))
            if norm < self.residual_tol:
                self.depth = depth
                return dict(depth_m=depth, iterations=iteration, reduced_residual_max_N=norm)
            _, _, tangent = self.operators.evaluate(self.q, depth, derivatives=2)
            self.profile.counts["newton_updates"] += 1
            with self.profile.measure("linear_solve"):
                try:
                    direction = np.linalg.solve(tangent, residual)
                except np.linalg.LinAlgError as exc:
                    raise RuntimeError("singular reduced tangent") from exc
            descent = float(residual @ direction)
            if not np.isfinite(descent) or descent <= 0:
                raise RuntimeError("non-descent reduced Newton direction")
            accepted = False
            for line_search in range(22):
                self.profile.counts["line_search_trials"] += 1
                alpha = .5 ** line_search
                trial = self.q - alpha * direction
                try:
                    candidate = self.operators.evaluate(trial, depth, derivatives=0)[0]
                except ValueError:
                    continue
                if np.isfinite(candidate) and candidate <= energy - 1e-4 * alpha * descent + 1e-16:
                    self.q[:] = trial
                    accepted = True
                    break
            if not accepted:
                raise RuntimeError("reduced line search failed")
        raise RuntimeError(f"reduced Newton iteration limit, residual {norm}")

    def advance(self, previous, target, min_step=1e-7):
        old = self.q.copy()
        try:
            self.logs.append(self.newton(target))
        except (RuntimeError, ValueError) as exc:
            self.q[:] = old
            self.depth = previous
            self.profile.counts["retries"] += 1
            self.logs.append(dict(depth_m=target, retry=True, error=str(exc)))
            if abs(target - previous) < min_step:
                raise RuntimeError(str(exc)) from exc
            middle = (previous + target) / 2
            self.advance(previous, middle, min_step)
            self.advance(middle, target, min_step)
