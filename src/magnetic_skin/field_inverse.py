"""Training-only displacement POD and contact-independent magnetic inversion.

The reduced coordinates describe every mechanical node, with the reference
bottom boundary held fixed. They do not encode an indenter's geometry, count,
position, or trajectory. This is a kinematic inverse model: an admissible
reconstruction need not satisfy mechanical equilibrium or a contact law.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .magnetics import MU0, dipole_field
from .mechanics import DeformationState, NeoHookeanFEM
from .pipeline import MagneticSkinSimulator


@dataclass
class FieldEstimate:
    """One inversion result; the force is a constitutive bottom-reaction estimate.

    ``success`` requires optimizer convergence and positive element Jacobians.
    If the optimizer ends in an inverted state, the best visited state above
    the Jacobian floor is returned with ``success=False``. A small Hall
    residual alone does not establish displacement or force accuracy.
    """

    coefficients: np.ndarray
    displacement_m: np.ndarray
    predicted_delta_t: np.ndarray
    residual_rmse_t: float
    min_jacobian: float
    reaction_force_n: float
    nfev: int
    success: bool


class ReducedFieldModel:
    """A POD displacement space with the simulator's exact dipole forward map.

    Parameters
    ----------
    simulator:
        Simulator containing a Neo-Hookean FEM (including its composite
        subclass), fixed Hall positions, and the ``push_forward`` magnetic law.
    displacement_snapshots_m:
        Training data of shape ``(samples, nodes, 3)`` in metres, relative to
        the FEM reference nodes. Validation/test snapshots must be excluded.
    rank:
        Maximum retained centered POD rank. Numerically null modes are
        removed. Coefficients have unit training sample variance, so a unit
        coordinate step is one training standard deviation of that POD mode.

    ``basis_displacement_m`` has shape ``(rank, nodes, 3)`` and already includes
    these standard-deviation scales. ``predict_field_t`` returns physical
    magnetic fields, before Hall gain/bias, clipping, or quantization. Supply
    calibrated, baseline-subtracted observations to ``fit_delta_field``.
    """

    def __init__(self, simulator: MagneticSkinSimulator,
                 displacement_snapshots_m: np.ndarray, rank: int = 12):
        if not isinstance(simulator.mechanics, NeoHookeanFEM):
            raise TypeError("ReducedFieldModel requires a NeoHookeanFEM mechanics model")
        if simulator.magnetic.config.update_law != "push_forward":
            raise ValueError("ReducedFieldModel currently requires the push_forward law")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError("rank must be a positive integer")
        self.mechanics = simulator.mechanics
        self.reference_nodes = self.mechanics.reference_nodes.copy()
        self.tetrahedra = self.mechanics.tetrahedra.copy()
        self.fixed_node_mask = self.mechanics.fixed.copy()
        self.observers_m = simulator.hall.config.positions.copy()
        snapshots = np.asarray(displacement_snapshots_m, dtype=float)
        if (snapshots.ndim != 3 or snapshots.shape[1:] != self.reference_nodes.shape
                or len(snapshots) < 2 or not np.all(np.isfinite(snapshots))):
            raise ValueError("snapshots must be finite (samples>=2, nodes, 3) displacements")
        if np.max(np.abs(snapshots[:, self.fixed_node_mask])) > 1e-10:
            raise ValueError("training snapshots must preserve the FEM fixed boundary")
        snapshots = snapshots.copy()
        snapshots[:, self.fixed_node_mask] = 0.0
        self.mean_displacement_m = snapshots.mean(axis=0)
        centered = (snapshots - self.mean_displacement_m).reshape(len(snapshots), -1)
        _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
        threshold = max(float(singular[0]) * 1e-10, 1e-14)
        self.rank = min(rank, int(np.count_nonzero(singular > threshold)))
        if self.rank == 0:
            raise ValueError("training snapshots have no nonzero displacement variation")
        self.coefficient_scales_m = singular[:self.rank] / np.sqrt(len(snapshots)-1)
        self._unit_components = vectors[:self.rank]
        self.basis_displacement_m = (
            self._unit_components * self.coefficient_scales_m[:, None]
        ).reshape(self.rank, *self.reference_nodes.shape)
        # Exact zeros avoid carrying SVD roundoff into a clamped boundary.
        self.basis_displacement_m[:, self.fixed_node_mask] = 0.0
        self.explained_variance_ratio = singular[:self.rank]**2 / np.sum(singular**2)
        self.surface_node_ids = np.flatnonzero(np.isclose(
            self.reference_nodes[:, 2], self.reference_nodes[:, 2].max(),
            rtol=0.0, atol=1e-12,
        ))
        self._mean_f = np.eye(3)[None] + self._displacement_gradients(self.mean_displacement_m)
        self._basis_f = np.moveaxis(np.stack([
            self._displacement_gradients(mode) for mode in self.basis_displacement_m
        ]), 0, -1)

        reference_state = DeformationState(
            self.reference_nodes, self.reference_nodes.copy(), self.tetrahedra,
            np.broadcast_to(np.eye(3), (len(self.tetrahedra), 3, 3)).copy(),
            0.0, True, 0.0, self.mechanics.element_material.copy(),
        )
        cloud = simulator.magnetic.from_deformation(reference_state)
        elements, barycentric = simulator.magnetic.mapping
        mapped_tets = self.tetrahedra[elements]
        self._mean_positions = cloud.positions + np.einsum(
            "ea,ead->ed", barycentric, self.mean_displacement_m[mapped_tets],
        )
        self._position_modes = np.einsum(
            "ea,kead->edk", barycentric, self.basis_displacement_m[:, mapped_tets],
        )
        self._mean_moments = np.einsum("eij,ej->ei", self._mean_f[elements], cloud.moments)
        self._moment_modes = np.einsum("eijk,ej->eik", self._basis_f[elements], cloud.moments)
        self.baseline_field_t = dipole_field(cloud.positions, cloud.moments, self.observers_m)

    def _displacement_gradients(self, displacement: np.ndarray) -> np.ndarray:
        ue = displacement[self.tetrahedra]
        du = np.stack((ue[:, 1]-ue[:, 0], ue[:, 2]-ue[:, 0], ue[:, 3]-ue[:, 0]), axis=2)
        return du @ self.mechanics._dm_inv

    def _coefficients(self, coefficients: np.ndarray, batched: bool = False) -> np.ndarray:
        array = np.asarray(coefficients, dtype=float)
        if ((array.ndim < 1 if batched else array.ndim != 1)
                or array.shape[-1] != self.rank or not np.all(np.isfinite(array))):
            raise ValueError(f"coefficients must be finite with final dimension {self.rank}")
        return array

    def encode(self, displacement_m: np.ndarray) -> np.ndarray:
        """Orthogonally project node displacements to standardized coordinates.

        Arbitrary leading batch dimensions are supported. Projection error is
        the POD representation floor, which is unavailable to a real inverse
        estimator and should be evaluated separately using held-out truth.
        """
        displacement = np.asarray(displacement_m, dtype=float)
        if (displacement.shape[-2:] != self.reference_nodes.shape
                or not np.all(np.isfinite(displacement))):
            raise ValueError("displacement must be finite with final shape (nodes, 3)")
        centered = (displacement-self.mean_displacement_m).reshape(*displacement.shape[:-2], -1)
        return (centered @ self._unit_components.T) / self.coefficient_scales_m

    def decode(self, coefficients: np.ndarray) -> np.ndarray:
        """Reconstruct every node's displacement in metres, including fixed zeros."""
        coefficients = self._coefficients(coefficients, batched=True)
        return self.mean_displacement_m + np.einsum("...k,knd->...nd", coefficients,
                                                   self.basis_displacement_m)

    def deformation_gradients(self, coefficients: np.ndarray) -> np.ndarray:
        """Return the constant 3x3 deformation gradient of every tetrahedron."""
        coefficients = self._coefficients(coefficients)
        return self._mean_f + np.einsum("eijk,k->eij", self._basis_f, coefficients)

    def predict_field_t(self, coefficients: np.ndarray) -> np.ndarray:
        """Compute the exact cached push-forward field, without a FEM solve."""
        coefficients = self._coefficients(coefficients)
        positions = self._mean_positions + np.einsum("eik,k->ei", self._position_modes, coefficients)
        moments = self._mean_moments + np.einsum("eik,k->ei", self._moment_modes, coefficients)
        return dipole_field(positions, moments, self.observers_m)

    def predict_delta_field_t(self, coefficients: np.ndarray) -> np.ndarray:
        """Return magnetic-field changes relative to the undeformed reference."""
        return self.predict_field_t(coefficients) - self.baseline_field_t

    def field_jacobian_t(self, coefficients: np.ndarray) -> np.ndarray:
        """Analytic derivative dB/dc with shape (Hall positions, 3, rank).

        Both magnetic-source movement and push-forward moment changes are
        differentiated. This is also the derivative of the baseline delta.
        """
        coefficients = self._coefficients(coefficients)
        positions = self._mean_positions + np.einsum("eik,k->ei", self._position_modes, coefficients)
        moments = self._mean_moments + np.einsum("eik,k->ei", self._moment_modes, coefficients)
        # Differentiate the 3x3 dipole tensors before contracting mode axes.
        # This avoids Hall x source x rank temporaries at high quadrature order.
        jac = np.zeros((len(self.observers_m), 3, self.rank))
        identity = np.eye(3)
        for start in range(0, len(positions), 4096):
            stop = start+4096
            r = self.observers_m[:, None, :] - positions[None, start:stop]
            m = moments[start:stop]
            r2 = np.sum(r*r, axis=-1)
            if np.any(r2 < 1e-18):
                raise ValueError("observer cannot coincide with a dipole")
            inv3, inv5, inv7 = r2**-1.5, r2**-2.5, r2**-3.5
            mdotr = np.einsum('oei,ei->oe', r, m)
            rr = r[..., :, None]*r[..., None, :]
            db_dm = 3*rr*inv5[..., None, None]-identity*inv3[..., None, None]
            db_dr = 3*(r[..., :, None]*m[None, :, None, :]
                       + m[None, :, :, None]*r[..., None, :]
                       + identity*mdotr[..., None, None])*inv5[..., None, None]
            db_dr -= 15*rr*(mdotr*inv7)[..., None, None]
            jac += np.einsum('oeij,ejk->oik', db_dm, self._moment_modes[start:stop], optimize=True)
            jac -= np.einsum('oeij,ejk->oik', db_dr, self._position_modes[start:stop], optimize=True)
        return MU0/(4*np.pi)*jac

    def surface_displacement(self, coefficients: np.ndarray) -> np.ndarray:
        """Return top-surface node displacements in metres, also for batches."""
        return self.decode(coefficients)[..., self.surface_node_ids, :]

    def min_jacobian(self, coefficients: np.ndarray) -> float:
        """Return minimum det(F); nonpositive values indicate inverted elements."""
        return float(np.min(np.linalg.det(self.deformation_gradients(coefficients))))

    def _jacobian_values_and_derivative(self, coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = self.deformation_gradients(coefficients)
        # The cofactor formula also works on singular/inverted trial states.
        cofactor = np.stack((np.cross(f[:, :, 1], f[:, :, 2]),
                             np.cross(f[:, :, 2], f[:, :, 0]),
                             np.cross(f[:, :, 0], f[:, :, 1])), axis=2)
        return np.linalg.det(f), np.einsum("eij,eijk->ek", cofactor, self._basis_f)

    def elastic_nodal_force_n(self, coefficients: np.ndarray) -> np.ndarray:
        """Assemble d(elastic energy)/dx at all nodes using first Piola stress.

        The sign follows FEM internal force (the energy gradient). No contact
        parameters are needed. Constitutive stress is undefined when det(F)
        is nonpositive, in which case this method raises ``ValueError``.
        """
        f = self.deformation_gradients(coefficients)
        determinant = np.linalg.det(f)
        if np.any(determinant <= 0):
            raise ValueError("elastic force is undefined for inverted elements")
        _, p = self.mechanics.elastic_response(f)
        h = self.mechanics._volumes[:, None, None] * (
            p @ np.swapaxes(self.mechanics._dm_inv, 1, 2)
        )
        forces = np.zeros_like(self.reference_nodes)
        for i in range(3):
            np.add.at(forces, self.tetrahedra[:, i+1], h[:, :, i])
        np.add.at(forces, self.tetrahedra[:, 0], -h.sum(axis=2))
        return forces

    def reaction_force_n(self, coefficients: np.ndarray) -> float:
        """Estimate normal force from the summed fixed-node elastic reaction.

        Compression is positive. This equals the contact normal force only
        for an equilibrated state under the same constitutive parameters and
        boundary conditions. POD reconstructions can violate equilibrium;
        derivative-sensitive force error must therefore be measured directly.
        """
        return float(self.elastic_nodal_force_n(coefficients)[self.fixed_node_mask, 2].sum())

    def interior_force_residual_n(self, coefficients: np.ndarray) -> float:
        """Return L2 internal-force imbalance at free nodes below the surface.

        These nodes have no applied contact force in the existing simulator.
        A nonzero residual diagnoses lack of mechanical equilibrium, although
        its absolute value depends on mesh resolution.
        """
        interior = ~self.fixed_node_mask.copy()
        interior[self.surface_node_ids] = False
        return float(np.linalg.norm(self.elastic_nodal_force_n(coefficients)[interior]))

    def deformation_state(self, coefficients: np.ndarray) -> DeformationState:
        """Package a reconstructed state for checking the original forward map.

        ``converged=False`` marks that no mechanical equilibrium solve took
        place. The reported energy and reaction use the same Neo-Hookean law.
        """
        f = self.deformation_gradients(coefficients)
        determinant = np.linalg.det(f)
        if np.any(determinant <= 0):
            raise ValueError("deformation state contains inverted elements")
        density, _ = self.mechanics.elastic_response(f)
        return DeformationState(
            self.reference_nodes.copy(), self.reference_nodes+self.decode(coefficients),
            self.tetrahedra.copy(), f, self.reaction_force_n(coefficients), False,
            float(self.mechanics._volumes @ density), self.mechanics.element_material.copy(),
        )

    def fit_delta_field(self, observed_delta_t: np.ndarray, noise_std_t: float | np.ndarray = 1e-6,
                        prior_weight: float = 0.1, initial: np.ndarray | None = None,
                        previous: np.ndarray | None = None, temporal_weight: float = 0.0,
                        max_nfev: int = 60, jacobian_floor: float = 0.05,
                        barrier_weight: float = 1000.0,
                        prior_center: np.ndarray | None = None) -> FieldEstimate:
        """Fit calibrated Hall deltas with Gaussian POD and optional time priors.

        The objective is the squared noise-normalized magnetic residual plus
        ``prior_weight * ||c-prior_center||² + temporal_weight * ||c-previous||²`` and a
        hinge penalty below ``jacobian_floor``. Noise is in tesla and must be
        positive; an array can specify heteroscedastic channel uncertainties.
        The weights multiply squared standardized coordinates, not metres.
        ``initial`` and ``prior_center`` can be a learned prediction;
        ``previous`` uses only a past estimate. The default prior is centered
        at zero (the training mean), and the default initial state is zero.

        A feasible visited state is retained to prevent an inverted final
        reconstruction. The Jacobian penalty is a local safeguard, not a
        global injectivity guarantee or a mechanical equilibrium constraint.
        """
        observed = np.asarray(observed_delta_t, dtype=float)
        if observed.shape != self.baseline_field_t.shape or not np.all(np.isfinite(observed)):
            raise ValueError("observed_delta_t must be finite with shape (Hall positions, 3)")
        noise = np.broadcast_to(np.asarray(noise_std_t, dtype=float), observed.shape).ravel()
        if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
            raise ValueError("noise_std_t must be positive and finite")
        if not all(np.isfinite(v) and v >= 0 for v in (prior_weight, temporal_weight, barrier_weight)):
            raise ValueError("regularization weights must be finite and nonnegative")
        if not np.isfinite(jacobian_floor) or jacobian_floor <= 0:
            raise ValueError("jacobian_floor must be positive and finite")
        if temporal_weight and previous is None:
            raise ValueError("previous coefficients are required with temporal regularization")
        previous = np.zeros(self.rank) if previous is None else self._coefficients(previous)
        prior_center = np.zeros(self.rank) if prior_center is None else self._coefficients(prior_center)
        initial = np.zeros(self.rank) if initial is None else self._coefficients(initial).copy()
        if self.min_jacobian(np.zeros(self.rank)) < jacobian_floor:
            raise ValueError("training mean is below the requested Jacobian floor")
        # A learned initial guess may be inverted. Shrink towards the feasible
        # training mean, without ever consulting the unknown contact or truth.
        for _ in range(60):
            if self.min_jacobian(initial) >= jacobian_floor:
                break
            initial *= .5
        prior_scale, temporal_scale = np.sqrt(prior_weight), np.sqrt(temporal_weight)
        barrier_scale = barrier_weight / np.sqrt(len(self.tetrahedra))
        best_coefficients = initial.copy()
        best_cost = np.inf
        cache: dict = {}

        def evaluate(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal best_coefficients, best_cost
            if "coefficients" in cache and np.array_equal(coefficients, cache["coefficients"]):
                return cache["residual"], cache["jacobian"]
            magnetic = (self.predict_delta_field_t(coefficients)-observed).ravel()/noise
            magnetic_jac = self.field_jacobian_t(coefficients).reshape(-1, self.rank)/noise[:, None]
            determinants, determinant_jac = self._jacobian_values_and_derivative(coefficients)
            residual = np.concatenate((magnetic, prior_scale*(coefficients-prior_center),
                                       temporal_scale*(coefficients-previous),
                                       barrier_scale*np.maximum(jacobian_floor-determinants, 0)))
            jacobian = np.vstack((magnetic_jac, prior_scale*np.eye(self.rank),
                                  temporal_scale*np.eye(self.rank),
                                  -barrier_scale*determinant_jac*(determinants < jacobian_floor)[:, None]))
            cost = float(residual @ residual)
            if np.min(determinants) >= jacobian_floor and cost < best_cost:
                best_cost, best_coefficients = cost, coefficients.copy()
            cache.update(coefficients=coefficients.copy(), residual=residual, jacobian=jacobian)
            return residual, jacobian

        fit = least_squares(lambda c: evaluate(c)[0], initial, jac=lambda c: evaluate(c)[1],
                            max_nfev=max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        valid = self.min_jacobian(fit.x) >= jacobian_floor
        coefficients = fit.x if valid else best_coefficients
        prediction = self.predict_delta_field_t(coefficients)
        return FieldEstimate(
            coefficients.copy(), self.decode(coefficients), prediction,
            float(np.sqrt(np.mean((prediction-observed)**2))), self.min_jacobian(coefficients),
            self.reaction_force_n(coefficients), int(fit.nfev), bool(fit.success and valid),
        )
