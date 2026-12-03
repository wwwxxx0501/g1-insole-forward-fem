"""Finite-element mass-weighted POD of displacement coefficient snapshots.

The FE mass matrix, normalized by domain volume, defines the spatial L2
metric. High-order FE coefficients are not treated as pointwise node values.
Only training snapshots may be supplied to fit_pod.
"""
from dataclasses import dataclass
import numpy as np
import ngsolve as ng
from scipy.sparse import coo_matrix


def displacement_metric(model):
    u, v = model.space.TnT()
    form = ng.BilinearForm(model.space, symmetric=True)
    form += ng.InnerProduct(u, v) * ng.dx
    form.Assemble()
    rows, cols, values = form.mat.COO()
    volume = ng.Integrate(ng.CF(1), model.mesh)
    return coo_matrix((np.asarray(values) / volume, (rows, cols)),
                      shape=(model.space.ndof, model.space.ndof)).tocsr()


@dataclass
class PODBasis:
    vectors: np.ndarray  # [FE coefficients, modes], dimensionless
    reference: np.ndarray  # metres in the FE coefficient convention
    singular_values: np.ndarray
    metric: object
    training_count: int

    @property
    def rank(self):
        return self.vectors.shape[1]

    def encode(self, coefficients):
        return (np.asarray(coefficients) - self.reference) @ (self.metric @ self.vectors)

    def decode(self, q):
        return self.reference + np.asarray(q) @ self.vectors.T

    def relative_error(self, prediction, reference, floor_m=1e-8):
        delta = np.asarray(prediction) - reference
        ref = np.asarray(reference) - self.reference
        numerator = np.sqrt(max(0., float(delta @ (self.metric @ delta))))
        denominator = max(floor_m, np.sqrt(max(0., float(ref @ (self.metric @ ref)))))
        return float(numerator / denominator)

    def truncate(self, rank):
        if not 1 <= rank <= self.rank:
            raise ValueError(f"rank must be between 1 and {self.rank}")
        return PODBasis(self.vectors[:, :rank].copy(), self.reference.copy(),
                        self.singular_values.copy(), self.metric, self.training_count)


def fit_pod(model, snapshots, rank, reference=None, relative_eigenvalue_cutoff=1e-14):
    snapshots = np.asarray(snapshots, float)
    if snapshots.ndim != 2 or snapshots.shape[1] != model.space.ndof:
        raise ValueError("snapshots must have shape [samples, FE coefficients]")
    if rank < 1 or not np.all(np.isfinite(snapshots)):
        raise ValueError("positive rank and finite snapshots required")
    reference = np.zeros(model.space.ndof) if reference is None else np.asarray(reference, float)
    if reference.shape != (model.space.ndof,) or not np.all(np.isfinite(reference)):
        raise ValueError("invalid reference coefficients")
    if np.max(np.abs(snapshots[:, ~model.free]), initial=0.) > 1e-12:
        raise ValueError("training snapshots violate homogeneous essential boundaries")
    if np.max(np.abs(reference[~model.free]), initial=0.) > 1e-12:
        raise ValueError("reference violates homogeneous essential boundaries")
    metric = displacement_metric(model)
    centered = (snapshots - reference).T.copy()
    centered[~model.free] = 0.
    gram = centered.T @ (metric @ centered)
    eigenvalues, right = np.linalg.eigh(.5 * (gram + gram.T))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, right = eigenvalues[order], right[:, order]
    if eigenvalues[0] <= 0:
        raise ValueError("all training displacements are zero")
    usable = eigenvalues > eigenvalues[0] * relative_eigenvalue_cutoff
    actual_rank = min(rank, int(usable.sum()))
    singular = np.sqrt(np.maximum(eigenvalues, 0.))
    vectors = centered @ (right[:, :actual_rank] / singular[:actual_rank])
    # Correct roundoff amplified by small retained eigenvalues.
    gram_v = vectors.T @ (metric @ vectors)
    chol = np.linalg.cholesky(.5 * (gram_v + gram_v.T))
    vectors = np.linalg.solve(chol, vectors.T).T
    return PODBasis(vectors, reference.copy(), singular, metric, len(snapshots))
