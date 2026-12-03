"""Offline greedy nonnegative fitting of reduced element contributions."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls


@dataclass
class SamplingRule:
    cells: np.ndarray
    weights: np.ndarray
    relative_training_error: float
    training_state_count: int
    part: str


def training_coordinates(basis, snapshots, seed=17, perturbations=1):
    """Include projected equilibria and off-equilibrium modal perturbations.

    Scales and random directions depend only on the supplied training set.
    """
    coordinates = basis.encode(snapshots)
    scale = np.maximum(np.std(coordinates, axis=0), 1e-8)
    rng = np.random.default_rng(seed)
    states = [np.zeros(basis.rank), *coordinates]
    for q in coordinates:
        for _ in range(perturbations):
            states.append(q + .03 * scale * rng.normal(size=basis.rank))
    return np.array(states)


def contribution_matrix(operators, coordinates, part="all"):
    if part not in ("all", "i1"):
        raise ValueError("sample either the complete energy or its I1 part")
    blocks = []
    accepted = 0
    for q in coordinates:
        try:
            contribution = operators.material_contributions(q, part=part).T
        except ValueError:
            continue  # reject inverted *training perturbations*, never a test case
        total = contribution.sum(axis=1)
        scale = max(float(np.linalg.norm(total)), 1e-4)
        blocks.append(contribution / scale)
        accepted += 1
    if not blocks:
        raise ValueError("no admissible hyper-reduction training states")
    # Preserve reference volume of each material; suppress omission of a layer.
    data = operators.full_bulk
    for film in (False, True):
        volumes = np.bincount(data.cells, weights=data.weights * ((data.points[:, 2] > 0) == film),
                              minlength=operators.n_cells)
        blocks.append((volumes / volumes.sum())[None, :])
    return np.vstack(blocks), accepted


def fit_sampling(matrix, max_cells, state_count, part="all", tolerance=1e-8):
    matrix = np.asarray(matrix, float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or max_cells < 1:
        raise ValueError("finite contribution matrix and positive sampling budget required")
    n = matrix.shape[1]
    target = matrix.sum(axis=1)
    scale = max(np.linalg.norm(target), np.finfo(float).tiny)
    if max_cells >= n:
        return SamplingRule(np.arange(n), np.ones(n), 0., state_count, part)
    norms = np.maximum(np.linalg.norm(matrix, axis=0), np.finfo(float).tiny)
    selected = []
    residual = target.copy()
    weights = np.empty(0)
    for _ in range(max_cells):
        scores = matrix.T @ residual / norms
        scores[selected] = -np.inf
        next_cell = int(np.argmax(scores))
        if not np.isfinite(scores[next_cell]) or scores[next_cell] <= 0:
            break
        selected.append(next_cell)
        scaled = matrix[:, selected] / norms[selected]
        normalized_weights, _ = nnls(scaled, target, maxiter=max(1000, 20 * len(selected)))
        weights = normalized_weights / norms[selected]
        residual = target - matrix[:, selected] @ weights
        if np.linalg.norm(residual) / scale <= tolerance:
            break
    if not selected:
        raise RuntimeError("greedy nonnegative sampling could not select a cell")
    keep = weights > 0
    return SamplingRule(np.asarray(selected)[keep], weights[keep],
                        float(np.linalg.norm(residual) / scale), state_count, part)
