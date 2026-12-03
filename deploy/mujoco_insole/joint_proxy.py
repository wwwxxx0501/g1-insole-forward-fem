"""Spatially joint, nonnegative pressure slopes with per-case loads and pressure-peak inequalities."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, kron, vstack

# Crossed training orientations fixed before inspecting the four held-out orientations.
TRAIN_ANGLES = tuple(
    (s * x, t * y)
    for x, y in ((0.5, 1.5), (1.5, 0.5), (2.5, 1.5), (3.0, 3.0))
    for s in (-1, 1)
    for t in (-1, 1)
)
HOLDOUT = {(2.0, 1.0), (-2.0, -1.0), (1.0, -4.0), (-1.0, 4.0)}
assert not set(TRAIN_ANGLES) & HOLDOUT


def joint_objective(shapes, targets, adjacency, knots, weight):
    if weight <= 0 or not np.isfinite(weight):
        raise ValueError("positive graph regularisation required")
    count, n, k = shapes.shape
    case, point, seg = np.nonzero(shapes)
    pressure = coo_matrix(
        (shapes[case, point, seg], (case * n + point, point * k + seg)),
        shape=(count * n, n * k),
    ).tocsr()
    # Penalize differences in integrated pressure at each physical depth on adjacent
    # surface patches. Constant-pressure laws have zero graph cost across all neighbours.
    a, b = np.where(np.triu(adjacency, 1))
    ix = np.arange(len(a))
    edges = coo_matrix(
        (np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[ix, ix], np.r_[a, b])),
        shape=(len(a), n),
    )
    integrate = np.tril(np.ones((k, k))) * np.diff(knots)
    graph = kron(edges, csr_matrix(integrate), format="csr")
    active = np.diff(pressure.indptr) > 0
    design = vstack((pressure[active], graph), format="csr")
    rhs = np.r_[targets.ravel()[active], np.zeros(graph.shape[0])]
    cost = np.r_[
        np.full(active.sum(), 1 / max(1, active.sum())),
        np.full(graph.shape[0], weight / graph.shape[0]),
    ]
    return design, rhs, cost


def solve_joint(objective, cons, upper, n, k):
    design, targets, cost = objective
    slack = eye(len(targets), format="csr")
    A = vstack(
        (
            hstack((cons, csr_matrix((cons.shape[0], len(targets))))),
            hstack((design, -slack)),
            hstack((-design, -slack)),
        ),
        format="csr",
    )
    res = linprog(
        np.r_[np.zeros(n * k), cost],
        A_ub=A,
        b_ub=np.r_[upper, targets, -targets],
        bounds=(0, None),
        method="highs",
    )
    return res.x[: n * k].reshape(n, k) if res.success else None
