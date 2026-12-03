"""Replaceable mechanical boundary-condition selectors."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class BoundaryCondition(Protocol):
    """Select nodes whose three displacement components are fixed."""

    def fixed_nodes(self, reference_nodes: np.ndarray) -> np.ndarray:
        """Return a boolean mask with one entry per reference node."""


@dataclass(frozen=True)
class BottomFixedBoundary:
    """Clamp every node on the minimum-z surface."""

    atol: float | None = None

    def fixed_nodes(self, reference_nodes: np.ndarray) -> np.ndarray:
        nodes = np.asarray(reference_nodes, dtype=float)
        zmin = float(nodes[:, 2].min())
        if self.atol is None:
            return np.isclose(nodes[:, 2], zmin)
        if not np.isfinite(self.atol) or self.atol < 0:
            raise ValueError("boundary atol must be finite and non-negative")
        return np.isclose(nodes[:, 2], zmin, rtol=0.0, atol=self.atol)
