"""Additional frictionless geometries for inverse-field research benchmarks."""
from dataclasses import dataclass

import numpy as np

from .contact import ContactCondition, ContactEvaluation, radial_obstacle


@dataclass(frozen=True)
class EllipsoidIndentation:
    """Lower cap of a rotated ellipsoid; all lengths are in metres."""

    x: float = 0.0
    y: float = 0.0
    depth: float = 0.0004
    radius_x: float = 0.005
    radius_y: float = 0.0025
    radius_z: float = 0.004
    angle_rad: float = 0.0

    def __post_init__(self):
        values = (self.x, self.y, self.depth, self.radius_x,
                  self.radius_y, self.radius_z, self.angle_rad)
        if not np.all(np.isfinite(values)) or self.depth < 0:
            raise ValueError("parameters must be finite and depth nonnegative")
        if min(self.radius_x, self.radius_y, self.radius_z) <= 0:
            raise ValueError("radii must be positive")

    def evaluate(self, points, reference_top_z):
        c, s = np.cos(self.angle_rad), np.sin(self.angle_rad)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        return radial_obstacle(points, [self.x, self.y, reference_top_z+self.radius_z-self.depth],
                               np.array([self.radius_x, self.radius_y, self.radius_z]), rotation)


@dataclass(frozen=True)
class MultiContact:
    """Rigid union: use the deepest obstacle at each surface point.

    This avoids double-counting penalty forces where indenter projections
    overlap. Empty tuples represent no contact. No friction or history is added.
    """

    contacts: tuple[ContactCondition, ...]

    def evaluate(self, points, reference_top_z):
        if not self.contacts:
            return ContactEvaluation(np.zeros(len(points)), np.zeros((len(points), 2)),
                                     signed_gap=np.full(len(points), -1.))
        evaluated = [c.evaluate(points, reference_top_z) for c in self.contacts]
        signed = np.stack([e.penetration if e.signed_gap is None else e.signed_gap for e in evaluated])
        gaps = np.maximum(signed, 0)
        winner = np.argmax(signed, axis=0)
        columns = np.arange(len(points))
        slopes = np.stack([e.surface_gradient_xy for e in evaluated])
        derivatives = [e.derivatives() for e in evaluated]
        gradients = np.stack([d[0] for d in derivatives])
        hessians = np.stack([d[1] for d in derivatives])
        return ContactEvaluation(gaps[winner, columns], slopes[winner, columns],
                                 gradients[winner, columns], hessians[winner, columns], signed[winner, columns])
