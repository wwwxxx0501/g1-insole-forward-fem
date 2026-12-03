from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ContactEvaluation:
    """Positive obstacle violation in metres and derivatives in current space.

    surface_gradient_xy is a legacy height-field adapter. New geometries supply
    penetration_gradient and penetration_hessian, including the z derivative.
    """

    penetration: np.ndarray
    surface_gradient_xy: np.ndarray
    penetration_gradient: np.ndarray | None = None
    penetration_hessian: np.ndarray | None = None
    signed_gap: np.ndarray | None = None

    def derivatives(self):
        gradient = self.penetration_gradient
        if gradient is None:
            gradient = np.column_stack((-self.surface_gradient_xy, np.ones(len(self.penetration))))
        hessian = self.penetration_hessian
        if hessian is None:
            hessian = np.zeros((len(self.penetration), 3, 3))
        return gradient, hessian


def radial_obstacle(points, center, radii, rotation=None):
    """Continuous ellipsoidal level-set gap; a true distance for a sphere.

    The zero set is the exact ellipsoid. For unequal radii this is an algebraic
    gap, not Euclidean distance; penalty convergence must be checked separately.
    """
    rotation = np.eye(3) if rotation is None else rotation
    v = (np.asarray(points)-center) @ rotation
    inverse_squared = 1/np.asarray(radii)**2
    r = np.sqrt(np.sum(v*v*inverse_squared, axis=1))
    safe = np.maximum(r, 1e-14)
    scaled = v*inverse_squared
    gradient = -radii[2]*scaled/safe[:, None]
    hessian = -radii[2]*(np.diag(inverse_squared)[None]/safe[:, None, None]-
        scaled[:, :, None]*scaled[:, None, :]/safe[:, None, None]**3)
    gradient = gradient @ rotation.T
    hessian = rotation @ hessian @ rotation.T
    penetration = np.maximum(radii[2]*(1-r), 0)
    return ContactEvaluation(penetration, -gradient[:, :2], gradient, hessian, radii[2]*(1-r))


def scaled_contact(contact, fraction):
    """Load continuation for the built-in contacts; custom interfaces are unchanged."""
    if hasattr(contact, "contacts"):
        return replace(contact, contacts=tuple(scaled_contact(c, fraction) for c in contact.contacts))
    if hasattr(contact, "depth"):
        return replace(contact, depth=contact.depth*fraction)
    return contact


def contact_depth(contact):
    if hasattr(contact, "contacts"):
        return max((contact_depth(c) for c in contact.contacts), default=0.)
    return float(getattr(contact, "depth", 0.))


class ContactCondition(Protocol):
    """Geometry interface consumed by the FEM contact integrator."""

    def evaluate(self, points: np.ndarray, reference_top_z: float) -> ContactEvaluation:
        """Evaluate positive penetration and dz/d(x,y) of the contact surface."""


@dataclass(frozen=True)
class SphereIndentation:
    """A sphere approaching the undeformed z=0 skin from above."""

    x: float = 0.0
    y: float = 0.0
    depth: float = 0.001
    radius: float = 0.004
    friction: float = 0.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(value) for value in
                   (self.x, self.y, self.depth, self.radius, self.friction)):
            raise ValueError("contact parameters must be finite")
        if self.depth < 0 or self.radius <= 0:
            raise ValueError("depth must be non-negative and radius positive")
        if self.friction < 0:
            raise ValueError("friction must be non-negative")

    def evaluate(self, points: np.ndarray, reference_top_z: float) -> ContactEvaluation:
        return radial_obstacle(points, [self.x, self.y, reference_top_z+self.radius-self.depth],
                               np.full(3, self.radius))


@dataclass(frozen=True)
class FlatPunchIndentation:
    """A circular, flat-ended punch approaching the reference top surface."""

    x: float = 0.0
    y: float = 0.0
    depth: float = 0.001
    radius: float = 0.004
    friction: float = 0.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(value) for value in
                   (self.x, self.y, self.depth, self.radius, self.friction)):
            raise ValueError("contact parameters must be finite")
        if self.depth < 0 or self.radius <= 0:
            raise ValueError("depth must be non-negative and radius positive")
        if self.friction < 0:
            raise ValueError("friction must be non-negative")

    def evaluate(self, points: np.ndarray, reference_top_z: float) -> ContactEvaluation:
        points = np.asarray(points, dtype=float)
        xy = points[:, :2]-[self.x, self.y]
        rho = np.linalg.norm(xy, axis=1)
        bottom = points[:, 2]-(reference_top_z-self.depth)
        side = self.radius-rho
        # Distance to the nearer boundary of an upward semi-infinite cylinder.
        # Unlike the old footprint mask, the interior gap tends to zero at its side.
        penetration = np.maximum(np.minimum(bottom, side), 0.)
        use_side = side < bottom
        normal = xy/np.maximum(rho[:, None], 1e-15)
        gradient = np.zeros_like(points)
        gradient[:, 2] = 1.
        gradient[use_side, :2] = -normal[use_side]
        gradient[use_side, 2] = 0.
        hessian = np.zeros((len(points), 3, 3))
        hessian[use_side, :2, :2] = -(np.eye(2)-normal[use_side, :, None]*
            normal[use_side, None, :])/np.maximum(rho[use_side, None, None], 1e-15)
        return ContactEvaluation(penetration, -gradient[:, :2], gradient, hessian, np.minimum(bottom, side))
