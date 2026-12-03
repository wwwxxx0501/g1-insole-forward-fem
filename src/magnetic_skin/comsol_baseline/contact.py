"""Serializable analytic indenters shared by full and reduced mechanics (SI)."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Indenter:
    shape: str = 'sphere'
    x_m: float = 0.
    y_m: float = 0.
    radius_m: float = .004
    aspect_x: float = .75
    aspect_y: float = .75
    depth_scale: float = 1.

    def __post_init__(self):
        if self.shape not in ('sphere', 'paraboloid', 'ellipsoid'):
            raise ValueError('unsupported indenter shape')
        if not np.all(np.isfinite([self.x_m, self.y_m, self.radius_m, self.aspect_x,
                                   self.aspect_y, self.depth_scale])):
            raise ValueError('nonfinite indenter')
        if min(self.radius_m, self.aspect_x, self.aspect_y, self.depth_scale) <= 0:
            raise ValueError('indenter size and depth scale must be positive')


def indenters(config):
    return config.indenters or (Indenter(shape=config.head),)


def obstacle_numpy(position, depth, head, hessian=True):
    """Gap, spatial gradient/Hessian and derivative wrt shared loading depth."""
    r = head.radius_m
    xy = position[:, :2] - [head.x_m, head.y_m]
    if head.shape == 'paraboloid':
        gap = position[:, 2] - .0005 + depth * head.depth_scale - np.sum(xy ** 2, axis=1) / (2*r)
        grad = np.column_stack([-xy[:, 0]/r, -xy[:, 1]/r, np.ones(len(position))])
        hess = np.broadcast_to(np.diag([-1/r, -1/r, 0.]), (len(position), 3, 3)) if hessian else None
    else:
        shifted = np.column_stack([xy, position[:, 2] - .0005 - r + depth * head.depth_scale])
        metric = np.ones(3) if head.shape == 'sphere' else np.array([head.aspect_x**-2, head.aspect_y**-2, 1.])
        scaled = shifted * metric
        distance = np.sqrt(np.sum(shifted * scaled, axis=1))
        if np.any(distance < 1e-12):
            raise ValueError('contact obstacle center reached')
        gap = r - distance
        grad = -scaled / distance[:, None]
        hess = (-np.diag(metric)[None]/distance[:, None, None]
                + scaled[:, :, None]*scaled[:, None, :]/distance[:, None, None]**3) if hessian else None
    return gap, grad, hess, grad[:, 2]*head.depth_scale


def obstacle_ngsolve(u, depth, head):
    import ngsolve as ng
    r = head.radius_m
    x = ng.x + u[0] - head.x_m
    y = ng.y + u[1] - head.y_m
    z = ng.z + u[2] - .0005 - r + depth*head.depth_scale
    if head.shape == 'paraboloid':
        return ng.z+u[2]-.0005+depth*head.depth_scale-(x*x+y*y)/(2*r), ng.CF(head.depth_scale)
    metric = (1., 1.) if head.shape == 'sphere' else (head.aspect_x**-2, head.aspect_y**-2)
    distance = ng.sqrt(metric[0]*x*x + metric[1]*y*y + z*z)
    return r-distance, -z/distance*head.depth_scale
