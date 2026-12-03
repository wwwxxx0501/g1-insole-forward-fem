"""Precomputed reduced-to-surface and reduced-to-magnetic-source maps."""
import numpy as np
from .magnetics import MagneticForward, transport_moments, field_blocked


class ReducedOutputs:
    def __init__(self, model, basis, surface_points, magnetic_parameters=None, observers=None, source_order=4):
        self.surface_points = np.asarray(surface_points)
        self.rank = basis.rank
        old = model.solution.vec.FV().NumPy().copy()
        try:
            model.solution.vec.FV().NumPy()[:] = basis.reference
            self.surface_reference = model.evaluate(self.surface_points)[0]
            self.surface_modes = []
            self.magnetic = (MagneticForward(model, source_order, magnetic_parameters, observers)
                             if magnetic_parameters is not None else None)
            if self.magnetic is not None:
                self.source_reference, self.source_f_reference = model.evaluate(self.magnetic.X)
                self.source_modes, self.source_gradients = [], []
            for mode in basis.vectors.T:
                model.solution.vec.FV().NumPy()[:] = mode
                self.surface_modes.append(model.evaluate(self.surface_points)[0])
                if self.magnetic is not None:
                    u, f = model.evaluate(self.magnetic.X)
                    self.source_modes.append(u)
                    self.source_gradients.append(f - np.eye(3))
            self.surface_modes = np.moveaxis(np.array(self.surface_modes), 0, -1).copy()
            if self.magnetic is not None:
                self.source_modes = np.moveaxis(np.array(self.source_modes), 0, -1).copy()
                self.source_gradients = np.moveaxis(np.array(self.source_gradients), 0, -1).copy()
        finally:
            model.solution.vec.FV().NumPy()[:] = old

    def surface(self, q):
        return self.surface_reference + np.einsum("pir,r->pi", self.surface_modes, q, optimize=True)

    def field(self, q):
        if self.magnetic is None:
            raise ValueError("magnetic maps were not prepared")
        magnetic = self.magnetic
        u = self.source_reference + np.einsum("pir,r->pi", self.source_modes, q, optimize=True)
        f = self.source_f_reference + np.einsum("pijr,r->pij", self.source_gradients, q, optimize=True)
        if not np.all(np.isfinite(f)) or np.min(np.linalg.det(f)) <= 0:
            raise RuntimeError("inverted magnetic region")
        moments = transport_moments(f, magnetic.m0, magnetic.parameters.transport)
        return field_blocked(magnetic.X + u, moments, magnetic.observers)
