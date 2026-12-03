from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .config import HallConfig


@dataclass
class HallCalibration:
    gain: np.ndarray
    bias_t: np.ndarray
    relative_residual: float
    condition_number: float


def calibrate_hall(true_fields_t: np.ndarray, measured_t: np.ndarray) -> HallCalibration:
    """Fit a full affine three-axis Hall calibration from synthetic or real scans."""
    x = np.asarray(true_fields_t).reshape(-1, 3)
    y = np.asarray(measured_t).reshape(-1, 3)
    design = np.column_stack((x, np.ones(len(x))))
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    predicted = design @ coef
    rel = np.linalg.norm(predicted - y) / max(np.linalg.norm(y - y.mean(axis=0)), 1e-15)
    return HallCalibration(coef[:3].T, coef[3], float(rel), float(np.linalg.cond(design)))


@dataclass
class ContactEstimate:
    x: float
    y: float
    depth: float
    residual_norm: float
    success: bool


def invert_contact(observed_t: np.ndarray, forward, bounds: tuple[np.ndarray, np.ndarray],
                   initial: np.ndarray) -> ContactEstimate:
    """Invert (x, y, depth); ``forward`` maps a length-3 vector to Hall readings."""
    scale = max(float(np.std(observed_t)), 1e-9)
    fit = least_squares(lambda p: (forward(p) - observed_t).ravel() / scale,
                        np.asarray(initial, float), bounds=bounds, diff_step=1e-3)
    return ContactEstimate(*map(float, fit.x), float(np.linalg.norm(fit.fun)), bool(fit.success))


def apply_calibration(field_t: np.ndarray, calibration: HallCalibration) -> np.ndarray:
    return np.asarray(field_t) @ calibration.gain.T + calibration.bias_t


def as_hall_config(base: HallConfig, calibration: HallCalibration) -> HallConfig:
    return HallConfig(base.positions, calibration.gain, calibration.bias_t,
                      base.noise_std_t, base.saturation_t, base.resolution_t)
