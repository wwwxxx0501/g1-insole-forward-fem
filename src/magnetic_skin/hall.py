import numpy as np

from .config import HallConfig


class HallArray:
    def __init__(self, config: HallConfig):
        self.config = config

    def read(self, field_t: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        output = np.asarray(field_t) @ self.config.gain.T + self.config.bias_t
        if self.config.noise_std_t:
            rng = rng or np.random.default_rng()
            output = output + rng.normal(0.0, self.config.noise_std_t, output.shape)
        if self.config.resolution_t is not None:
            output = np.round(output / self.config.resolution_t) * self.config.resolution_t
        if self.config.saturation_t is not None:
            output = np.clip(output, -self.config.saturation_t, self.config.saturation_t)
        return output
