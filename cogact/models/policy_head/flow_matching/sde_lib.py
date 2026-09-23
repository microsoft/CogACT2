"""Noise source used by the rectified-flow action head."""

import torch


class RectifiedFlow:
    def __init__(self, init_type: str = "gaussian", noise_scale: float = 1.0):
        if init_type != "gaussian":
            raise ValueError(f"Unsupported rectified-flow initialization: {init_type}")
        self.init_type = init_type
        self.noise_scale = float(noise_scale)

    def get_noise(self, current: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(current) * self.noise_scale
