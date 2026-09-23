from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch


class BaseLossCalculator(ABC):
    """Abstract base class for flow-based policy loss computation.

    Subclasses should implement ``compute_loss`` to define the concrete loss
    logic (e.g. MSE, derivative constraints, SVD / 6D-rotation losses).

    Example:
        >>> calculator = MyLossCalculator(trans_weight=2.0, rot_weight=1.5)
        >>> loss_dict = calculator.compute_loss(score, target, x_mask, timestep)
    """

    @abstractmethod
    def compute_loss(
        self,
        score: torch.Tensor,
        target: torch.Tensor,
        x_mask: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        global_step: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute losses and return a name -> tensor dictionary.

        Args:
            score:           Model predictions.
            target:          Ground-truth targets.
            x_mask:          Mask indicating valid positions.
            timestep:        Optional diffusion / flow timestep.
            global_step:     Optional global training step (for scheduling).

        Returns:
            Dictionary mapping loss names to scalar tensors.
        """
        ...

    @classmethod
    def from_config(cls, config_dict: Dict[str, Any]) -> "BaseLossCalculator":
        """Instantiate from a configuration dictionary.

        Args:
            config_dict: Keyword arguments forwarded to ``__init__``.

        Returns:
            A ``BaseLossCalculator`` subclass instance.
        """
        return cls(**config_dict)