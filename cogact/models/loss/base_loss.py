from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch


class BaseLossCalculator(ABC):
    """Abstract base class for flow-based policy loss computation.

    Subclasses implement ``compute_loss``; ``from_config`` forwards the
    configuration dictionary to their constructors.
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
