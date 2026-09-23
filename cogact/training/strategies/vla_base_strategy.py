"""
base_strategy.py

Abstract class definition of a (distributed) training strategy, with full annotations of class methods, utility
functions, and initialization logic.

Training Strategies (DDP, FSDP-Grad, FSDP-Full) tend to have a lot of repeated components; this class does a lot of
heavy lifting.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional

import torch
from cogact.overwatch import initialize_overwatch
# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)


# === Abstract Base Class for an arbitrary Training Strategy ===
class TrainingStrategy(ABC):
    def __init__(
        self,
        vla,
        device_id: int,
        stage: str,
        epochs: int,
        max_steps: Optional[int],
        global_batch_size: int,
        per_device_batch_size: int,
        learning_rate: float,
        weight_decay: float,
        max_grad_norm: float,
        lr_scheduler_type: str = "constant",
        warmup_step: int = 0,
        enable_gradient_checkpointing: bool = True,
        enable_mixed_precision_training: bool = True,
        reduce_in_full_precision: bool = False,
        mixed_precision_dtype: torch.dtype = torch.bfloat16,
        worker_init_fn: Optional[Callable[[int], None]] = None,
        **kwargs,
    ) -> None:
        self.vla, self.device_id, self.stage = vla, device_id, stage

        # Get relevant VLM instance parameters before they get (potentially) wrapped
        # self.all_module_keys, self.trainable_module_keys = self.vla.all_module_keys, self.vla.trainable_module_keys
        # self.llm_transformer_layer_cls = self.vla.llm_backbone.transformer_layer_cls

        # Optimization Parameters
        self.epochs, self.max_steps = epochs, max_steps
        self.global_batch_size, self.per_device_batch_size = global_batch_size, per_device_batch_size

        self.learning_rate, self.weight_decay, self.max_grad_norm = learning_rate, weight_decay, max_grad_norm
        self.lr_scheduler_type = lr_scheduler_type
        self.warmup_step = warmup_step

        # Generic Strategy Parameters
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        self.enable_mixed_precision_training = enable_mixed_precision_training
        self.reduce_in_full_precision = reduce_in_full_precision
        self.mixed_precision_dtype = mixed_precision_dtype

        # DataLoader Parameters
        self.worker_init_fn = worker_init_fn

        # Optimizers & Scheduler (initialized in `run_setup`)
        self.optimizer, self.lr_scheduler = None, None

        self.grad_accumulation_steps = self.global_batch_size // self.per_device_batch_size // overwatch.world_size()
        if self.grad_accumulation_steps * overwatch.world_size() * self.per_device_batch_size != self.global_batch_size:
            raise ValueError(
                f"Global batch size {self.global_batch_size} is not divisible by "
                f"per-device batch size {self.per_device_batch_size} * world size {overwatch.world_size()} = "
                f"{self.per_device_batch_size * overwatch.world_size()}!"
            )

    @abstractmethod
    def save_checkpoint(
        self,
        run_dir: Path,
        global_step: int,
        epoch: int,
        train_loss: Optional[float] = None,
        only_trainable: bool = True,
    ) -> None: ...

    @abstractmethod
    def load_optimizer_and_scheduler(self, checkpoint_path: str, resume_step: int = 0) -> None: ...
    
    @abstractmethod
    def run_setup(self, run_dir: Path, n_train_examples: int, **kwargs) -> None: ...

    @abstractmethod
    def clip_grad_norm(self) -> dict: ...

    @abstractmethod
    def run_training(
        self,
        dataloader,
        **kwargs,
    ) -> None: ...