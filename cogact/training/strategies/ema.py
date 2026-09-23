"""FSDP-friendly EMA (Exponential Moving Average) of model parameters.

Design:
- Shadow tensors are per-rank, aligned with FSDP's use_orig_params=True local
  shards. `param.data` under use_orig_params exposes the rank-local shard as
  a strided view of the flat_param; cloning it gives a matching-shape fp32
  shadow that we `lerp_` in place each optimizer step. Zero cross-rank traffic
  during training.
- Save-time gather reuses FSDP's own FULL_STATE_DICT machinery via a swap
  trick: temporarily overwrite `param.data` with the shadow shard, call
  `model.state_dict()` inside FSDP.state_dict_type(FULL_STATE_DICT), then
  restore. Rank 0 receives the assembled full EMA state dict.
- Karras warmup: effective_decay = min(target_decay, (1 + step) / (10 + step)).
  No extra hyperparameter.
- Shadow dtype is fp32 regardless of mixed-precision training.

Scopes:
- "action": EMA only the action head (name contains "act_head").
- "all":    EMA every trainable parameter.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullOptimStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def _build_scope_filter(scope: str) -> Callable[[str], bool]:
    if scope == "all":
        return lambda name: True
    if scope == "action":
        return lambda name: "act_head" in name
    raise ValueError(f"Unknown ema_scope: {scope!r} (expected 'action' or 'all')")


class FSDPEMA:
    def __init__(
        self,
        fsdp_module: nn.Module,
        ema_type: str = "karras",
        decay: float = 0.9999,
        s: Optional[float] = None,
        scope: str = "action",
    ) -> None:
        self.ema_type = ema_type
        self.scope = scope
        if ema_type == "karras":
            assert s is None, "ema_type='karras' does not use `s`; leave it None."
            self.decay = float(decay)
            self.gamma: Optional[float] = None
        elif ema_type == "edm2":
            assert s is not None and 0.0 < float(s) < 1.0, (
                f"ema_type='edm2' requires 0 < s < 1, got s={s!r}"
            )
            s_val = float(s)
            c = np.roots([1.0, 7.0, 16.0 - s_val ** -2, 12.0 - s_val ** -2]).real.max()
            self.decay = None  # type: ignore[assignment]
            self.gamma = float(c + 1.0)
            self.s = s_val
        else:
            raise ValueError(
                f"Unknown ema_type: {ema_type!r} (expected 'karras' or 'edm2')"
            )
        self._match = _build_scope_filter(scope)
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in fsdp_module.named_parameters():
            if not param.requires_grad:
                continue
            if not self._match(name):
                continue
            # Local shard clone in fp32 on the same device as the param.
            self.shadow[name] = param.data.detach().to(torch.float32).clone()
        assert self.shadow, (
            f"FSDPEMA: no trainable parameters matched scope={scope!r}. "
            "Check parameter names or scope value."
        )

    @torch.no_grad()
    def update(self, fsdp_module: nn.Module, global_step: int) -> None:
        """EMA update on each rank's local shard. Zero comm."""
        if self.ema_type == "karras":
            effective_decay = min(self.decay, (1.0 + global_step) / (10.0 + global_step))
            one_minus = 1.0 - effective_decay
        else:  # edm2
            beta = (1.0 - 1.0 / (global_step + 1.0)) ** self.gamma
            one_minus = 1.0 - beta
        for name, param in fsdp_module.named_parameters():
            shadow = self.shadow.get(name)
            if shadow is None:
                continue
            shadow.lerp_(param.data.detach().to(torch.float32), one_minus)

    @torch.no_grad()
    def state_dict_full(self, fsdp_module: nn.Module) -> Dict[str, torch.Tensor]:
        """Return the rank-0 full state dict with shadow values swapped in.

        Non-shadowed parameters carry their current (non-EMA) values, so the
        returned dict is a drop-in replacement for `weights.pt` at serve time.
        Non-rank-0 processes receive an empty dict.
        """
        # Swap in shadow shards, gather via FSDP, then restore.
        backup: Dict[str, torch.Tensor] = {}
        try:
            for name, param in fsdp_module.named_parameters():
                if name not in self.shadow:
                    continue
                backup[name] = param.data.detach().clone()
                param.data.copy_(self.shadow[name].to(param.dtype))
            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            save_optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(
                fsdp_module, StateDictType.FULL_STATE_DICT, save_policy, save_optim_policy
            ):
                full_sd = fsdp_module.state_dict()
        finally:
            for name, param in fsdp_module.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name])
        return full_sd

    @torch.no_grad()
    def load_state_dict_full(
        self, fsdp_module: nn.Module, full_sd: Dict[str, torch.Tensor]
    ) -> None:
        """Load EMA shadow from a full (unsharded) state dict.

        All ranks must call this together. `full_sd` should already be loaded
        on each rank (torch.load with map_location='cpu' is fine).
        """
        # Backup current model params (local shard), load full_sd into model
        # so FSDP re-shards it, snapshot the resulting shards into shadow, then
        # restore original params.
        backup: Dict[str, torch.Tensor] = {}
        try:
            for name, param in fsdp_module.named_parameters():
                if name not in self.shadow:
                    continue
                backup[name] = param.data.detach().clone()
            filtered = {k: v for k, v in full_sd.items() if k in self.shadow}
            load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
            load_optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)
            with FSDP.state_dict_type(
                fsdp_module, StateDictType.FULL_STATE_DICT, load_policy, load_optim_policy
            ):
                fsdp_module.load_state_dict(filtered, strict=False)
            for name, param in fsdp_module.named_parameters():
                if name in self.shadow:
                    self.shadow[name].copy_(param.data.detach().to(torch.float32))
        finally:
            for name, param in fsdp_module.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name])
        if dist.is_initialized():
            dist.barrier()
