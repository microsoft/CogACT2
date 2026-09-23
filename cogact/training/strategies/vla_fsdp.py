"""
fsdp.py

Core class definition for a strategy implementing Torch native Fully Sharded Data Parallel Training (with support for
fine-grained control over wrapping policies and mixed precision per component).
"""

from datetime import datetime
import json
import math
from functools import partial
import os
from pathlib import Path
import shutil
import threading
from typing import Callable, Optional

from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullOptimStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.optim import AdamW

from transformers import optimization as transformers_optimization

from cogact.training.strategies.vla_base_strategy import TrainingStrategy
from cogact.training.strategies.ema import FSDPEMA
from cogact.overwatch import initialize_overwatch
from cogact.training.metrics import VLAMetrics

def is_backbone_param(name: str) -> bool:
        return "backbone" in name

_ACTION_TRANSFORMER_PREFIXES = (
    "act_head.net.blocks.",
    "act_head.net.t_embedder.",
)

def is_action_transformer_param(name: str) -> bool:
    """Check if a parameter belongs to the action transformer (DiT blocks + t_embedder).
    Handles FSDP wrapped names (e.g. containing _fsdp_wrapped_module.)."""
    return any(p in name for p in _ACTION_TRANSFORMER_PREFIXES)
    
def get_constant_schedule_with_freeze_warmup_lr_lambda(current_step, num_warmup_steps: int):
    if current_step < num_warmup_steps:
        return 0.0
    return 1.0

def get_constant_decay_linear_warmup_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    decay_step_ratio: float = 0.1,
    min_lr_rate: float = 0.1,
) -> float:
    """Linear warmup -> constant at 1.0 -> linear decay straight down to min_lr_rate.
    The decay phase length = decay_step_ratio * num_training_steps."""
    num_decay_steps = int(num_training_steps * decay_step_ratio)
    decay_start_step = num_training_steps - num_decay_steps
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    if current_step < decay_start_step:
        return 1.0
    progress = float(current_step - decay_start_step) / float(max(1, num_decay_steps))
    progress = min(1.0, progress)
    return 1.0 - progress * (1.0 - min_lr_rate)


def get_constant_decay_freeze_warmup_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    decay_step_ratio: float = 0.1,
    min_lr_rate: float = 0.1,
) -> float:
    """Freeze (lr=0) warmup -> constant at 1.0 -> linear decay straight down to min_lr_rate."""
    num_decay_steps = int(num_training_steps * decay_step_ratio)
    decay_start_step = num_training_steps - num_decay_steps
    if current_step < num_warmup_steps:
        return 0.0
    if current_step < decay_start_step:
        return 1.0
    progress = float(current_step - decay_start_step) / float(max(1, num_decay_steps))
    progress = min(1.0, progress)
    return 1.0 - progress * (1.0 - min_lr_rate)


def get_cosine_with_min_lr_schedule_with_freeze_warmup_lr_rate_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    min_lr_rate: float = 0.0,
    ) -> float:
    current_step = float(current_step)
    num_warmup_steps = float(num_warmup_steps)
    num_training_steps = float(num_training_steps)

    if current_step < num_warmup_steps:
        return 0.0
    progress = (current_step - num_warmup_steps + 1.0) / (max(1.0, num_training_steps - num_warmup_steps))
    factor = 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress))
    factor = factor * (1 - min_lr_rate) + min_lr_rate
    return max(0, factor)
    

def clip_grad_norm_and_compute_metrics_by_group(
    vla, 
    max_grad_norm: float, 
    action_max_grad_norm: float,
    compute_weight_norm: bool = True,
    do_clip: bool = True,
):
    """
    Clip gradients separately for backbone and action module parameters under FSDP,
    and compute gradient/weight norms.
    
    This correctly handles FSDP's parameter sharding by using all_reduce to compute
    global norms before clipping.
    
    Args:
        vla: The FSDP-wrapped model
        max_grad_norm: Max gradient norm for backbone parameters
        action_max_grad_norm: Max gradient norm for action module parameters
        compute_weight_norm: Whether to compute weight norms (slight overhead)
    
    Returns:
        Dict with gradient norms (before clipping) and optionally weight norms
    """
    device = torch.cuda.current_device()
    
    # Collect parameters by group
    backbone_params = []
    action_params = []
    
    # [backbone_grad_sq, action_grad_sq, backbone_weight_sq, action_weight_sq]
    local_norms_sq = torch.zeros(4, dtype=torch.float32, device=device)
    
    for name, param in vla.named_parameters():
        if not param.requires_grad:
            continue
        
        # Compute weight norm
        if compute_weight_norm:
            weight_norm_sq = param.data.float().pow(2).sum()
        
        # Compute grad norm and collect params for clipping
        if param.grad is not None:
            grad_norm_sq = param.grad.float().pow(2).sum()
            
            if is_backbone_param(name):
                local_norms_sq[0] += grad_norm_sq
                if compute_weight_norm:
                    local_norms_sq[2] += weight_norm_sq
                backbone_params.append(param)
            else:
                local_norms_sq[1] += grad_norm_sq
                if compute_weight_norm:
                    local_norms_sq[3] += weight_norm_sq
                action_params.append(param)
        elif compute_weight_norm:
            # No grad but still count weight norm
            if is_backbone_param(name):
                local_norms_sq[2] += weight_norm_sq
            else:
                local_norms_sq[3] += weight_norm_sq
    
    # All-reduce to get global norms across all FSDP ranks
    dist.all_reduce(local_norms_sq, op=dist.ReduceOp.SUM)
    
    # Compute global norms
    global_norms = local_norms_sq.sqrt()
    backbone_grad_norm = global_norms[0].item()
    action_grad_norm = global_norms[1].item()
    
    if do_clip:
        # Clip backbone gradients
        if backbone_params and backbone_grad_norm > max_grad_norm:
            clip_coef = max_grad_norm / (backbone_grad_norm + 1e-6)
            for param in backbone_params:
                param.grad.detach().mul_(clip_coef)
        
        # Clip action gradients
        if action_params and action_grad_norm > action_max_grad_norm:
            clip_coef = action_max_grad_norm / (action_grad_norm + 1e-6)
            for param in action_params:
                param.grad.detach().mul_(clip_coef)
        
    result = {
        "norms/backbone_grad_norm": backbone_grad_norm,
        "norms/action_grad_norm": action_grad_norm,
    }
    
    if compute_weight_norm:
        result["norms/backbone_weight_norm"] = global_norms[2].item()
        result["norms/action_weight_norm"] = global_norms[3].item()
    
    return result


def clean_param_name(name: str) -> str:
    """Strip FSDP and gradient-checkpointing wrapper prefixes so a wrapped param name
    maps back to its original (pre-wrap) name."""
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


# adaLN per-block modulation offsets: LayerNorm-affine role, but ndim > 1.
NO_DECAY_LEAF_NAMES = ("mod_bias",)


def build_no_decay_map(vla_unwrapped, cognition_token_weight_decay: bool = False) -> dict:
    """Decide weight-decay exemption per parameter based on original ndim, before FSDP wrap
    flattens params. Returns {param_name -> no_weight_decay}."""
    no_decay_map = {}
    for name, param in vla_unwrapped.named_parameters():
        no_weight_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or name.rsplit(".", 1)[-1] in NO_DECAY_LEAF_NAMES
        )
        if "cognition_token" in name:
            no_weight_decay = not cognition_token_weight_decay
        no_decay_map[name] = no_weight_decay
    return no_decay_map


def split_modality_collator(vla, no_decay_map, verbose: bool = True):
    backbone_decay, backbone_no_decay = [], []
    action_transformer_decay, action_transformer_no_decay = [], []
    adapter_decay, adapter_no_decay = [], []
    for name, param in vla.named_parameters():
        if not param.requires_grad:
            continue
        clean_name = clean_param_name(name)
        assert clean_name in no_decay_map, f"Param `{name}` (clean `{clean_name}`) missing from no_decay_map"
        no_weight_decay = no_decay_map[clean_name]

        # Three-way classification: backbone → action_transformer → adapter (fallback)
        if is_backbone_param(name):
            group_name = "backbone"
        elif is_action_transformer_param(name):
            group_name = "action_transformer"
        else:
            group_name = "adapter"

        if no_weight_decay:
            if group_name == "backbone":
                backbone_no_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> backbone_no_decay")
            elif group_name == "action_transformer":
                action_transformer_no_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> action_transformer_no_decay")
            else:
                adapter_no_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> adapter_no_decay")
        else:
            if group_name == "backbone":
                backbone_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> backbone_decay")
            elif group_name == "action_transformer":
                action_transformer_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> action_transformer_decay")
            else:
                adapter_decay.append(param)
                if verbose:
                    overwatch.info(f"Parameter `{name}` -> adapter_decay")
    return (backbone_decay, backbone_no_decay,
            action_transformer_decay, action_transformer_no_decay,
            adapter_decay, adapter_no_decay)
    

def create_lr_scheduler(lr_scheduler_type: str, action_lr_scheduler_type: str, warmup_step: int, action_warmup_step: int, num_training_steps: int,
                         action_transformer_lr_scheduler_type: str = None, action_transformer_warmup_step: int = None,
                         decay_step_ratio: float = 0.1, action_decay_step_ratio: float = 0.1):
    scheduler_info_suffix = ""
    if lr_scheduler_type == "constant":
        scheduler_info_suffix += "Backbone: Constant schedule\n"
        lr_lambda = transformers_optimization._get_constant_lambda
    elif lr_scheduler_type == "constant_linear_warmup":
        scheduler_info_suffix += f"Backbone: Constant schedule with linear warmup ({warmup_step} steps)\n"
        lr_lambda = partial(transformers_optimization._get_constant_schedule_with_warmup_lr_lambda, num_warmup_steps=warmup_step)
    elif lr_scheduler_type == "constant_freeze_warmup":
        scheduler_info_suffix += f"Backbone: Constant schedule with freeze warmup ({warmup_step} steps)\n"
        lr_lambda = partial(get_constant_schedule_with_freeze_warmup_lr_lambda, num_warmup_steps=warmup_step)
    elif lr_scheduler_type == "cosine_with_warmup":
        scheduler_info_suffix += f"Backbone: Cosine schedule with warmup ({warmup_step} steps)\n"
        lr_lambda = partial(transformers_optimization._get_cosine_schedule_with_warmup_lr_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps)
    elif lr_scheduler_type == "cosine_with_freeze_warmup":
        scheduler_info_suffix += f"Backbone: Cosine schedule with freeze warmup ({warmup_step} steps)\n"
        lr_lambda = partial(get_cosine_with_min_lr_schedule_with_freeze_warmup_lr_rate_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps, min_lr_rate=0)
    elif lr_scheduler_type == "cosine_with_min_lr_and_warmup":
        scheduler_info_suffix += f"Backbone: Cosine schedule with min lr and warmup ({warmup_step} steps), min lr ratio: 0.1\n"
        lr_lambda = partial(transformers_optimization._get_cosine_with_min_lr_schedule_with_warmup_lr_rate_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps, min_lr_rate=0.1, num_cycles=0.5)
    elif lr_scheduler_type == "cosine_with_min_lr_and_freeze_warmup":
        scheduler_info_suffix += f"Backbone: Cosine schedule with min lr and freeze warmup ({warmup_step} steps), min lr ratio: 0.1\n"
        lr_lambda = partial(get_cosine_with_min_lr_schedule_with_freeze_warmup_lr_rate_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps, min_lr_rate=0.1)
    elif lr_scheduler_type == "constant_decay_linear_warmup":
        scheduler_info_suffix += f"Backbone: Linear warmup ({warmup_step}) -> constant -> linear decay (last {decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        lr_lambda = partial(get_constant_decay_linear_warmup_lr_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps, decay_step_ratio=decay_step_ratio, min_lr_rate=0.1)
    elif lr_scheduler_type == "constant_decay_freeze_warmup":
        scheduler_info_suffix += f"Backbone: Freeze warmup ({warmup_step}) -> constant -> linear decay (last {decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        lr_lambda = partial(get_constant_decay_freeze_warmup_lr_lambda, num_warmup_steps=warmup_step, num_training_steps=num_training_steps, decay_step_ratio=decay_step_ratio, min_lr_rate=0.1)
    else:
        raise ValueError(f"Backbone: Learning Rate Schedule with type `{lr_scheduler_type}` is not supported!")
    
    if action_lr_scheduler_type == "constant":
        scheduler_info_suffix += "Action Module: Constant schedule\n"
        action_lr_lambda = transformers_optimization._get_constant_lambda
    elif action_lr_scheduler_type == "constant_linear_warmup":
        scheduler_info_suffix += f"Action Module: Constant schedule with linear warmup ({action_warmup_step} steps)\n"
        action_lr_lambda = partial(transformers_optimization._get_constant_schedule_with_warmup_lr_lambda, num_warmup_steps=action_warmup_step)
    elif action_lr_scheduler_type == "constant_freeze_warmup":
        scheduler_info_suffix += f"Action Module: Constant schedule with freeze warmup ({action_warmup_step} steps)\n"
        action_lr_lambda = partial(get_constant_schedule_with_freeze_warmup_lr_lambda, num_warmup_steps=action_warmup_step)
    elif action_lr_scheduler_type == "cosine_with_warmup":
        scheduler_info_suffix += f"Action Module: Cosine schedule with warmup ({action_warmup_step} steps)\n"
        action_lr_lambda = partial(transformers_optimization._get_cosine_schedule_with_warmup_lr_lambda, num_warmup_steps=action_warmup_step, num_training_steps=num_training_steps, num_cycles=0.5)
    elif action_lr_scheduler_type == "cosine_with_min_lr_and_warmup":
        scheduler_info_suffix += f"Action Module: Cosine schedule with min lr and warmup ({action_warmup_step} steps), min lr ratio: 0.1\n"
        action_lr_lambda = partial(transformers_optimization._get_cosine_with_min_lr_schedule_with_warmup_lr_rate_lambda, num_warmup_steps=action_warmup_step, num_training_steps=num_training_steps, min_lr_rate=0.1, num_cycles=0.5)
    elif action_lr_scheduler_type == "constant_decay_linear_warmup":
        scheduler_info_suffix += f"Action Module: Linear warmup ({action_warmup_step}) -> constant -> linear decay (last {action_decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        action_lr_lambda = partial(get_constant_decay_linear_warmup_lr_lambda, num_warmup_steps=action_warmup_step, num_training_steps=num_training_steps, decay_step_ratio=action_decay_step_ratio, min_lr_rate=0.1)
    elif action_lr_scheduler_type == "constant_decay_freeze_warmup":
        scheduler_info_suffix += f"Action Module: Freeze warmup ({action_warmup_step}) -> constant -> linear decay (last {action_decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        action_lr_lambda = partial(get_constant_decay_freeze_warmup_lr_lambda, num_warmup_steps=action_warmup_step, num_training_steps=num_training_steps, decay_step_ratio=action_decay_step_ratio, min_lr_rate=0.1)
    else:
        raise ValueError(f"Action Module Learning Rate Schedule with type `{action_lr_scheduler_type}` is not supported!")

    # Action transformer scheduler: fallback to action scheduler if not specified
    at_scheduler_type = action_transformer_lr_scheduler_type if action_transformer_lr_scheduler_type is not None else action_lr_scheduler_type
    at_warmup = action_transformer_warmup_step if action_transformer_warmup_step is not None else action_warmup_step

    if at_scheduler_type == "constant":
        scheduler_info_suffix += "Action Transformer: Constant schedule\n"
        at_lr_lambda = transformers_optimization._get_constant_lambda
    elif at_scheduler_type == "constant_linear_warmup":
        scheduler_info_suffix += f"Action Transformer: Constant schedule with linear warmup ({at_warmup} steps)\n"
        at_lr_lambda = partial(transformers_optimization._get_constant_schedule_with_warmup_lr_lambda, num_warmup_steps=at_warmup)
    elif at_scheduler_type == "constant_freeze_warmup":
        scheduler_info_suffix += f"Action Transformer: Constant schedule with freeze warmup ({at_warmup} steps)\n"
        at_lr_lambda = partial(get_constant_schedule_with_freeze_warmup_lr_lambda, num_warmup_steps=at_warmup)
    elif at_scheduler_type == "cosine_with_warmup":
        scheduler_info_suffix += f"Action Transformer: Cosine schedule with warmup ({at_warmup} steps)\n"
        at_lr_lambda = partial(transformers_optimization._get_cosine_schedule_with_warmup_lr_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, num_cycles=0.5)
    elif at_scheduler_type == "cosine_with_freeze_warmup":
        scheduler_info_suffix += f"Action Transformer: Cosine schedule with freeze warmup ({at_warmup} steps)\n"
        at_lr_lambda = partial(get_cosine_with_min_lr_schedule_with_freeze_warmup_lr_rate_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, min_lr_rate=0)
    elif at_scheduler_type == "cosine_with_min_lr_and_warmup":
        scheduler_info_suffix += f"Action Transformer: Cosine schedule with min lr and warmup ({at_warmup} steps), min lr ratio: 0.1\n"
        at_lr_lambda = partial(transformers_optimization._get_cosine_with_min_lr_schedule_with_warmup_lr_rate_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, min_lr_rate=0.1, num_cycles=0.5)
    elif at_scheduler_type == "cosine_with_min_lr_and_freeze_warmup":
        scheduler_info_suffix += f"Action Transformer: Cosine schedule with min lr and freeze warmup ({at_warmup} steps), min lr ratio: 0.1\n"
        at_lr_lambda = partial(get_cosine_with_min_lr_schedule_with_freeze_warmup_lr_rate_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, min_lr_rate=0.1)
    elif at_scheduler_type == "constant_decay_linear_warmup":
        scheduler_info_suffix += f"Action Transformer: Linear warmup ({at_warmup}) -> constant -> linear decay (last {action_decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        at_lr_lambda = partial(get_constant_decay_linear_warmup_lr_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, decay_step_ratio=action_decay_step_ratio, min_lr_rate=0.1)
    elif at_scheduler_type == "constant_decay_freeze_warmup":
        scheduler_info_suffix += f"Action Transformer: Freeze warmup ({at_warmup}) -> constant -> linear decay (last {action_decay_step_ratio*100:.1f}% steps) to min lr ratio 0.1\n"
        at_lr_lambda = partial(get_constant_decay_freeze_warmup_lr_lambda, num_warmup_steps=at_warmup, num_training_steps=num_training_steps, decay_step_ratio=action_decay_step_ratio, min_lr_rate=0.1)
    else:
        raise ValueError(f"Action Transformer Learning Rate Schedule with type `{at_scheduler_type}` is not supported!")

    return [lr_lambda, lr_lambda, at_lr_lambda, at_lr_lambda, action_lr_lambda, action_lr_lambda], scheduler_info_suffix
        
def save_param_groups_info(vla, no_decay_map, save_path: Path) -> None:
    """Save a JSON file listing which parameters belong to each group (backbone/action_transformer/adapter),
    further split into decay / no_decay."""
    param_groups_info = {
        "backbone": {"decay": [], "no_decay": []},
        "action_transformer": {"decay": [], "no_decay": []},
        "adapter": {"decay": [], "no_decay": []},
    }
    for name, param in vla.named_parameters():
        if not param.requires_grad:
            continue
        clean_name = clean_param_name(name)
        assert clean_name in no_decay_map, f"Param `{name}` (clean `{clean_name}`) missing from no_decay_map"
        if is_backbone_param(name):
            group_name = "backbone"
        elif is_action_transformer_param(name):
            group_name = "action_transformer"
        else:
            group_name = "adapter"
        decay_key = "no_decay" if no_decay_map[clean_name] else "decay"
        param_groups_info[group_name][decay_key].append(clean_name)
    with open(save_path, 'w') as f:
        json.dump(param_groups_info, f, indent=2)


# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)

class VLAFSDPStrategy(TrainingStrategy):
    def __init__(
        self,
        vla,
        device_id: int,
        stage: str,
        max_epochs: int,
        max_steps: Optional[int],
        global_batch_size: int,
        per_device_batch_size: int,
        learning_rate: float,
        weight_decay: float,
        max_grad_norm: float,
        action_max_grad_norm: float = None,
        lr_scheduler_type: str = "constant",
        action_lr_scheduler_type: str = None,
        warmup_step: int = 0,
        action_warmup_step: int = 0,
        enable_gradient_checkpointing: bool = True,
        enable_mixed_precision_training: bool = True,
        reduce_in_full_precision: bool = True,
        action_learning_rate: float = None,
        action_weight_decay: float = None,
        action_transformer_learning_rate: float = None,
        action_transformer_lr_scheduler_type: str = None,
        action_transformer_warmup_step: int = None,
        decay_step_ratio: float = 0.1,
        action_decay_step_ratio: float = 0.1,
        mixed_precision_dtype: torch.dtype = torch.bfloat16,
        worker_init_fn: Optional[Callable[[int], None]] = None,
        sharding_strategy: str = "shard-grad-op",
        state_dict_type: StateDictType = StateDictType.FULL_STATE_DICT,
        cognition_token_weight_decay: bool = False,
        skip_save_optimizer: bool = False,
        beta1: float = 0.9,
        beta2: float = 0.999,
        ema_enabled: bool = False,
        ema_type: str = "karras",
        ema_decay: float = 0.9999,
        ema_s: Optional[float] = None,
        ema_scope: str = "action",
    ) -> None:
        
        if overwatch.is_rank_zero():
            init_args = {
                "device_id": device_id,
                "stage": stage,
                "max_epochs": max_epochs,
                "max_steps": max_steps,
                "global_batch_size": global_batch_size,
                "per_device_batch_size": per_device_batch_size,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "max_grad_norm": max_grad_norm,
                "action_max_grad_norm": action_max_grad_norm,
                "lr_scheduler_type": lr_scheduler_type,
                "action_lr_scheduler_type": action_lr_scheduler_type,
                "warmup_step": warmup_step,
                "action_warmup_step": action_warmup_step,
                "enable_gradient_checkpointing": enable_gradient_checkpointing,
                "enable_mixed_precision_training": enable_mixed_precision_training,
                "reduce_in_full_precision": reduce_in_full_precision,
                "action_learning_rate": action_learning_rate,
                "action_weight_decay": action_weight_decay,
                "action_transformer_learning_rate": action_transformer_learning_rate,
                "action_transformer_lr_scheduler_type": action_transformer_lr_scheduler_type,
                "action_transformer_warmup_step": action_transformer_warmup_step,
                "mixed_precision_dtype": str(mixed_precision_dtype),
                "worker_init_fn": getattr(worker_init_fn, "__name__", str(worker_init_fn)),
                "sharding_strategy": sharding_strategy,
                "state_dict_type": str(state_dict_type),
                "cognition_token_weight_decay": cognition_token_weight_decay,
                "skip_save_optimizer": skip_save_optimizer,
                "beta1": beta1,
                "beta2": beta2,
                "ema_enabled": ema_enabled,
                "ema_type": ema_type,
                "ema_decay": ema_decay,
                "ema_s": ema_s,
                "ema_scope": ema_scope,
            }
            overwatch.info(
                "Initializing VLAFSDPStrategy with the following parameters:\n"
                + json.dumps(init_args, indent=2, sort_keys=True)
            )
        super().__init__(
            vla=vla,
            device_id=device_id,
            stage=stage,
            epochs=max_epochs,
            max_steps=max_steps,
            global_batch_size=global_batch_size,
            per_device_batch_size=per_device_batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            warmup_step=warmup_step,
            max_grad_norm=max_grad_norm,
            enable_gradient_checkpointing=enable_gradient_checkpointing,
            enable_mixed_precision_training=enable_mixed_precision_training,
            reduce_in_full_precision=reduce_in_full_precision,
            mixed_precision_dtype=mixed_precision_dtype,
            worker_init_fn=worker_init_fn,
        )
        self.action_max_grad_norm = action_max_grad_norm
        self.action_lr_scheduler_type = action_lr_scheduler_type if action_lr_scheduler_type is not None else lr_scheduler_type
        self.action_learning_rate = action_learning_rate if action_learning_rate is not None else learning_rate
        self.action_weight_decay = action_weight_decay if action_weight_decay is not None else weight_decay
        self.cognition_token_weight_decay = cognition_token_weight_decay
        self.action_warmup_step = action_warmup_step if action_warmup_step is not None else warmup_step
        self.action_transformer_learning_rate = action_transformer_learning_rate if action_transformer_learning_rate is not None else self.action_learning_rate
        self.action_transformer_lr_scheduler_type = action_transformer_lr_scheduler_type if action_transformer_lr_scheduler_type is not None else self.action_lr_scheduler_type
        self.action_transformer_warmup_step = action_transformer_warmup_step if action_transformer_warmup_step is not None else self.action_warmup_step
        self.decay_step_ratio = decay_step_ratio
        self.action_decay_step_ratio = action_decay_step_ratio
        self.save_optimizer = not skip_save_optimizer
        self.betas = (beta1, beta2)
        
        # FSDP-Specific Parameters
        if sharding_strategy == "shard-grad-op":
            self.fsdp_sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        elif sharding_strategy == "full-shard":
            self.fsdp_sharding_strategy = ShardingStrategy.HYBRID_SHARD
        elif sharding_strategy == "no-shard":
            self.fsdp_sharding_strategy = ShardingStrategy.NO_SHARD
        else:
            raise ValueError(f"FSDP Sharding Strategy {sharding_strategy} is not supported!")

        assert state_dict_type == StateDictType.FULL_STATE_DICT, "Sharded state saving is not yet implemented!"
        self.fsdp_state_dict_type = state_dict_type
        self.fsdp_save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        self.fsdp_save_optimizer_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        
        print(f"Using constant gradient clipping with max_grad_norm={max_grad_norm}")
        
        # EMA configuration; actual FSDPEMA is created in run_setup() after FSDP wrap.
        self.ema_enabled = ema_enabled
        self.ema_type = ema_type
        self.ema_decay = ema_decay
        self.ema_s = ema_s
        self.ema_scope = ema_scope
        self.ema: Optional[FSDPEMA] = None

    def save_checkpoint(
        self,
        run_dir: Path,
        global_step: int,
        epoch: int,
        train_loss: Optional[float] = None,
        only_trainable: bool = True,
        is_epoch_end: bool = False,
    ) -> None:
        """Save a checkpoint to the `run_dir` only containing the state_dicts for trainable parameters by default."""
        assert isinstance(self.vla, FSDP), "FSDPStrategy.save_checkpoint assumes VLM is already wrapped in FSDP!"
        if is_epoch_end:
            checkpoint_name = f"epoch={epoch}-step={global_step}.end.ckpt"
        else:
            checkpoint_name = f"epoch={epoch}-step={global_step}.ckpt"
        checkpoint_dir = run_dir / "checkpoints"/ checkpoint_name
        if overwatch.is_rank_zero():
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        def save_with_time(state_dict, path):
            overwatch.info(f"Saving state dict to {path} start at {datetime.now()}")
            torch.save(state_dict, path)
            overwatch.info(f"Saving state dict to {path} end at {datetime.now()}")            
        
        # Summon Full State Dictionary =>> Reconstitute from Shards
        with FSDP.state_dict_type(self.vla, self.fsdp_state_dict_type, self.fsdp_save_policy, self.fsdp_save_optimizer_policy):
            model_state = self.vla.state_dict()
            if self.save_optimizer:
                optim_state = FSDP.optim_state_dict(self.vla, self.optimizer)
            meta_state = {
                "epoch": epoch,
                "global_step": global_step
            }
            if overwatch.is_rank_zero():
                with open(checkpoint_dir / "meta.json", "w") as f:
                    json.dump(meta_state, f)
            dist.barrier()
            if overwatch.is_rank_zero():
                threading.Thread(target=save_with_time, args=(model_state, checkpoint_dir / 'weights.pt')).start()
                if self.save_optimizer:
                    threading.Thread(target=save_with_time, args=(optim_state, checkpoint_dir / 'optimizer.pt')).start()

            dist.barrier()

        if self.ema is not None:
            ema_full_state = self.ema.state_dict_full(self.vla)
            if overwatch.is_rank_zero():
                threading.Thread(
                    target=save_with_time,
                    args=(ema_full_state, checkpoint_dir / 'weights_ema.pt'),
                ).start()
            dist.barrier()
        for file in os.listdir(run_dir):
            if file.endswith(".json") or file.endswith(".yaml"):
                shutil.copy(run_dir / file, checkpoint_dir / file)

    def load_optimizer_and_scheduler(self, checkpoint_folder: str, resume_step: int = 0) -> None:
        """Load a checkpoint from the specified `checkpoint_path`."""
        assert isinstance(self.vla, FSDP), "FSDPStrategy.load_optimizer_and_scheduler assumes VLM is already wrapped in FSDP!"      
        checkpoint_folder = Path(checkpoint_folder)
        optimizer_path = checkpoint_folder / "optimizer.pt"
        if not optimizer_path.exists():
            overwatch.warning(f"Optimizer checkpoint not found at {optimizer_path}!")
            return
        # Load Checkpoint =>> Note that FSDP will automatically handle device placement!
        optim_state_dict = torch.load(optimizer_path, map_location="cpu")
        with FSDP.state_dict_type(self.vla, self.fsdp_state_dict_type, FullStateDictConfig(offload_to_cpu=True, rank0_only=False), FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)):
            optim_state_dict = FSDP.optim_state_dict_to_load(self.vla, self.optimizer, optim_state_dict)
            self.optimizer.load_state_dict(optim_state_dict)
        overwatch.info(f"Loaded optimizer state dict from {optimizer_path}")

        # run_setup rebuilds lr_scheduler fresh, so a resume would re-enter warmup.
        # last_epoch counts optimizer steps and step() increments it, hence the -1.
        # Must follow the optimizer load, which overwrites each param group's lr.
        if self.lr_scheduler is not None and resume_step > 0:
            self.lr_scheduler.last_epoch = resume_step - 1
            self.lr_scheduler.step()
            overwatch.info(f"Restored LR schedule to step {resume_step}: {self.lr_scheduler.get_last_lr()}")

    def load_ema(self, checkpoint_folder: str) -> None:
        """Load EMA shadow from `weights_ema.pt` under the given checkpoint folder.
        If the file doesn't exist, keep the freshly-initialized shadow (equivalent to
        "start EMA from this step") and warn once."""
        if self.ema is None:
            return
        checkpoint_folder = Path(checkpoint_folder)
        ema_path = checkpoint_folder / "weights_ema.pt"
        if not ema_path.exists():
            overwatch.warning(
                f"EMA checkpoint not found at {ema_path}; keeping fresh shadow initialized from current weights."
            )
            return
        full_sd = torch.load(ema_path, map_location="cpu")
        self.ema.load_state_dict_full(self.vla, full_sd)
        overwatch.info(f"Loaded EMA shadow from {ema_path}")

    def run_setup(self, run_dir: Path, 
                  n_train_examples: int, 
                  auto_wrap_policy_modules,
                  checkpointing_policy_modules,
                  ) -> None:
        # Iteratively Assemble FSDP Wrapping Policy by fetching the wrapping policies for each backbone/constituent
        
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy

        auto_wrap_policy = ModuleWrapPolicy(auto_wrap_policy_modules) if auto_wrap_policy_modules is not None else None

        # Assemble the Default FSDP Mixed Precision Policy
        if self.enable_mixed_precision_training and self.mixed_precision_dtype == torch.bfloat16:
            # MixedPrecision `param_dtype` specifies *compute* dtype (for forward/backward only)
            #   => Reference: https://pytorch.org/docs/stable/fsdp.html#torch.distributed.fsdp.MixedPrecision
            reduce_buffer_dtype = torch.bfloat16 if not self.reduce_in_full_precision else torch.float32
            fsdp_precision_policy = MixedPrecision(
                param_dtype=torch.bfloat16, reduce_dtype=reduce_buffer_dtype, buffer_dtype=reduce_buffer_dtype
            )
        else:
            # If we're not using mixed precision, everything is in default full precision!
            fsdp_precision_policy = MixedPrecision(
                param_dtype=torch.float32, reduce_dtype=torch.float32, buffer_dtype=torch.float32
            )

        # Decide weight-decay exemption based on original param shapes, before FSDP flattens them.
        no_decay_map = build_no_decay_map(self.vla, cognition_token_weight_decay=self.cognition_token_weight_decay)

        # <FSDP> => note that FSDP will automatically take care of device placement (similar to `autocast`)
        self.vla = FSDP(
            self.vla,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=fsdp_precision_policy,
            sharding_strategy=self.fsdp_sharding_strategy,
            device_id=torch.cuda.current_device(),
            limit_all_gathers=True,
            use_orig_params=True,
            sync_module_states=True,
        )
        # Gradient Checkpoint Setup
        if self.enable_gradient_checkpointing:
            # For Gradient Checkpointing under FSDP --> we make the same assumption as in the DDP/other strategies; the
            #   bulk of activation memory is taken up by the LLM activations. However, unlike other strategies, we
            #   cannot rely on the HF Transformers default `gradient_checkpointing_enable()` --> FSDP breaks semantics!
            #
            # Instead, we need to write our own *NO-REENTRANT* wrapper, and apply it to the LLM's Transformer Layer.
            non_reentrant_wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

            def check_fn(submodule: nn.Module) -> bool:
                if isinstance(checkpointing_policy_modules, list) or isinstance(checkpointing_policy_modules, set):
                    return any(isinstance(submodule, module) for module in checkpointing_policy_modules)
                else:
                    return isinstance(submodule, checkpointing_policy_modules)

            # Note that the terms "activation checkpointing" and "gradient checkpointing" are synonymous!
            apply_activation_checkpointing(self.vla, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=check_fn)

        # Barrier =>> Sharding takes a minute?
        dist.barrier()

        # Create Optimizer and LR Scheduler =>> note that most of the LR Schedulers we use require `max_steps/epochs`
        #   => Optimizer should only operate on parameters that are *unfrozen* / trainable!
        n_train_examples = math.ceil(n_train_examples / self.global_batch_size) * self.global_batch_size
        if self.max_steps is None:
            num_training_steps = (n_train_examples * self.epochs) // self.global_batch_size
        else:
            num_training_steps = self.max_steps

        backbone_decay, backbone_no_decay, action_transformer_decay, action_transformer_no_decay, adapter_decay, adapter_no_decay = split_modality_collator(
            self.vla,
            no_decay_map=no_decay_map,
            verbose=False
        )
        groups = [
            {"params": backbone_decay, "weight_decay": self.weight_decay, "lr": self.learning_rate, "betas": self.betas},
            {"params": backbone_no_decay, "weight_decay": 0.0, "lr": self.learning_rate, "betas": self.betas},
            {"params": action_transformer_decay, "weight_decay": self.action_weight_decay, "lr": self.action_transformer_learning_rate, "betas": self.betas},
            {"params": action_transformer_no_decay, "weight_decay": 0.0, "lr": self.action_transformer_learning_rate, "betas": self.betas},
            {"params": adapter_decay, "weight_decay": self.action_weight_decay, "lr": self.action_learning_rate, "betas": self.betas},
            {"params": adapter_no_decay, "weight_decay": 0.0, "lr": self.action_learning_rate, "betas": self.betas},
        ]
        
        # Create Optimizer & LR Scheduler
        self.optimizer = AdamW(groups)
        lr_scheduler_list, scheduler_info_suffix = create_lr_scheduler(
            lr_scheduler_type=self.lr_scheduler_type,
            action_lr_scheduler_type=self.action_lr_scheduler_type,
            warmup_step=self.warmup_step,
            action_warmup_step=self.action_warmup_step,
            num_training_steps=num_training_steps,
            action_transformer_lr_scheduler_type=self.action_transformer_lr_scheduler_type,
            action_transformer_warmup_step=self.action_transformer_warmup_step,
            decay_step_ratio=self.decay_step_ratio,
            action_decay_step_ratio=self.action_decay_step_ratio,
        )
        
        # Apply different lr_lambda to each param group: [backbone_decay, backbone_no_decay, at_decay, at_no_decay, adapter_decay, adapter_no_decay]
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lr_scheduler_list,
        )

        # Finalize Setup =>> Log!
        scheduler_info = "\n".join([f"         |-> {line}" for line in scheduler_info_suffix.strip().split("\n")])
        overwatch.info(
            "FSDP Full-Shard Strategy =>> Finalized Training Setup:\n"
            f"         |-> Global (Effective) Batch Size = {self.global_batch_size}\n"
            f"         |-> Per-Device Batch Size = {self.per_device_batch_size}\n"
            f"         |-> Distributed World Size = {overwatch.world_size()}\n"
            f"         |-> Gradient Accumulation Steps = {self.grad_accumulation_steps}\n\n"
            f"         |-> Backbone FSDP Gradient Checkpointing = {self.enable_gradient_checkpointing}\n"
            f"         |-> Use FSDP Mixed Precision = {self.enable_mixed_precision_training}\n"
            f"                 |-> Parameter Precision = {fsdp_precision_policy.param_dtype}\n"
            f"                 |-> Reduction Precision = {fsdp_precision_policy.reduce_dtype}\n"
            f"                 |-> Buffer Precision = {fsdp_precision_policy.buffer_dtype}\n\n"
            + scheduler_info +
            f"         |-> Learning Rate = {self.learning_rate}\n"
            f"         |-> Action Module Learning Rate = {self.action_learning_rate}\n"
            f"         |-> Action Transformer Learning Rate = {self.action_transformer_learning_rate}\n"
            f"         |-> Weight Decay = {self.weight_decay}\n"
            f"         |-> Action Module Weight Decay = {self.action_weight_decay}\n"
            f"         |-> Cognition Token Weight Decay = {self.cognition_token_weight_decay}\n"
            f"         |-> Dataset Size = {n_train_examples} Examples\n"
            f"         |-> Max Steps = {num_training_steps}\n"
        )

        # Save param groups info once to run_dir
        if overwatch.is_rank_zero():
            save_param_groups_info(self.vla, no_decay_map, Path(run_dir) / "param_groups.json")

        # Initialize EMA after FSDP wrap + optimizer are built.
        if self.ema_enabled:
            self.ema = FSDPEMA(
                self.vla,
                ema_type=self.ema_type,
                decay=self.ema_decay,
                s=self.ema_s,
                scope=self.ema_scope,
            )
            n_shadow = len(self.ema.shadow)
            if self.ema_type == "karras":
                overwatch.info(
                    f"EMA enabled: type=karras, scope={self.ema_scope}, "
                    f"decay={self.ema_decay}, shadowed_params={n_shadow}"
                )
            else:
                overwatch.info(
                    f"EMA enabled: type=edm2, scope={self.ema_scope}, "
                    f"s={self.ema_s}, gamma={self.ema.gamma:.4f}, shadowed_params={n_shadow}"
                )

    def clip_grad_norm(self, global_step) -> dict:
        """Clip gradients and compute gradient norm metrics."""
        # Note =>> FSDP uses a custom `clip_grad_norm_` function; requires *uniform grad dtype*
        if self.action_max_grad_norm is None:
            norm_stats = clip_grad_norm_and_compute_metrics_by_group(
                self.vla, 
                max_grad_norm=self.max_grad_norm,
                action_max_grad_norm=self.max_grad_norm,
                compute_weight_norm=True,
                do_clip=False,
            )
            grad_norm = self.vla.clip_grad_norm_(max_norm=self.max_grad_norm)
            norm_stats["norms/total_grad_norm"] = grad_norm.item()
        else:
            # Clip gradients separately for backbone and action module parameters
            vlm_max_grad_norm = self.max_grad_norm
            norm_stats = clip_grad_norm_and_compute_metrics_by_group(
                self.vla, 
                max_grad_norm=vlm_max_grad_norm,
                action_max_grad_norm=self.action_max_grad_norm,
                compute_weight_norm=True,
                do_clip=True,
            )
            norm_stats["norms/vlm_grad_clip_value"] = vlm_max_grad_norm
        return norm_stats
    
    def run_training(
        self,
        dataloader,
        metrics: VLAMetrics,
        save_interval: int = 2500,
        epoch_save_interval: int = 1,
        start_epoch: int = 0,
        start_global_step: int = 0,
        save_full_model: bool = True,
        viz_cfg: Optional[dict] = None,
    ) -> None:
        """Run the VLA training loop for the given `dataset` and `collator`; log losses, action metrics to `metrics`."""
        # === Train ===
        status = metrics.get_status()
        with tqdm(
            total=(self.epochs * (len(dataloader) // self.grad_accumulation_steps)) if self.max_steps is None else self.max_steps,
            desc=status,
            leave=False,
            disable=not overwatch.is_rank_zero(),
            initial=start_global_step,
        ) as progress:
            train_idx = 0
            import gc
            # Disable GC in main process only; workers re-enable via worker_init_function.
            gc.disable()
            gc.collect()
            for epoch in range(start_epoch, self.epochs):
                self.vla.train()
                self.optimizer.zero_grad()
                for batch in dataloader:
                    with torch.autocast(
                        "cuda", dtype=self.mixed_precision_dtype, enabled=self.enable_mixed_precision_training
                    ):
                        prediction = self.vla.forward(
                            global_step=metrics.global_step,
                            **batch,
                        )
                        loss = prediction["loss"]

                    # Commit Loss =>> Backward!
                    kwargs = {}
                    for key, value in prediction.items():
                        if key not in ["loss", "logits", "action_logits"]:
                            kwargs[key] = value

                    metrics.commit(
                        loss=loss,
                        **kwargs,
                    )
                    normalized_loss = loss / self.grad_accumulation_steps
                    normalized_loss.backward()

                    # === Gradient Step ===
                    # Step =>> Only if Done w/ Gradient Accumulation
                    if (train_idx + 1) % self.grad_accumulation_steps == 0:
                        norm_stats = self.clip_grad_norm(global_step=metrics.global_step)
                        
                        # Optimizer & LR Scheduler Step
                        self.optimizer.step()

                        if self.ema is not None:
                            self.ema.update(self.vla, metrics.global_step)

                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()
                        # Push Metrics
                        lr_dict = {}
                        # Get the appropriate learning rate for logging
                        lrs = self.lr_scheduler.get_last_lr()
                        if len(lrs) == 6:
                            lr_dict['learning_rate/backbone_decay_lr'] = lrs[0]
                            lr_dict['learning_rate/backbone_no_decay_lr'] = lrs[1]
                            lr_dict['learning_rate/action_transformer_decay_lr'] = lrs[2]
                            lr_dict['learning_rate/action_transformer_no_decay_lr'] = lrs[3]
                            lr_dict['learning_rate/adapter_decay_lr'] = lrs[4]
                            lr_dict['learning_rate/adapter_no_decay_lr'] = lrs[5]
                            current_lr = lr_dict['learning_rate/backbone_decay_lr']
                        elif len(lrs) == 4:
                            # For multi-group scheduler (backbone-freeze-warmup, backbone-freeze-head-linear-warmup)
                            lr_dict['learning_rate/backbone_decay_lr'] = lrs[0]  # backbone decay learning rate
                            lr_dict['learning_rate/backbone_no_decay_lr'] = lrs[1]  # backbone no decay learning rate
                            lr_dict['learning_rate/action_decay_lr'] = lrs[2]  # action decay learning rate
                            lr_dict['learning_rate/action_no_decay_lr'] = lrs[3]  # action no decay learning rate
                            current_lr = lr_dict['learning_rate/backbone_decay_lr']  # backbone learning rate
                        else:
                            current_lr = lrs[0]
                        
                        # Build metrics dict, only include norm_stats if computed this step
                        metrics_kwargs = {
                            "update_step_time": True,
                            "global_step": metrics.global_step + 1,
                            "epoch": epoch,
                            "lr": current_lr,
                            **lr_dict
                        }
                        if norm_stats is not None:
                            metrics_kwargs.update(norm_stats)
                        metrics.commit(**metrics_kwargs)
                        status = metrics.push()

                        # GT only: flow matching has no single-forward prediction,
                        # and sampling under FSDP mid-training corrupts optim-state.
                        # Pred-vs-GT is an offline, checkpoint-driven step.
                        if (
                            viz_cfg is not None
                            and viz_cfg.get("enabled", False)
                            and overwatch.is_rank_zero()
                            and metrics.global_step > 0
                            and (metrics.global_step % int(viz_cfg.get("interval", 500)) == 0)
                        ):
                            from cogact.training.gt_traj_viz import log_gt_trajectory
                            log_gt_trajectory(
                                dataloader,
                                metrics.global_step,
                                batch=batch,
                                action_chunk_size=int(viz_cfg.get("action_chunk_size", 30)),
                                n_frames=int(viz_cfg.get("n_frames", 4)),
                            )

                        # Check for Save Interval or Max Steps & Save Checkpoint
                        if (terminate := (self.max_steps is not None and metrics.global_step >= self.max_steps)) or (
                            (metrics.global_step % save_interval) == 0) or (metrics.global_step < 10000 and (metrics.global_step % 2500) == 0):
                            self.save_checkpoint(
                                metrics.run_dir, metrics.global_step, epoch, loss.item(), only_trainable=not save_full_model
                            )

                        if terminate:
                            return
                    train_idx += 1

                    if train_idx % int(os.environ.get("GC_INTERVAL", "1000")) == 0:
                        gc.collect()

                    # Update Progress Bar
                    progress.set_description(status)
                    progress.update()
                if (epoch + 1) % epoch_save_interval == 0:
                    self.save_checkpoint(
                        metrics.run_dir, metrics.global_step, epoch, loss.item(), only_trainable=not save_full_model, is_epoch_end=True
                    )
