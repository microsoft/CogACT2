"""Simple Loss Calculator — weighted MSE only, no derivative / special losses."""

import torch
import numpy as np
from cogact.datasets.utils.action_feature import ActionFeature
from cogact.models.loss.base_loss import BaseLossCalculator


def clamp_large_values(x, threshold=1e-2):
    """Clamp large values using logarithmic scaling."""
    large_mask = x > threshold
    x[large_mask] = torch.log(x[large_mask] - threshold + 1) + threshold
    return x


class SimpleLossCalculator(BaseLossCalculator):
    """Lightweight loss calculator with only basic MSE losses.

    Implements weighted MSE losses for robot translation, rotation, gripper,
    joints, and progress, with optional per-timestep bucket losses.

    Example:
        >>> calculator = SimpleLossCalculator(trans_weight=2.0, rot_weight=1.5)
        >>> loss_dict = calculator.compute_loss(score, target, x_mask, timestep)
    """

    # Loss name -> ActionFeature slices of the action vector. A name with several
    # slices (e.g. left / right arm) averages their per-slice masked losses.
    # Subclasses extend this dict to add loss terms.
    BASIC_LOSS_SLICES = {
        # Robot gripper components
        'gripper_trans':       [ActionFeature.ROBOT_LEFT_TRANS, ActionFeature.ROBOT_RIGHT_TRANS],
        'gripper_rot':         [ActionFeature.ROBOT_LEFT_ROT, ActionFeature.ROBOT_RIGHT_ROT],
        'gripper_open':        [ActionFeature.ROBOT_LEFT_GRIPPER, ActionFeature.ROBOT_RIGHT_GRIPPER],
        'joint':               [ActionFeature.ROBOT_LEFT_JOINTS, ActionFeature.ROBOT_RIGHT_JOINTS],
        'progress':            [ActionFeature.PROGRESS],
        # Both arms as one contiguous span, not an average of two slices
        'gripper_all':         [(ActionFeature.ROBOT_LEFT_ALL[0], ActionFeature.ROBOT_RIGHT_ALL[1])],
    }

    # Components logged per timestep bucket.
    BUCKET_LOSS_NAMES = ('gripper_trans', 'gripper_rot', 'gripper_open')

    # Config-facing ``huber_clamp_losses`` names -> the slices they clamp.
    HUBER_CLAMP_NAME_TO_SLICES = {
        "trans":             BASIC_LOSS_SLICES['gripper_trans'],
        "rot":               BASIC_LOSS_SLICES['gripper_rot'],
        "gripper_open":      BASIC_LOSS_SLICES['gripper_open'],
        "joint":             BASIC_LOSS_SLICES['joint'],
    }

    def __init__(self,
                 trans_weight=1.0,
                 rot_weight=1.0,
                 gripper_weight=1.0,
                 joint_weight=1.0,
                 progress_weight=0.0,
                 rotation_type='6d',
                 enable_clamping=False,
                 clamp_threshold_step=1000,
                 clamp_base_threshold=1e-2,
                 huber_clamp_losses=None,
                 enable_bucket_loss=True):
        """Initialize loss calculator with weights.

        Args:
            trans_weight: Weight for translation loss.
            rot_weight: Weight for rotation loss.
            gripper_weight: Weight for gripper open/close loss.
            joint_weight: Weight for joint angle loss.
            progress_weight: Weight for progress indicator loss.
            rotation_type: Rotation representation type ('6d', '6d_xy_first', etc.).
            huber_clamp_losses: Optional list of dicts ``{name, threshold}``.
                For each entry, applies a Huber-like clamp on the per-element
                absolute error of the ActionFeature slice(s) mapped by
                ``HUBER_CLAMP_NAME_TO_SLICES[name]``. |err| <= threshold stays
                quadratic; |err| > threshold uses a linear extension so
                gradients stay alive at the boundary (instead of going to 0
                like a hard clamp). Default empty (no clamp).
            enable_bucket_loss: Whether to compute per-timestep bucket losses.
        """
        self.trans_weight = trans_weight
        self.rot_weight = rot_weight
        self.gripper_weight = gripper_weight
        self.joint_weight = joint_weight
        self.progress_weight = progress_weight
        self.rotation_type = rotation_type
        self.enable_bucket_loss = enable_bucket_loss
        self.enable_clamping = enable_clamping
        self.clamp_threshold_step = clamp_threshold_step
        self.clamp_base_threshold = clamp_base_threshold
        self.huber_clamp_losses = list(huber_clamp_losses or [])
        for item in self.huber_clamp_losses:
            assert item["name"] in self.HUBER_CLAMP_NAME_TO_SLICES, \
                f"unknown huber_clamp_losses name={item['name']!r}"
    
    @staticmethod
    def compute_masked_component_loss(square_delta, x_weight, start, end, keep_batch_dim=False):
        """Compute masked loss for a specific feature component.
        
        Args:
            square_delta: Squared error [B, T, D]
            x_weight: Weight mask [B, T, D]
            start: Start index of feature
            end: End index of feature
            keep_batch_dim: If True, return [B], else scalar
            
        Returns:
            Loss value (scalar or [B] tensor)
        """
        if keep_batch_dim:
            s = square_delta[:, :, start:end].sum(dim=list(range(1, square_delta.dim())))
            n = x_weight[:, :, start:end].sum(dim=list(range(1, x_weight.dim())))
            return s / (n + 1e-8)
        else:
            s = square_delta[:, :, start:end].sum()
            n = x_weight[:, :, start:end].sum()
            return s / n if n > 0 else 0
    
    @classmethod
    def compute_slice_group_loss(cls, square_delta, x_weight, slices, keep_batch_dim=False):
        """Average the masked losses of several feature slices.

        Args:
            square_delta: Squared error [B, T, D]
            x_weight: Weight mask [B, T, D]
            slices: Iterable of ``(start, end)`` feature slices
            keep_batch_dim: If True, return [B], else scalar

        Returns:
            Loss value (scalar or [B] tensor)
        """
        total = sum(
            cls.compute_masked_component_loss(square_delta, x_weight, start, end, keep_batch_dim)
            for start, end in slices
        )
        return total / len(slices)

    def compute_basic_losses(self, square_delta, x_weight, keep_batch_dim=False):
        """Compute basic MSE losses for all components in ``BASIC_LOSS_SLICES``.

        Args:
            square_delta: Squared error [B, T, D]
            x_weight: Weight mask [B, T, D]
            keep_batch_dim: If True, return per-instance losses

        Returns:
            Dictionary of component losses
        """
        return {
            name: self.compute_slice_group_loss(square_delta, x_weight, slices, keep_batch_dim)
            for name, slices in self.BASIC_LOSS_SLICES.items()
        }

    def compute_bucket_losses(self, square_delta, x_weight, timestep, basic_losses):
        """Compute per-timestep bucket losses for analysis.
        
        Args:
            square_delta: Squared error [B, T, D]
            x_weight: Weight mask [B, T, D]
            timestep: Timestep values [B]
            basic_losses: Basic loss dict (for checking if losses > 0)
            
        Returns:
            Dictionary of bucket losses
        """
        if not self.enable_bucket_loss:
            return {}

        bucket_losses = {}

        # Per-instance losses for the components tracked per timestep bucket
        per_instance = {
            name: self.compute_slice_group_loss(
                square_delta, x_weight, self.BASIC_LOSS_SLICES[name], keep_batch_dim=True)
            for name in self.BUCKET_LOSS_NAMES
        }

        # Bin by timestep
        time_bin = np.digitize(timestep.float().cpu().numpy(), np.linspace(0, 1, 11)) - 1

        for i in range(10):
            selected = time_bin == i
            if selected.sum() == 0:
                continue
            for name, value in per_instance.items():
                if basic_losses[name] > 0:
                    bucket_losses[f"bin_{name}/{i}"] = value[selected].mean()

        return bucket_losses
    
    def compute_loss(self, score, target, x_mask, timestep=None, global_step=None):
        """Compute weighted MSE losses over action components.

        Args:
            score: Predicted action ``[B, T, D]``.
            target: Ground truth action ``[B, T, D]``.
            x_mask: Action mask ``[B, T, D]``.
            timestep: Timestep values ``[B]`` (optional, for bucket losses).
            global_step: Unused, kept for interface compatibility.

        Returns:
            Dictionary with ``'loss'`` (total scalar) and per-component losses.
        """
        # Squared error masked by valid positions
        square_delta = (score.to(torch.float32) - target.to(torch.float32)) ** 2 * x_mask
        x_weight = x_mask.to(torch.float32)

        # Generic per-slice Huber clamp driven by huber_clamp_losses list.
        # Each entry {name, threshold} maps to one or more ActionFeature slices
        # via HUBER_CLAMP_NAME_TO_SLICES.
        if self.huber_clamp_losses:
            err_abs = (score.to(torch.float32) - target.to(torch.float32)).abs()
            square_delta = square_delta.clone()
            for item in self.huber_clamp_losses:
                th = float(item["threshold"])
                for s2, e2 in self.HUBER_CLAMP_NAME_TO_SLICES[item["name"]]:
                    err_slice = err_abs[..., s2:e2]
                    huber_slice = torch.where(
                        err_slice <= th,
                        err_slice * err_slice,
                        2.0 * th * err_slice - th * th,
                    )
                    square_delta[..., s2:e2] = huber_slice * x_mask[..., s2:e2]

        # Apply clamping if needed
        if self.enable_clamping:
            assert global_step is not None, "Global step must be provided for clamping"
            if global_step > self.clamp_threshold_step:
                square_delta = clamp_large_values(square_delta, self.clamp_base_threshold)
            
        # 1. Basic MSE losses
        basic_losses = self.compute_basic_losses(square_delta, x_weight)

        # 2. Weighted total
        total_loss = (
            basic_losses['gripper_trans'] * self.trans_weight +
            basic_losses['gripper_rot'] * self.rot_weight +
            basic_losses['gripper_open'] * self.gripper_weight +
            basic_losses['joint'] * self.joint_weight +
            basic_losses['progress'] * self.progress_weight
        )

        # Fallback when the entire mask is empty
        if x_weight.sum() == 0:
            total_loss = square_delta[0, 0, 0]

        # 3. Build output dict
        loss_dict = {
            'loss': total_loss,
            'gripper_7d': basic_losses['gripper_all'],
            'trans': basic_losses['gripper_trans'],
            'rot': basic_losses['gripper_rot'],
            'gripper_open': basic_losses['gripper_open'],
            'joint': basic_losses['joint'],
            'progress': basic_losses['progress'],
        }

        # 4. Optional bucket losses
        if timestep is not None:
            loss_dict.update(self.compute_bucket_losses(square_delta, x_weight, timestep, basic_losses))

        return loss_dict
    
