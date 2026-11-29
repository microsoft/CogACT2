"""Weighted action losses with optional per-component Huber errors."""

import torch
import numpy as np
from cogact.datasets.utils.action_feature import ActionFeature
from cogact.models.loss.base_loss import BaseLossCalculator


class SimpleLossCalculator(BaseLossCalculator):
    """Masked robot/human/vision losses with MSE, optional Huber and timestep buckets."""

    # Loss name -> ActionFeature slices of the action vector. A name with several
    # slices (e.g. left / right arm) averages their per-slice masked losses.
    BASIC_LOSS_SLICES = {
        # Robot gripper components
        'gripper_trans':       [ActionFeature.ROBOT_LEFT_TRANS, ActionFeature.ROBOT_RIGHT_TRANS],
        'gripper_rot':         [ActionFeature.ROBOT_LEFT_ROT, ActionFeature.ROBOT_RIGHT_ROT],
        'robot_space_trans':   [ActionFeature.ROBOT_SPACE_LEFT_TRANS,
                                ActionFeature.ROBOT_SPACE_RIGHT_TRANS],
        'robot_space_rot':     [ActionFeature.ROBOT_SPACE_LEFT_ROT,
                                ActionFeature.ROBOT_SPACE_RIGHT_ROT],
        'local_trans':         [ActionFeature.LOCAL_LEFT_TRANS, ActionFeature.LOCAL_RIGHT_TRANS],
        'local_rot':           [ActionFeature.LOCAL_LEFT_ROT_6D, ActionFeature.LOCAL_RIGHT_ROT_6D],
        'gripper_open':        [ActionFeature.ROBOT_LEFT_GRIPPER, ActionFeature.ROBOT_RIGHT_GRIPPER],
        'joint':               [ActionFeature.ROBOT_LEFT_JOINTS, ActionFeature.ROBOT_RIGHT_JOINTS],
        'progress':            [ActionFeature.PROGRESS],
        # Both arms as one contiguous span, not an average of two slices
        'gripper_all':         [(ActionFeature.ROBOT_LEFT_ALL[0], ActionFeature.ROBOT_RIGHT_ALL[1])],
        # Human hand components (zero-masked when absent)
        'human_left_trans':    [ActionFeature.HUMAN_LEFT_TRANS],
        'human_left_rot':      [ActionFeature.HUMAN_LEFT_ROT],
        'human_left_joints':   [ActionFeature.HUMAN_LEFT_MANO_EULER],
        'human_right_trans':   [ActionFeature.HUMAN_RIGHT_TRANS],
        'human_right_rot':     [ActionFeature.HUMAN_RIGHT_ROT],
        'human_right_joints':  [ActionFeature.HUMAN_RIGHT_MANO_EULER],
        # Vision-task and camera-frame components, zero-masked when absent.
        'image_xy':            [ActionFeature.IMAGE_XY],
        'point_xyz':           [ActionFeature.POINT_XYZ],
        'cam_robot_trans':     [ActionFeature.CAM_ROBOT_LEFT_TRANS, ActionFeature.CAM_ROBOT_RIGHT_TRANS],
        'cam_robot_rot':       [ActionFeature.CAM_ROBOT_LEFT_ROT_6D, ActionFeature.CAM_ROBOT_RIGHT_ROT_6D],
        'cam_robot_gripper':   [ActionFeature.CAM_ROBOT_LEFT_GRIPPER, ActionFeature.CAM_ROBOT_RIGHT_GRIPPER],
        'bbox_pose_trans':     [ActionFeature.BBOX_3D_POSE_TRANS],
        'bbox_pose_rot':       [ActionFeature.BBOX_3D_POSE_ROT_6D],
        'bbox_pose_size':      [ActionFeature.BBOX_3D_POSE_SIZE],
    }

    # Components logged per timestep bucket.
    BUCKET_LOSS_NAMES = (
        'gripper_trans', 'gripper_rot', 'robot_space_trans', 'robot_space_rot',
        'local_trans', 'local_rot', 'gripper_open')

    # Config-facing ``huber_clamp_losses`` names -> the slices they clamp.
    HUBER_CLAMP_NAME_TO_SLICES = {
        "point_xyz":       BASIC_LOSS_SLICES['point_xyz'],
        "cam_robot_trans": BASIC_LOSS_SLICES['cam_robot_trans'],
    }

    def __init__(self,
                 trans_weight=1.0,
                 rot_weight=1.0,
                 gripper_weight=1.0,
                 joint_weight=1.0,
                 human_trans_weight=1.0,
                 human_rot_weight=1.0,
                 human_mano_weight=1.0,
                 progress_weight=0.0,
                 image_xy_weight=1.0,
                 point_xyz_weight=1.0,
                 cam_robot_trans_weight=1.0,
                 cam_robot_rot_weight=1.0,
                 cam_robot_gripper_weight=1.0,
                 bbox_pose_trans_weight=1.0,
                 bbox_pose_rot_weight=1.0,
                 bbox_pose_size_weight=1.0,
                 rotation_type='6d',
                 huber_clamp_losses=None,
                 enable_bucket_loss=True):
        """Initialize loss calculator with weights.

        Args:
            trans_weight: Weight for translation loss.
            rot_weight: Weight for rotation loss.
            gripper_weight: Weight for gripper open/close loss.
            joint_weight: Weight for joint angle loss.
            human_trans_weight: Weight for human hand translation loss.
            human_rot_weight: Weight for human hand rotation loss.
            human_mano_weight: Weight for human MANO joint loss.
            progress_weight: Weight for progress indicator loss.
            image_xy_weight: Weight for IMAGE_XY 2D image-plane loss.
            point_xyz_weight: Weight for POINT_XYZ camera-frame xyz loss.
            cam_robot_trans_weight: Weight for camera-frame arm translation loss.
            cam_robot_rot_weight: Weight for camera-frame arm rotation loss.
            cam_robot_gripper_weight: Weight for camera-frame arm gripper loss.
            bbox_pose_trans_weight: Weight for bounding-box translation loss.
            bbox_pose_rot_weight: Weight for bounding-box rotation loss.
            bbox_pose_size_weight: Weight for bounding-box size loss.
            rotation_type: Rotation representation type ('6d', '6d_xy_first', etc.).
            huber_clamp_losses: Optional ``{name, threshold}`` entries for
                point_xyz or cam_robot_trans; default empty. Errors are quadratic
                up to threshold, then linear with gradient magnitude 2*threshold.
            enable_bucket_loss: Whether to compute per-timestep bucket losses.

        Returns:
            None.
        """
        self.trans_weight = trans_weight
        self.rot_weight = rot_weight
        self.human_trans_weight = human_trans_weight
        self.human_rot_weight = human_rot_weight
        self.human_mano_weight = human_mano_weight
        self.gripper_weight = gripper_weight
        self.joint_weight = joint_weight
        self.progress_weight = progress_weight
        self.image_xy_weight = image_xy_weight
        self.point_xyz_weight = point_xyz_weight
        self.cam_robot_trans_weight = cam_robot_trans_weight
        self.cam_robot_rot_weight = cam_robot_rot_weight
        self.cam_robot_gripper_weight = cam_robot_gripper_weight
        self.bbox_pose_trans_weight = bbox_pose_trans_weight
        self.bbox_pose_rot_weight = bbox_pose_rot_weight
        self.bbox_pose_size_weight = bbox_pose_size_weight
        self.rotation_type = rotation_type
        self.enable_bucket_loss = enable_bucket_loss
        self.huber_clamp_losses = list(huber_clamp_losses or [])
        for item in self.huber_clamp_losses:
            assert item["name"] in self.HUBER_CLAMP_NAME_TO_SLICES, \
                f"unknown huber_clamp_losses name={item['name']!r}"
    
    @staticmethod
    def compute_masked_component_loss(square_delta, x_weight, start, end, keep_batch_dim=False):
        """Compute masked loss for a specific feature component.
        
        Args:
            square_delta: Per-element MSE or Huber error [B, T, D]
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
            square_delta: Per-element MSE or Huber error [B, T, D]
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
        """Aggregate per-element errors for all components in ``BASIC_LOSS_SLICES``.

        Args:
            square_delta: Per-element MSE or Huber error [B, T, D]
            x_weight: Weight mask [B, T, D]
            keep_batch_dim: If True, return per-instance losses

        Returns:
            Dictionary of component losses
        """
        return {
            name: self.compute_slice_group_loss(
                square_delta, x_weight, slices, keep_batch_dim)
            for name, slices in self.BASIC_LOSS_SLICES.items()
        }

    def compute_bucket_losses(self, square_delta, x_weight, timestep, basic_losses):
        """Compute per-timestep bucket losses for analysis.
        
        Args:
            square_delta: Per-element MSE or Huber error [B, T, D]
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
                square_delta, x_weight, self.BASIC_LOSS_SLICES[name],
                keep_batch_dim=True)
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
        """Compute weighted masked MSE or configured Huber losses over action components.

        Args:
            score: Predicted action ``[B, T, D]``.
            target: Ground truth action ``[B, T, D]``.
            x_mask: Action mask ``[B, T, D]``.
            timestep: Timestep values ``[B]`` (optional, for bucket losses).
            global_step: Unused optional training-step argument, default None.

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

        # 1. Per-component losses after optional Huber transformation
        basic_losses = self.compute_basic_losses(square_delta, x_weight)

        # 2. Weighted total
        total_loss = (
            basic_losses['gripper_trans'] * self.trans_weight +
            basic_losses['gripper_rot'] * self.rot_weight +
            basic_losses['robot_space_trans'] * self.trans_weight +
            basic_losses['robot_space_rot'] * self.rot_weight +
            basic_losses['local_trans'] * self.trans_weight +
            basic_losses['local_rot'] * self.rot_weight +
            basic_losses['gripper_open'] * self.gripper_weight +
            basic_losses['joint'] * self.joint_weight +
            basic_losses['progress'] * self.progress_weight +
            basic_losses['human_left_trans'] / 2 * self.human_trans_weight +
            basic_losses['human_left_rot'] / 2 * self.human_rot_weight +
            basic_losses['human_left_joints'] / 2 * self.human_mano_weight +
            basic_losses['human_right_trans'] / 2 * self.human_trans_weight +
            basic_losses['human_right_rot'] / 2 * self.human_rot_weight +
            basic_losses['human_right_joints'] / 2 * self.human_mano_weight +
            basic_losses['image_xy'] * self.image_xy_weight +
            basic_losses['point_xyz'] * self.point_xyz_weight +
            basic_losses['cam_robot_trans'] * self.cam_robot_trans_weight +
            basic_losses['cam_robot_rot'] * self.cam_robot_rot_weight +
            basic_losses['cam_robot_gripper'] * self.cam_robot_gripper_weight +
            basic_losses['bbox_pose_trans'] * self.bbox_pose_trans_weight +
            basic_losses['bbox_pose_rot'] * self.bbox_pose_rot_weight +
            basic_losses['bbox_pose_size'] * self.bbox_pose_size_weight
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
            'robot_space_trans': basic_losses['robot_space_trans'],
            'robot_space_rot': basic_losses['robot_space_rot'],
            'local_trans': basic_losses['local_trans'],
            'local_rot': basic_losses['local_rot'],
            'gripper_open': basic_losses['gripper_open'],
            'joint': basic_losses['joint'],
            'progress': basic_losses['progress'],
            'human_left_trans': basic_losses['human_left_trans'],
            'human_left_rot': basic_losses['human_left_rot'],
            'human_left_joints': basic_losses['human_left_joints'],
            'human_right_trans': basic_losses['human_right_trans'],
            'human_right_rot': basic_losses['human_right_rot'],
            'human_right_joints': basic_losses['human_right_joints'],
            'image_xy': basic_losses['image_xy'],
            'point_xyz': basic_losses['point_xyz'],
            'cam_robot_trans': basic_losses['cam_robot_trans'],
            'cam_robot_rot': basic_losses['cam_robot_rot'],
            'cam_robot_gripper': basic_losses['cam_robot_gripper'],
            'bbox_pose_trans': basic_losses['bbox_pose_trans'],
            'bbox_pose_rot': basic_losses['bbox_pose_rot'],
            'bbox_pose_size': basic_losses['bbox_pose_size'],
        }

        # 4. Optional bucket losses
        if timestep is not None:
            loss_dict.update(self.compute_bucket_losses(square_delta, x_weight, timestep, basic_losses))

        return loss_dict
    
