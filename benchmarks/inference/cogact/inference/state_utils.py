# Source: cogact/inference/state_utils.py

"""Checkpoint-aware filtering of robot joint observations."""
import numpy as np
from scipy.spatial.transform import Rotation


def robotwin_world_to_reference(dataset_params, dataset_class):
    """Resolve RoboTwin's optional rotated robot frame from checkpoint settings.

    Args:
        dataset_params: Mapping with common and per-dataset settings; dataset
            overrides take precedence. The rotation flag defaults to False.
        dataset_class: str identifying the inference dataset.

    Returns:
        np.ndarray (4,4) world-to-robot transform for RoboTwin robot-space
        checkpoints with robot_space_rotate_z_90 enabled, otherwise None.
        The rotated frame has x-forward/y-left/z-up axes.
    """
    params = {**dataset_params["common"], **dataset_params.get(dataset_class, {})}
    if (dataset_class != "RobotwinEpisodicDataset"
            or not params.get("robot_space_rotate_z_90", False)
            or "robot" not in params["action_space"].split("+")):
        return None
    world_to_robot = np.eye(4, dtype=np.float32)
    world_to_robot[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    return world_to_robot


def filter_joint_state(state, dataset_params, dataset_class, has_left, has_right):
    """Validate required joint observations and discard untrained joint features.

    Args:
        state: dict of one sample's state features; joint arrays have shape (D,).
        dataset_params: dict containing effective common settings and per-dataset
            joint_dof. state_space defaults to action_space when unspecified.
        dataset_class: str key selecting the dataset's joint_dof (6 or 7).
        has_left: bool indicating whether the model uses the left robot arm.
        has_right: bool indicating whether the model uses the right robot arm.

    Returns:
        dict: Shallow copy with only configured joint keys. Missing required keys
            raise KeyError; incorrect joint shapes raise ValueError before masking.
    """
    common = dataset_params['common']
    space = common.get('state_space', common.get('action_space', 'robot'))
    result = {key: value for key, value in state.items() if '_JOINTS' not in key}
    if space == 'joint':
        pose_prefixes = ('ROBOT_LEFT_ROT_', 'ROBOT_RIGHT_ROT_')
        result = {key: value for key, value in result.items()
                  if key not in ('ROBOT_LEFT_TRANS', 'ROBOT_RIGHT_TRANS')
                  and not key.startswith(pose_prefixes)}
    if 'joint' in space.split('+'):
        dof = int(dataset_params[dataset_class]['joint_dof'])
        if dof not in (6, 7):
            raise ValueError(f'Unsupported joint_dof={dof}; expected 6 or 7')
        for side, enabled in [('LEFT', has_left), ('RIGHT', has_right)]:
            if not enabled:
                continue
            key = f'ROBOT_{side}_JOINTS_6DOF' if dof == 6 else f'ROBOT_{side}_JOINTS'
            joints = np.asarray(state[key], dtype=np.float32)
            if joints.shape != (dof,):
                raise ValueError(f'{key} must have shape ({dof},), got {joints.shape}')
            result[key] = joints
    return result
