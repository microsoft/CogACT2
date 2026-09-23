"""
Interpolation utilities for robot trajectories.

Provides functions for interpolating translation, rotation, and gripper signals
between keyframes to generate smooth trajectories at desired frame rates.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp


def pad_or_interpolate_action_chunk(right_trans, right_rot, right_gripper, target_length, action_chunk_fill_mode, padding_extra_length=5):
    """Pad or interpolate a (trans, rot, gripper) trajectory to ``target_length``.

    Returns
    -------
    trans, rot, gripper : np.ndarray
        Length-aligned trajectories of shape ``(target_length, ...)``.
    loss_valid_length : int
        Hard-mask boundary used by the ``mask_padding_action`` path: callers
        that opt into hard masking should zero out
        ``action_feature_mask[loss_valid_length:]``. Equals
        ``min(target_length, n_input + padding_extra_length)``.
        NOT the same as ``n_input``; it includes the ``padding_extra_length``
        tolerance that lets a few padded steps still contribute to the loss.
    """
    n_input = right_trans.shape[0]

    if action_chunk_fill_mode == "padding":
        loss_valid_length = min(target_length, n_input + padding_extra_length)
        if n_input < target_length:
            pad_size = target_length - n_input
            right_trans = np.concatenate([right_trans, np.tile(right_trans[-1:], (pad_size, 1))], axis=0)
            right_rot = np.concatenate([right_rot, np.tile(right_rot[-1:], (pad_size, 1, 1))], axis=0)
            right_gripper = np.concatenate([right_gripper, np.tile(right_gripper[-1:], (pad_size, 1))], axis=0)
        else:
            right_trans = right_trans[:target_length]
            right_rot = right_rot[:target_length]
            right_gripper = right_gripper[:target_length]
    elif action_chunk_fill_mode == "interpolation":
        loss_valid_length = target_length
        right_trans = right_trans[:target_length]
        right_rot = right_rot[:target_length]
        right_gripper = right_gripper[:target_length]
        if n_input < target_length:
            right_trans = interpolate_translation(right_trans, target_length, kind='linear')
            right_rot = interpolate_rotation(right_rot, target_length)
            right_gripper = interpolate_gripper(right_gripper, target_length, kind='nearest')
    else:
        raise NotImplementedError(f"Unknown action_chunk_fill_mode: {action_chunk_fill_mode}")
    return right_trans, right_rot, right_gripper, loss_valid_length


def interpolate_translation(t_in, m_target, kind='linear'):
    """
    Interpolates translation vectors.
    
    Args:
        t_in (np.ndarray): Input shape [n, 3]
        m_target (int): Number of output points
        kind (str): 'linear' for efficiency, 'cubic' for smoothness
        
    Returns:
        np.ndarray: Output shape [m_target, 3]
    """
    n_source = t_in.shape[0]
    
    # Normalized time [0, 1] guarantees strict start/end consistency
    times_source = np.linspace(0, 1, n_source)
    times_target = np.linspace(0, 1, m_target)
    
    # Vectorized interpolation
    interp_func = interp1d(times_source, t_in, axis=0, kind=kind)
    t_out = interp_func(times_target)
    
    return t_out


def interpolate_rotation(R_in, m_target):
    """
    Interpolates rotation matrices using SLERP.
    
    Args:
        R_in (np.ndarray): Input shape [n, 3, 3]
        m_target (int): Number of output points
        
    Returns:
        np.ndarray: Output shape [m_target, 3, 3]
    """
    n_source = R_in.shape[0]
    
    times_source = np.linspace(0, 1, n_source)
    times_target = np.linspace(0, 1, m_target)
    
    # Convert Matrices to Quaternions
    key_rots = R.from_matrix(R_in)
    
    # Spherical Linear Interpolation (SLERP)
    slerp = Slerp(times_source, key_rots)
    
    # Interpolate and convert back to Matrices
    interp_rots = slerp(times_target)
    R_out = interp_rots.as_matrix()
    
    return R_out


def interpolate_multi_joint_rotation(R_in, m_target):
    """
    Interpolates multi-joint rotation matrices using per-joint SLERP.

    Used for MANO hand pose interpolation where each of the J joints
    must be SLERPed independently (you cannot SLERP a whole [J, 3, 3]
    block jointly).

    Args:
        R_in (np.ndarray): Input shape [n, J, 3, 3]
        m_target (int): Number of output points

    Returns:
        np.ndarray: Output shape [m_target, J, 3, 3]
    """
    assert R_in.ndim == 4 and R_in.shape[-2:] == (3, 3), (
        f"interpolate_multi_joint_rotation expects [n, J, 3, 3], got {R_in.shape}"
    )
    n_source, J = R_in.shape[:2]

    times_source = np.linspace(0, 1, n_source)
    times_target = np.linspace(0, 1, m_target)

    R_out = np.empty((m_target, J, 3, 3), dtype=R_in.dtype)
    for j in range(J):
        key_rots = R.from_matrix(R_in[:, j])
        slerp = Slerp(times_source, key_rots)
        R_out[:, j] = slerp(times_target).as_matrix()
    return R_out


def interpolate_gripper(g_in, m_target, kind='previous'):
    """
    Interpolates gripper signals.
    
    Args:
        g_in (np.ndarray): Input shape [n, 1] or [n]
        m_target (int): Number of output points
        kind (str): 
            'previous' - (Recommended) Zero-order hold. Keeps value until next keyframe.
            'nearest'  - Rounds to nearest keyframe value.
            'linear'   - Only for continuous aperture control (0.0 to 1.0).
            
    Returns:
        np.ndarray: Output shape [m_target, 1]
    """
    # Ensure input is at least 1D
    g_in = np.asarray(g_in)
    if g_in.ndim == 1:
        g_in = g_in[:, np.newaxis]
        
    n_source = g_in.shape[0]
    
    times_source = np.linspace(0, 1, n_source)
    times_target = np.linspace(0, 1, m_target)
    
    # 'previous' implements Zero-Order Hold (Step function)
    interp_func = interp1d(times_source, g_in, axis=0, kind=kind)
    g_out = interp_func(times_target)
    
    return g_out
