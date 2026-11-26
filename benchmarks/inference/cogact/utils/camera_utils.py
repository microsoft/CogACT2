# Source: cogact/utils/camera_utils.py

import numpy as np


def pad_fov_views(fov, num_views):
    """Zero-pad trailing FOV views to a fixed capacity without truncation.

    Args:
        fov: NumPy array (..., V, 2) of horizontal/vertical FOV pairs. A single
            pair (2,) is treated as one view. Leading batch dimensions are kept.
        num_views: Integer target view capacity, at least the input view count.

    Returns:
        NumPy array (..., num_views, 2), preserving dtype and existing view order.
        Raises ValueError for malformed pairs or more views than the capacity.
    """
    fov = np.asarray(fov)
    if fov.shape == (2,):
        fov = fov[None, :]
    if fov.ndim < 2 or fov.shape[-1] != 2:
        raise ValueError(f"Expected FOV shape (..., V, 2), got {fov.shape}")
    if fov.shape[-2] > num_views:
        raise ValueError(f"FOV has {fov.shape[-2]} views, exceeding configured capacity {num_views}")
    padding = [(0, 0)] * fov.ndim
    padding[-2] = (0, num_views - fov.shape[-2])
    return np.pad(fov, padding)


def world_3d_to_camera_3d(world_trans, world_rot, cam2world):
    """Transform end-effector pose from world frame to camera frame.

    Args:
        world_trans: (N, 3) or (3,) world-space 3D positions
        world_rot: (N, 3, 3) or (3, 3) world-space rotation matrices
        cam2world: (4, 4) camera-in-world extrinsic matrix
    Returns:
        cam_trans: same shape as world_trans, positions in camera frame
        cam_rot: same shape as world_rot, rotations in camera frame
    """
    world2cam = np.linalg.inv(cam2world)  # (4, 4)
    single = world_trans.ndim == 1
    if single:
        world_trans = world_trans[None, :]  # (1, 3)
        world_rot = world_rot[None, :, :]  # (1, 3, 3)

    N = world_trans.shape[0]
    # Build (N, 4, 4) homogeneous matrices for each pose
    world_homo = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
    world_homo[:, :3, :3] = world_rot
    world_homo[:, :3, 3] = world_trans
    # Transform: cam_homo = world2cam @ world_homo  ->  (N, 4, 4)
    cam_homo = np.matmul(world2cam[None, :, :], world_homo)  # (N, 4, 4)
    cam_trans = cam_homo[:, :3, 3]   # (N, 3)
    cam_rot = cam_homo[:, :3, :3]    # (N, 3, 3)

    if single:
        cam_trans = cam_trans[0]  # (3,)
        cam_rot = cam_rot[0]     # (3, 3)
    return cam_trans, cam_rot


def compute_fov_from_normalized_intrinsic(intrinsic):
    """FOV from a resolution-invariant normalized intrinsic (fx/=W, fy/=H).

    Args:
        intrinsic: (3, 3) normalized intrinsic matrix
    Returns:
        np.ndarray of shape (2,): [hfov, vfov] in radians
    """
    K = np.asarray(intrinsic, dtype=np.float32)
    hfov = 2 * np.arctan(1.0 / (2.0 * K[0, 0]))
    vfov = 2 * np.arctan(1.0 / (2.0 * K[1, 1]))
    return np.array([hfov, vfov], dtype=np.float32)
