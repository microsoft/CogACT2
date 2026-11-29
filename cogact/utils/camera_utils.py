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


def camera_3d_to_world_3d(cam_trans, cam_rot, cam2world):
    """Transform end-effector pose from camera frame back to world frame.

    Inverse of world_3d_to_camera_3d.

    Args:
        cam_trans: (N, 3) or (3,) camera-space 3D positions
        cam_rot: (N, 3, 3) or (3, 3) camera-space rotation matrices
        cam2world: (4, 4) camera-in-world extrinsic matrix
    Returns:
        world_trans: same shape as cam_trans, positions in world frame
        world_rot: same shape as cam_rot, rotations in world frame
    """
    single = cam_trans.ndim == 1
    if single:
        cam_trans = cam_trans[None, :]   # (1, 3)
        cam_rot = cam_rot[None, :, :]    # (1, 3, 3)

    N = cam_trans.shape[0]
    # Build (N, 4, 4) homogeneous matrices for each pose in camera frame
    cam_homo = np.broadcast_to(np.eye(4, dtype=np.float32), (N, 4, 4)).copy()
    cam_homo[:, :3, :3] = cam_rot
    cam_homo[:, :3, 3] = cam_trans
    # Transform: world_homo = cam2world @ cam_homo  ->  (N, 4, 4)
    world_homo = np.matmul(cam2world[None, :, :], cam_homo)  # (N, 4, 4)
    world_trans = world_homo[:, :3, 3]   # (N, 3)
    world_rot = world_homo[:, :3, :3]    # (N, 3, 3)

    if single:
        world_trans = world_trans[0]  # (3,)
        world_rot = world_rot[0]     # (3, 3)
    return world_trans, world_rot


def compute_fov(intrinsic, height, width):
    """Compute horizontal and vertical field of view from intrinsic matrix.

    Args:
        intrinsic: (3, 3) camera intrinsic matrix
        height: image height in pixels
        width: image width in pixels
    Returns:
        np.ndarray of shape (2,): [hfov, vfov] in radians
    """
    hfov = 2 * np.arctan(width / 2 / intrinsic[0][0])
    vfov = 2 * np.arctan(height / 2 / intrinsic[1][1])
    return np.array([hfov, vfov], dtype=np.float32)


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


def normalize_intrinsic(intrinsic, height, width):
    """Normalize a pinhole intrinsic matrix to image-relative coordinates.

    Divides ``fx``/``cx`` by width and ``fy``/``cy`` by height, so the result
    is scale-invariant to the image resolution. Returns a new float32 (3, 3).
    """
    K = np.asarray(intrinsic, dtype=np.float32).copy()
    K[0, 0] /= float(width)
    K[0, 2] /= float(width)
    K[1, 1] /= float(height)
    K[1, 2] /= float(height)
    return K


def resize_intrinsic(intrinsic, src_hw, tgt_hw):
    """Scale a pinhole intrinsic to match an image resized from ``src_hw`` to ``tgt_hw``.

    ``src_hw`` and ``tgt_hw`` are ``(H, W)`` pairs. Returns a new float32 (3, 3);
    the input array is not mutated.
    """
    src_h, src_w = src_hw
    tgt_h, tgt_w = tgt_hw
    sx = float(tgt_w) / float(src_w)
    sy = float(tgt_h) / float(src_h)
    K = np.asarray(intrinsic, dtype=np.float32).copy()
    K[0, 0] *= sx; K[0, 2] *= sx
    K[1, 1] *= sy; K[1, 2] *= sy
    return K
