import numpy as np


def _intrinsic_is_valid(value):
    if value is None:
        return True

    matrices = np.asarray(value)
    if matrices.shape == (3, 3):
        matrices = matrices[None, ...]
    elif matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
        return False

    if not np.isfinite(matrices).all():
        return False
    if np.any(matrices[:, 0, 0] <= 0) or np.any(matrices[:, 1, 1] <= 0):
        return False
    expected_last_row = np.broadcast_to([0.0, 0.0, 1.0], matrices[:, 2, :].shape)
    return np.allclose(matrices[:, 2, :], expected_last_row, atol=1e-5)


def _extrinsic_is_valid(value, atol=1e-3):
    if value is None:
        return True

    matrices = np.asarray(value)
    if matrices.shape in ((3, 4), (4, 4)):
        matrices = matrices[None, ...]
    elif matrices.ndim != 3 or matrices.shape[1:] not in ((3, 4), (4, 4)):
        return False

    if not np.isfinite(matrices).all():
        return False
    if matrices.shape[-2:] == (4, 4):
        expected_last_row = np.broadcast_to([0.0, 0.0, 0.0, 1.0], matrices[:, 3, :].shape)
        if not np.allclose(matrices[:, 3, :], expected_last_row, atol=atol):
            return False

    rotations = matrices[:, :3, :3]
    identities = np.broadcast_to(np.eye(3), rotations.shape)
    if not np.allclose(rotations @ np.swapaxes(rotations, -1, -2), identities, atol=atol):
        return False
    return np.allclose(np.linalg.det(rotations), 1.0, atol=atol)


def camera_calibration_is_valid(intrinsic, extrinsic, view_camera_mask=None):
    if view_camera_mask is not None:
        view_camera_mask = np.asarray(view_camera_mask)
        if view_camera_mask.ndim == 1:
            valid_views = view_camera_mask.astype(bool)
        else:
            valid_views = np.any(
                view_camera_mask.astype(bool),
                axis=tuple(range(1, view_camera_mask.ndim)),
            )

        if intrinsic is not None and np.asarray(intrinsic).ndim == 3:
            intrinsic = np.asarray(intrinsic)
            if len(intrinsic) != len(valid_views):
                return False
            intrinsic = intrinsic[valid_views]
        if extrinsic is not None and np.asarray(extrinsic).ndim == 3:
            extrinsic = np.asarray(extrinsic)
            if len(extrinsic) != len(valid_views):
                return False
            extrinsic = extrinsic[valid_views]

    return _intrinsic_is_valid(intrinsic) and _extrinsic_is_valid(extrinsic)
