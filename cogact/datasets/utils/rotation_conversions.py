"""Generalized 6D rotation conversion used by action/state features."""

import torch
import torch.nn.functional as F


_PLANE_ROWS = {"xy": (0, 1), "yz": (1, 2), "zx": (2, 0)}


def matrix_to_rotation_6d_ext(matrix: torch.Tensor, plane: str = "xy") -> torch.Tensor:
    """Select two rotation-matrix rows and flatten them to six values."""
    if plane not in _PLANE_ROWS:
        raise ValueError(f"Invalid plane: {plane}. Expected one of {tuple(_PLANE_ROWS)}")
    rows = matrix[..., _PLANE_ROWS[plane], :]
    return rows.reshape(matrix.shape[:-2] + (6,))


def rotation_6d_to_matrix_ext(
    d6: torch.Tensor,
    plane: str = "xy",
    first_vector: str = "first",
) -> torch.Tensor:
    """Recover a rotation matrix with Gram-Schmidt orthogonalization."""
    if plane not in _PLANE_ROWS:
        raise ValueError(f"Invalid plane: {plane}. Expected one of {tuple(_PLANE_ROWS)}")
    v1, v2 = d6[..., :3], d6[..., 3:]
    if first_vector == "first":
        b1 = F.normalize(v1, dim=-1)
        b2 = F.normalize(v2 - (b1 * v2).sum(-1, keepdim=True) * b1, dim=-1)
    elif first_vector == "second":
        b2 = F.normalize(v2, dim=-1)
        b1 = F.normalize(v1 - (b2 * v1).sum(-1, keepdim=True) * b2, dim=-1)
    else:
        raise ValueError(f"Invalid first_vector: {first_vector}. Expected 'first' or 'second'")
    b3 = torch.cross(b1, b2, dim=-1)
    rows = {"xy": (b1, b2, b3), "yz": (b3, b1, b2), "zx": (b2, b3, b1)}[plane]
    return torch.stack(rows, dim=-2)
