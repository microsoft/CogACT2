# Source: cogact/datasets/utils/rotation_conversions.py

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import torch
import torch.nn.functional as F


def matrix_to_rotation_6d_ext(matrix: torch.Tensor, plane: str = "xy") -> torch.Tensor:
    """
    Converts rotation matrices to a generalized 6D rotation representation
    by selecting two columns from the rotation matrix.

    Args:
        matrix: rotation matrices, shape (..., 3, 3)
        plane: which two columns to use for 6D encoding:
               "xy" -> columns 0 and 1 (default)
               "yz" -> columns 1 and 2
               "zx" -> columns 2 and 0

    Returns:
        (..., 6) tensor
    """
    if plane == "xy":
        cols = matrix[..., :2, :]           # columns 0,1
    elif plane == "yz":
        cols = matrix[..., 1:, :]           # columns 1,2
    elif plane == "zx":
        cols = matrix[..., (2, 0), :]       # columns 2,0
    else:
        raise ValueError(f"Invalid plane: {plane}. Must be one of 'xy', 'yz', 'zx'.")

    batch_dim = matrix.size()[:-2]
    return cols.reshape(batch_dim + (6,))


def rotation_6d_to_matrix_ext(d6: torch.Tensor, plane: str = "xy", first_vector: str = "first") -> torch.Tensor:
    """
    Converts generalized 6D rotation representation to rotation matrix
    using Gram-Schmidt orthogonalization.

    Args:
        d6: tensor of shape (..., 6)
        plane: which two columns correspond to the 6D input:
               "xy", "yz", or "zx"
        first_vector: which of the two 3D vectors to normalize first:
                      "first" or "second"

    Returns:
        (..., 3, 3) rotation matrix
    """
    v1, v2 = d6[..., :3], d6[..., 3:]

    if first_vector == "first":
        b1 = F.normalize(v1, dim=-1)
        b2 = v2 - (b1 * v2).sum(-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
    elif first_vector == "second":
        b2 = F.normalize(v2, dim=-1)
        b1 = v1 - (b2 * v1).sum(-1, keepdim=True) * b2
        b1 = F.normalize(b1, dim=-1)
    else:
        raise ValueError(f"Invalid first_vector: {first_vector}. Use 'first' or 'second'.")

    b3 = torch.cross(b1, b2, dim=-1)

    # 根据 plane 决定列顺序
    if plane == "xy":
        rot = torch.stack((b1, b2, b3), dim=-2)
    elif plane == "yz":
        rot = torch.stack((b3, b1, b2), dim=-2)
    elif plane == "zx":
        rot = torch.stack((b2, b3, b1), dim=-2)
    else:
        raise ValueError(f"Invalid plane: {plane}. Must be one of 'xy', 'yz', 'zx'.")

    return rot
