"""Per-token Plücker ray geometry for RayPE.

Given per-token (i, j) patch coords, per-token (h_p, w_p) patch grid dims, and
per-slot normalized intrinsics + cam2world, compute per-token (d_world, m_world)
world-frame Plücker rays. Non-image tokens output all zeros.
"""

from typing import Dict, Tuple

import torch


def _build_slot_id_map(type_ids: torch.LongTensor,
                      image_type_to_image_id: Dict[int, int]) -> torch.LongTensor:
    """[B, N] slot id in [0, N_slot); non-image → 0 (masked out later)."""
    slot = torch.zeros_like(type_ids)
    for ftype_int, slot_id in image_type_to_image_id.items():
        slot = torch.where(type_ids == int(ftype_int),
                           torch.full_like(slot, slot_id), slot)
    return slot


def compute_plucker_per_token(
    patch_ij: torch.LongTensor,       # [B, N, 2]
    patch_hw: torch.LongTensor,       # [B, N, 2]
    type_ids: torch.LongTensor,       # [B, N]
    intrinsic_norm_slot: torch.Tensor,  # [B, N_slot, 3, 3]
    cam2world_slot: torch.Tensor,       # [B, N_slot, 4, 4]
    image_type_to_image_id: Dict[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token (d_world, m_world), each ``[B, N, 3]``."""
    B, N = patch_ij.shape[:2]
    device = patch_ij.device
    fdtype = intrinsic_norm_slot.dtype

    image_mask = (patch_ij[..., 0] >= 0) & (patch_hw[..., 0] > 0)  # [B, N]

    slot_id = _build_slot_id_map(type_ids, image_type_to_image_id)  # [B, N]

    K_gather = slot_id.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 3)
    K = torch.gather(intrinsic_norm_slot, 1, K_gather)  # [B, N, 3, 3]
    T_gather = slot_id.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, 4)
    T_c2w = torch.gather(cam2world_slot, 1, T_gather).to(fdtype)  # [B, N, 4, 4]

    hw = patch_hw.to(fdtype).clamp_min(1.0)  # [B, N, 2]  (h_p, w_p)
    u_norm = (patch_ij[..., 1].to(fdtype) + 0.5) / hw[..., 1]
    v_norm = (patch_ij[..., 0].to(fdtype) + 0.5) / hw[..., 0]
    ones = torch.ones_like(u_norm)
    uv1 = torch.stack([u_norm, v_norm, ones], dim=-1)  # [B, N, 3]

    K_inv = torch.linalg.inv(K.float()).to(fdtype)
    d_cam = torch.einsum("bnij,bnj->bni", K_inv, uv1)
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    R = T_c2w[..., :3, :3]
    o_world = T_c2w[..., :3, 3]  # [B, N, 3]

    d_world = torch.einsum("bnij,bnj->bni", R, d_cam)
    m_world = torch.cross(o_world, d_world, dim=-1)

    mask = image_mask.unsqueeze(-1)
    d_world = torch.where(mask, d_world, torch.zeros_like(d_world))
    m_world = torch.where(mask, m_world, torch.zeros_like(m_world))
    return d_world, m_world
