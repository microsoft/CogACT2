# Source: cogact/models/policy_head/diffusion/prope.py

"""PRoPE — Projective Positional Encoding for the CogACT action head.

Building blocks:
  build_P_tilde     : (intrinsic, cam2world) -> P̃ = diag(K,1) @ world2cam  (or world2cam only)
  build_D_and_inv   : (P̃, type_ids)          -> per-token D and D_inv operators (both [B, N, 4, 4])
  build_rope_cs     : (pos_id, d_rope)       -> (cos, sin) for 1D RoPE
  build_rope_pos_id : (type_ids, image_grid_patch, ...) -> per-token RoPE index
  apply_blockdiag   : per-token block-diag 4×4 matmul on the first d_prope dims
  apply_rope        : rotary embedding on the last d_rope dims (q/k only)

Head-dim split: first ``d_prope`` dims run PRoPE (GTA-style D-conjugation),
last ``d_rope = d_head - d_prope`` dims run 1D RoPE. Only q/k get RoPE, all of
q/k/v participate in the PRoPE conjugation. D is shared across heads.
"""

from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch


@lru_cache(maxsize=1)
def image_type_to_image_id_map() -> Dict[int, int]:
    """Stable mapping from ``FeatureType`` int id → image slot in [0, 6).

    Wrapped in a cached function because ``cogact.models.vl_encoder.__init__``
    imports encoders that pull in DiT (which pulls in this module), so a
    top-level ``FeatureType`` import creates a circular chain. The first call
    happens at forward time, well past module init.
    """
    from ...vl_encoder.feature_types import FeatureType
    return {
        int(FeatureType.IMAGE_HEAD):    0,
        int(FeatureType.IMAGE_LEFT):    1,
        int(FeatureType.IMAGE_RIGHT):   2,
        int(FeatureType.IMAGE_EXTRA_0): 3,
        int(FeatureType.IMAGE_EXTRA_1): 4,
        int(FeatureType.IMAGE_EXTRA_2): 5,
    }


ACTION_TYPE_ID: int = -2


def _se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of an SE(3) matrix ``[..., 4, 4]``."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    Rt = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3:4] = -Rt @ t
    out[..., 3, 3] = 1.0
    return out


def build_P_tilde(
    intrinsic: Optional[torch.Tensor],
    cam2world: torch.Tensor,
    use_intrinsic: bool,
    translation_scale: float = 1.0,
) -> torch.Tensor:
    """P̃ = diag(K, 1) @ world2cam per image (or world2cam only)."""
    with torch.autocast(device_type=cam2world.device.type, enabled=False):
        cam2world_f = cam2world.float()
        world2cam = _se3_inverse(cam2world_f)
        if translation_scale != 1.0:
            world2cam = world2cam.clone()
            world2cam[..., :3, 3] = world2cam[..., :3, 3] / float(translation_scale)

        if not use_intrinsic:
            return world2cam

        assert intrinsic is not None, "use_intrinsic=True requires intrinsic tensor"
        K = intrinsic.float()
        B, N_img = K.shape[:2]
        K4 = torch.zeros(B, N_img, 4, 4, dtype=K.dtype, device=K.device)
        K4[..., :3, :3] = K
        K4[..., 3, 3] = 1.0
        return K4 @ world2cam


def build_D_and_inv(
    P_tilde: torch.Tensor,
    type_ids: torch.LongTensor,
    image_type_to_image_id: Optional[Dict[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token D and D_inv operators, both ``[B, N_total, 4, 4]``.

    Non-image tokens carry identity so the GTA conjugation is a no-op there.
    """
    if image_type_to_image_id is None:
        image_type_to_image_id = image_type_to_image_id_map()
    B, N = type_ids.shape
    device = type_ids.device
    P_tilde = P_tilde.float()
    dtype = P_tilde.dtype

    image_id_map = torch.full((B, N), -1, dtype=torch.long, device=device)
    for ftype_int, slot in image_type_to_image_id.items():
        image_id_map = torch.where(
            type_ids == int(ftype_int),
            torch.full_like(image_id_map, slot),
            image_id_map,
        )

    eye = torch.eye(4, dtype=dtype, device=device).expand(B, 1, 4, 4)
    P_ext = torch.cat([eye, P_tilde.to(dtype)], dim=1)

    idx = (image_id_map + 1).clamp(min=0)
    gather_idx = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, 4)
    D_op = torch.gather(P_ext, 1, gather_idx)

    P_inv = torch.linalg.inv(P_tilde)
    P_inv_ext = torch.cat([eye, P_inv], dim=1)
    D_inv_op = torch.gather(P_inv_ext, 1, gather_idx)
    return D_op, D_inv_op


def build_rope_pos_id(
    type_ids: torch.LongTensor,
    image_grid_patch: Optional[torch.LongTensor],
    image_type_to_image_id: Dict[int, int],
    slots_per_image: int,
    action_start: int,
    action_type_id: int = ACTION_TYPE_ID,
) -> torch.LongTensor:
    """1D RoPE index per token."""
    B, N = type_ids.shape
    device = type_ids.device
    pos = torch.full((B, N), action_start - 1, dtype=torch.long, device=device)

    for ftype_int, slot in image_type_to_image_id.items():
        mask = (type_ids == int(ftype_int))
        if not bool(mask.any()):
            continue
        local_idx = mask.long().cumsum(dim=1) - 1
        local_idx = local_idx.clamp(min=0, max=slots_per_image - 1)
        image_pos = slot * slots_per_image + local_idx
        pos = torch.where(mask, image_pos, pos)

        if image_grid_patch is not None:
            counts = mask.long().sum(dim=1)
            expected = image_grid_patch[:, slot, 0].long() * image_grid_patch[:, slot, 1].long()
            has_type = counts > 0
            if bool(has_type.any()):
                assert bool(torch.all(counts[has_type] == expected[has_type])), (
                    f"IMAGE token count mismatch for slot {slot}: "
                    f"counts={counts[has_type].tolist()} vs "
                    f"h_patch*w_patch={expected[has_type].tolist()}"
                )

    action_mask = (type_ids == action_type_id)
    if bool(action_mask.any()):
        local_idx = action_mask.long().cumsum(dim=1) - 1
        local_idx = local_idx.clamp(min=0)
        pos = torch.where(action_mask, action_start + local_idx, pos)

    return pos


def build_rope_cs(
    pos_id: torch.LongTensor,
    d_rope: int,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) each of shape ``[..., d_rope // 2]`` in fp32."""
    assert d_rope % 2 == 0, f"d_rope must be even, got {d_rope}"
    half = d_rope // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=pos_id.device, dtype=torch.float32) / half))
    angles = pos_id.float().unsqueeze(-1) * freqs
    return angles.cos(), angles.sin()


def _running_p_and_state_anchor(
    type_ids: torch.LongTensor,
    patch_ij: torch.LongTensor,
    action_start: int,
) -> tuple:
    """Shared helper for hwt_rope / t_rope pos_id.

    Layout in t:
      - image tokens: 0 (owner overrides after this function)
      - non-image tokens before action: running index p (0, 1, 2, ...)
      - state token (``NUMERIC_STATE``): ``action_start - 1``
      - action tokens (``ACTION_TYPE_ID``): ``action_start + k`` for k = 0..N-1

    ``action_start`` is a fixed offset (e.g. 512) so image h/w local coords and
    non-image running p never collide with the action t range, and state.t is
    always adjacent to action[0].t regardless of prepend count.
    """
    from ...vl_encoder.feature_types import FeatureType
    NUMERIC_STATE = int(FeatureType.NUMERIC_STATE)

    image_mask = patch_ij[..., 0] >= 0
    non_image = (~image_mask).long()
    p = (non_image.cumsum(dim=1) - 1).clamp(min=0)

    state_mask = type_ids == NUMERIC_STATE
    action_mask = type_ids == ACTION_TYPE_ID

    # Action tokens: local index within action segment, then offset by action_start.
    action_local = (action_mask.long().cumsum(dim=1) - 1).clamp(min=0)
    action_pos = action_local + action_start

    state_anchor = torch.full_like(p, action_start - 1)

    # Compose per-token position for non-image tokens.
    non_image_pos = torch.where(action_mask, action_pos, p)
    non_image_pos = torch.where(state_mask, state_anchor, non_image_pos)
    return non_image_pos, image_mask


def build_rope_pos_id_1d_running(
    type_ids: torch.LongTensor,
    patch_ij: torch.LongTensor,
    action_start: int,
) -> torch.LongTensor:
    """1D running index for t_rope with fixed action offset.

    - image token → 0
    - state token → ``action_start - 1``
    - action token k → ``action_start + k``
    - other non-image token → running p (image positions skipped)
    """
    non_image_pos, image_mask = _running_p_and_state_anchor(type_ids, patch_ij, action_start)
    return torch.where(image_mask, torch.zeros_like(non_image_pos), non_image_pos)


def resolve_first_frame_t(setting, offsets, type_ids):
    """Convert native-frame offsets to relative T in 25-frame units."""
    if setting != "relative":
        return setting
    if offsets is None:
        raise ValueError("first_frame.t=relative requires first_frame_offset (B,)")
    offsets = torch.as_tensor(offsets)
    if offsets.shape != (type_ids.shape[0],) or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("first_frame_offset must be an integer tensor with shape (B,)")
    # Data workers and serving validate values on CPU; avoid a CUDA sync here.
    if offsets.device.type == "cpu" and torch.any(offsets > 0):
        raise ValueError("first_frame_offset must be nonpositive")
    return offsets.to(device=type_ids.device, dtype=torch.float32)[:, None] / 25.0


def build_rope_pos_id_3d(
    type_ids: torch.LongTensor,
    patch_ij: torch.LongTensor,
    action_start: int,
    history_t_minus_one: bool = False,
    *, first_frame_t: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Per-token 3D pos ``(t, h, w)`` for hwt_rope with fixed action offset.

    - Current IMAGE token: ``(0, i, j)``
    - Episode-start HEAD: ``(first_frame_t, i, j)``; relative T varies per sample.
    - History IMAGE token: ``(-1, i, j)`` when history_t_minus_one is enabled,
      clamped to the relative episode-start T near the start, matching rdj_v3.
      Fixed integer first-frame modes keep T=-1. Otherwise history T is zero.
    - state token: ``(action_start - 1, action_start - 1, action_start - 1)``
    - action token k: ``(action_start + k, action_start + k, action_start + k)``
    - other non-image token: ``(p, p, p)``

    Args:
        type_ids: LongTensor (B, L) of feature types per batch/token;
            actions use ACTION_TYPE_ID.
        patch_ij: LongTensor (B, L, 2) of local image patch row/column;
            non-image tokens use (-1, -1).
        action_start: Integer position of the first action; state uses one less.
        history_t_minus_one: Bool, default False; use t=-1 for history images
            when True, keeping current images at t=0.
        first_frame_t: Fixed integer or float tensor (B,1) of relative positions.

    Returns:
        Tensor (B, L, 3) of (t, h, w), retaining fractional relative positions.
    """
    from ...vl_encoder.feature_types import FeatureType

    non_image_pos, image_mask = _running_p_and_state_anchor(type_ids, patch_ij, action_start)

    image_t = torch.zeros_like(non_image_pos)
    if history_t_minus_one:
        history_types = type_ids.new_tensor([
            int(FeatureType.IMAGE_HISTORY_0), int(FeatureType.IMAGE_HISTORY_1),
            int(FeatureType.IMAGE_HISTORY_2), int(FeatureType.IMAGE_HISTORY_HEAD),
            int(FeatureType.IMAGE_HISTORY_LEFT), int(FeatureType.IMAGE_HISTORY_RIGHT),
        ])
        history_t = first_frame_t.clamp_min(-1) if torch.is_tensor(first_frame_t) else -1
        image_t = torch.where(torch.isin(type_ids, history_types), history_t, 0)

    image_t = torch.where(type_ids == int(FeatureType.IMAGE_INITIAL_HEAD), first_frame_t, image_t)

    i = patch_ij[..., 0].clamp(min=0)
    j = patch_ij[..., 1].clamp(min=0)

    pos_t = torch.where(image_mask, image_t, non_image_pos)
    pos_h = torch.where(image_mask, i, non_image_pos)
    pos_w = torch.where(image_mask, j, non_image_pos)
    return torch.stack([pos_t, pos_h, pos_w], dim=-1)


def build_rope_cs_mrope(
    pos_id_3d: torch.LongTensor,
    head_dim: int,
    mode: str,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interleaved MRoPE (cos, sin) for hwt_rope.

    Args:
        pos_id_3d: ``[..., 3]`` (t, h, w).
        head_dim: full head_dim; half_dim = head_dim // 2 rotary channels.
        mode: currently only ``"hwt_interleaved"`` (T H W stride=3, tail all T).
        base: RoPE base.

    Returns:
        cos, sin of shape ``[..., half_dim]`` (fp32).
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
    assert mode == "hwt_interleaved", f"unsupported mrope mode {mode!r}"
    half_dim = head_dim // 2
    device = pos_id_3d.device

    # Per-axis channel counts matching Qwen3-VL Interleaved MRoPE:
    # H = W = half_dim // 3 rounded to Qwen's spec; T gets the remainder + those.
    # head_dim=64 → (12, 10, 10);  head_dim=128 → (24, 20, 20).
    _MROPE_SECTION = {64: (12, 10, 10), 128: (24, 20, 20)}
    if head_dim in _MROPE_SECTION:
        t_ch, h_ch, w_ch = _MROPE_SECTION[head_dim]
    else:
        # Fallback: equal thirds + tail-to-T.
        ch = half_dim // 3
        t_ch, h_ch, w_ch = ch + (half_dim - 3 * ch), ch, ch
    assert t_ch + h_ch + w_ch == half_dim

    # Assign each channel to an axis; keep stride=3 order for the H/W-covered
    # prefix, then dump remaining T channels at the tail.
    stride_end = 3 * min(t_ch, h_ch, w_ch)
    axis_for_c = torch.empty(half_dim, dtype=torch.long, device=device)
    if stride_end > 0:
        c_pre = torch.arange(stride_end, device=device)
        axis_for_c[:stride_end] = c_pre % 3
    if stride_end < half_dim:
        axis_for_c[stride_end:] = 0

    pos_axis = pos_id_3d.float().unsqueeze(-2)  # [..., 1, 3]
    axis_idx = axis_for_c.view(*([1] * (pos_id_3d.dim() - 1)), half_dim, 1)
    axis_idx = axis_idx.expand(*pos_id_3d.shape[:-1], half_dim, 1)
    pos_per_c = torch.gather(
        pos_axis.expand(*pos_axis.shape[:-2], half_dim, 3),
        -1, axis_idx,
    ).squeeze(-1)  # [..., half_dim]

    freqs = 1.0 / (base ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim))
    angles = pos_per_c * freqs
    return angles.cos(), angles.sin()


def apply_blockdiag(D_op: torch.Tensor, x: torch.Tensor, d_prope: int) -> torch.Tensor:
    """Per-token block-diagonal 4×4 op on the first ``d_prope`` dims.

    Padded : D_op [B, N, 4, 4],  x [B, H, N, d_head]
    Packed : D_op [L, 4, 4],     x [L, H, d_head]
    """
    assert d_prope % 4 == 0, f"d_prope must be multiple of 4, got {d_prope}"
    x_p = x[..., :d_prope]
    x_r = x[..., d_prope:]
    k = d_prope // 4
    x_shape = x_p.shape
    x4 = x_p.reshape(*x_shape[:-1], k, 4).float()
    D_op_c = D_op.float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.dim() == 4:
            y = torch.einsum("bnij,bhnkj->bhnki", D_op_c, x4)
        elif x.dim() == 3:
            y = torch.einsum("lij,lhkj->lhki", D_op_c, x4)
        else:
            raise ValueError(f"apply_blockdiag: unsupported x.dim()={x.dim()}")
    y = y.reshape(*x_shape).to(x.dtype)
    return torch.cat([y, x_r], dim=-1)


def _apply_rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair RoPE. x last dim = d_rope; cos/sin last dim = d_rope//2."""
    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()
    if x.dim() == 4:
        c = cos.unsqueeze(1).float()  # [B, 1, N, half]
        s = sin.unsqueeze(1).float()
    elif x.dim() == 3:
        c = cos.unsqueeze(1).float()  # [L, 1, half]
        s = sin.unsqueeze(1).float()
    else:
        raise ValueError(f"apply_rope: unsupported x.dim()={x.dim()}")
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack([y1, y2], dim=-1).flatten(-2).to(x.dtype)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_cs: Tuple[torch.Tensor, torch.Tensor],
    d_prope: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate the last ``d_head - d_prope`` dims of q and k."""
    cos, sin = rope_cs
    q_p, q_r = q[..., :d_prope], q[..., d_prope:]
    k_p, k_r = k[..., :d_prope], k[..., d_prope:]
    q_r = _apply_rope_pairs(q_r, cos, sin)
    k_r = _apply_rope_pairs(k_r, cos, sin)
    return torch.cat([q_p, q_r], dim=-1), torch.cat([k_p, k_r], dim=-1)
