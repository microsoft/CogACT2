"""Three-axis rotary position encoding for CogACT action-head attention."""

from typing import Tuple

import torch


ACTION_TYPE_ID: int = -2


def _running_p_and_state_anchor(
    type_ids: torch.LongTensor,
    patch_ij: torch.LongTensor,
    action_start: int,
) -> tuple:
    """Non-image positions and state/action anchors for HWT RoPE.

    Layout in t:
      - image tokens: marked by image_mask; the caller assigns image coordinates
      - non-image tokens before action: running index p (0, 1, 2, ...)
      - state token (``NUMERIC_STATE``): ``action_start - 1``
      - action tokens (``ACTION_TYPE_ID``): ``action_start + k`` for k = 0..N-1

    ``action_start`` fixes the state/action anchors independently of the
    condition length, with state.t adjacent to action[0].t. Other non-image
    positions are not capped; this function does not enforce disjoint ranges.
    """
    from cogact.models.vl_encoder.feature_types import FeatureType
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


def build_rope_pos_id_3d(
    type_ids: torch.LongTensor,
    patch_ij: torch.LongTensor,
    action_start: int,
    history_t_minus_one: bool = False,
    first_frame_t=None,
    first_frame_offset=None,
) -> torch.Tensor:
    """Per-token 3D pos ``(t, h, w)`` for hwt_rope with fixed action offset.

    - Current IMAGE token: ``(0, i, j)``
    - History IMAGE token: ``(-1, i, j)`` when history_t_minus_one is enabled,
      otherwise ``(0, i, j)``, for all history slots and cameras.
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
        first_frame_t: Fixed time coordinate, or "relative" for the 25 Hz checkpoint.
        first_frame_offset: Signed control-frame offsets (B,) for relative timing.

    Returns:
        (B, L, 3) positions, floating point for fractional relative times.
    """
    from cogact.models.vl_encoder.feature_types import FeatureType

    non_image_pos, image_mask = _running_p_and_state_anchor(type_ids, patch_ij, action_start)

    image_t = torch.zeros_like(non_image_pos)
    if history_t_minus_one:
        history_types = type_ids.new_tensor([
            int(FeatureType.IMAGE_HISTORY_0), int(FeatureType.IMAGE_HISTORY_1),
            int(FeatureType.IMAGE_HISTORY_2), int(FeatureType.IMAGE_HISTORY_HEAD),
            int(FeatureType.IMAGE_HISTORY_LEFT), int(FeatureType.IMAGE_HISTORY_RIGHT),
        ])
        image_t = -torch.isin(type_ids, history_types).long()

    if first_frame_t is not None:
        if first_frame_t == "relative":
            if first_frame_offset is None or first_frame_offset.shape != (type_ids.shape[0],):
                raise ValueError("first_frame.t=relative requires first_frame_offset with shape (B,)")
            first_frame_t = first_frame_offset.to(type_ids.device, torch.float32)[:, None] / 25
            # Before one second has elapsed, the history view also comes from frame zero.
            image_t = torch.where(image_t == -1, first_frame_t.clamp_min(-1), image_t)
        image_t = torch.where(type_ids == FeatureType.IMAGE_INITIAL_HEAD, first_frame_t, image_t)

    i = patch_ij[..., 0].clamp(min=0)
    j = patch_ij[..., 1].clamp(min=0)

    pos_t = torch.where(image_mask, image_t, non_image_pos)
    pos_h = torch.where(image_mask, i, non_image_pos)
    pos_w = torch.where(image_mask, j, non_image_pos)
    return torch.stack([pos_t, pos_h, pos_w], dim=-1)


def build_rope_cs_mrope(
    pos_id_3d: torch.LongTensor,
    head_dim: int,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interleaved MRoPE (cos, sin) for hwt_rope.

    Args:
        pos_id_3d: ``[..., 3]`` (t, h, w).
        head_dim: full head_dim; half_dim = head_dim // 2 rotary channels.
        base: RoPE base.

    Returns:
        cos, sin of shape ``[..., half_dim]`` (fp32).
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate all channels of q and k using interleaved HWT RoPE pairs."""
    cos, sin = rope_cs
    return _apply_rope_pairs(q, cos, sin), _apply_rope_pairs(k, cos, sin)
