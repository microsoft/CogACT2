# Source: cogact/models/layers/typed_position_embedding.py

"""Per-type learnable position embedding for VL-encoder outputs.

This module pairs with the ``type_ids`` that flow out of every VL encoder
(see ``cogact.models.vl_encoder.feature_types``). Each ``image_*``/``text``
type maintains its own learnable lookup table; tokens within a sample are
indexed independently per type by walking a sample-level cumulative sum, so
variable image counts and text lengths inside the same batch are handled
without padding shenanigans.

The module returns the position embedding tensor only — it never adds it to
features, so the caller controls dtype / autocast / which residual stream
the position information is injected into.
"""

from typing import Dict, Optional

import torch
from torch import nn

from ..vl_encoder.feature_types import FeatureType


# Built-in default max-length per known type. ``OTHER`` is intentionally
# excluded — tokens of that type get a zero contribution (no PE).
DEFAULT_MAX_LENS: Dict[FeatureType, int] = {
    FeatureType.IMAGE_HEAD:    512,
    FeatureType.IMAGE_LEFT:    512,
    FeatureType.IMAGE_RIGHT:   512,
    FeatureType.IMAGE_EXTRA_0: 512,
    FeatureType.IMAGE_EXTRA_1: 512,
    FeatureType.IMAGE_EXTRA_2: 512,
    # Past head-camera frames typed by temporal offset; same token budget as
    # IMAGE_HEAD since they are full-resolution head frames.
    FeatureType.IMAGE_HISTORY_0: 512,
    FeatureType.IMAGE_HISTORY_1: 512,
    FeatureType.IMAGE_HISTORY_2: 512,
    FeatureType.TEXT:          256,
    # Multi-view view_camera tokens (vision_task_v2). max_len = view count
    # upper bound: cumsum-1 assigns local_idx 0, 1, ..., max_views-1 to the
    # per-view tokens, so extending max_views only requires bumping this.
    FeatureType.NUMERIC_VIEW_CAMERA: 4,
    # Numeric extras (state / fov / extrinsic / history_action) are currently
    # not given PE — their tokens flow through as OTHER. Re-enable here when
    # the upstream wiring stamps the corresponding numeric_* type_ids.
    # FeatureType.NUMERIC_STATE:          8,
    # FeatureType.NUMERIC_FOV:            8,
    # FeatureType.NUMERIC_EXTRINSIC:      8,
    # FeatureType.NUMERIC_HISTORY_ACTION: 32,
}


class TypedPositionEmbedding(nn.Module):
    """Look up per-type position embeddings for a typed sequence.

    Args:
        hidden_size: dimension of the returned position embedding.
        max_lens: optional dict mapping ``FeatureType`` to the maximum number
            of tokens of that type the model expects in any sample. If
            ``None``, falls back to ``DEFAULT_MAX_LENS``. If a dict is
            provided, it is merged on top of the defaults (per-key override).
            Any type missing from the resolved dict (e.g. ``OTHER``) is
            treated as zero contribution.
        init_std: stdev for the per-type embedding tables.
    """

    def __init__(
        self,
        hidden_size: int,
        max_lens: Optional[Dict[FeatureType, int]] = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        # Defaults baked in; user-supplied entries override per-key.
        resolved: Dict[FeatureType, int] = dict(DEFAULT_MAX_LENS)
        if max_lens is not None:
            resolved.update(max_lens)
        self.max_lens = resolved
        self.init_std = init_std

        # Validate every entry has a positive max length.
        for ftype, max_len in self.max_lens.items():
            if not isinstance(ftype, FeatureType):
                raise TypeError(
                    f"max_lens keys must be FeatureType members, got {type(ftype).__name__}"
                )
            if int(max_len) <= 0:
                raise ValueError(
                    f"max_lens[{ftype.name}] must be > 0, got {max_len}"
                )

        # nn.ModuleDict requires str keys — use FeatureType.name (e.g.
        # "IMAGE_HEAD") for both readability and stable checkpoint keys.
        self.embeddings = nn.ModuleDict(
            {
                ftype.name: nn.Embedding(int(max_len), hidden_size)
                for ftype, max_len in self.max_lens.items()
            }
        )
        for emb in self.embeddings.values():
            nn.init.normal_(emb.weight, mean=0.0, std=init_std)

    def extra_repr(self) -> str:
        readable = {k.name: v for k, v in self.max_lens.items()}
        return f"hidden_size={self.hidden_size}, max_lens={readable}"

    @torch.no_grad()
    def _empty_like(self, type_ids: torch.LongTensor) -> torch.Tensor:
        sample_emb = next(iter(self.embeddings.values())).weight
        B, T = type_ids.shape
        return type_ids.new_zeros(B, T, self.hidden_size, dtype=sample_emb.dtype)

    def forward(self, type_ids: torch.LongTensor) -> torch.Tensor:
        """Return the per-type position embedding for ``type_ids``.

        Args:
            type_ids: ``[B, T]`` long tensor whose values are FeatureType ids
                or ``-1``. ``-1`` (and any id not in ``max_lens``, e.g. ``OTHER``)
                contribute zero PE — used for act-head tokens that share this
                embedding table with vl features but shouldn't take PE (state
                token, learnable tokens, action query tokens, extra encoders
                that don't want per-token PE, etc.).

        Returns:
            ``[B, T, hidden_size]`` float tensor.
        """
        if type_ids.dim() != 2:
            raise ValueError(
                f"type_ids must be [B, T], got shape {tuple(type_ids.shape)}"
            )

        # Pre-allocate the output in the embedding's native dtype so that any
        # outer autocast in the caller can rely on it.
        out = self._empty_like(type_ids)

        for ftype, max_len in self.max_lens.items():
            mask = (type_ids == int(ftype))
            if not bool(mask.any()):
                continue
            emb = self.embeddings[ftype.name]

            # Sample-level cumsum gives 0..N-1 indices within each sample for
            # tokens of this type, regardless of how the type interleaves with
            # other types. Off-mask positions cumsum keeps incrementing too,
            # but we mask them out below so their values don't matter.
            local_idx = mask.long().cumsum(dim=1) - 1
            # Clamp to keep gather indices valid even when the mask is False
            # (those entries are zeroed by the mask multiplication later) and
            # to defensively cap any sample that exceeds ``max_len``.
            local_idx = local_idx.clamp(min=0, max=max_len - 1)

            pos = emb(local_idx)  # [B, T, D]
            out = out + pos * mask.unsqueeze(-1).to(pos.dtype)

        return out
