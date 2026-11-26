# Source: cogact/models/policy_head/diffusion/models.py

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------
"""We use a small MLP consisting of a few residual blocks [20] for denoising. Each
block sequentially applies a LayerNorm (LN) [1], a linear layer, SiLU [12], and another linear layer,
merging with a residual connection. By default, we use 3 blocks and a width of 1024 channels.
The denoising MLP is conditioned on a vector z produced by the AR/MAR model (see Figure 1).
The vector z is added to the time embedding of the noise schedule time-step t, which serves as the
condition of the MLP in the LN layers via AdaLN [37]"""


from typing import Final, Optional
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
from timm.models.vision_transformer import Mlp
from timm.layers import use_fused_attn

from ....overwatch import initialize_overwatch
from ...utils.attn_backend import (
    call_attention_packed,
    resolve_attn_backend,
)
from . import prope
from .raype import RayPELayer
from .norms import LayerNorm, RMSNorm

overwatch = initialize_overwatch(__name__)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


#################################################################################
#               Embedding Layers for Timesteps and conditions                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(next(self.mlp.parameters()).dtype)
        t_emb = self.mlp(t_freq)
        return t_emb

class ActionEmbedder(nn.Module):
    def __init__(self, action_size, hidden_size):
        super().__init__()
        # self.linear = nn.Linear(action_size, hidden_size)
        self.projector = nn.Sequential(
            nn.Linear(action_size, hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
    def forward(self, x):
        # x = self.linear(x)
        x = self.projector(x)
        return x

class HistoryEmbedder(nn.Module):
    def __init__(self, action_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(action_size, hidden_size)

    def forward(self, x):
        x = self.linear(x)
        return x


# TO DO: add cfg learnable parameters
class LabelEmbedder(nn.Module):
    """
    Embeds conditions into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, in_size, hidden_size, dropout_prob=0.1, conditions_shape=(1, 1, 2304)):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.linear = nn.Linear(in_size, hidden_size)
        self.dropout_prob = dropout_prob
        if dropout_prob > 0:
            self.uncondition = nn.Parameter(torch.empty(conditions_shape[1:]))

    def token_drop(self, conditions, force_drop_ids=None):
        """
        Drops conditions to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(conditions.shape[0], device=conditions.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        if conditions.shape[1] == self.uncondition.shape[0] + 1:
            conditions = conditions.clone()
            conditions[:, 1:] = torch.where(drop_ids.unsqueeze(1).unsqueeze(1).expand(conditions.shape[0], self.uncondition.shape[0], self.uncondition.shape[1]), self.uncondition, conditions[:, 1:])
        else:
            conditions = torch.where(drop_ids.unsqueeze(1).unsqueeze(1).expand(conditions.shape[0], self.uncondition.shape[0], self.uncondition.shape[1]), self.uncondition, conditions)
        return conditions

    def forward(self, conditions, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            conditions = self.token_drop(conditions, force_drop_ids)
        embeddings = self.linear(conditions)
        return embeddings


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            attn_backend: str = "auto",
            compile_elementwise: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()
        self.attn_backend = attn_backend
        self.compile_elementwise = compile_elementwise

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def norm_rope(self, q, k, rope_cs):
        return prope.apply_rope(self.q_norm(q), self.k_norm(k), rope_cs, 0)

    def forward(self, x, attn_mask=None, packed_ctx=None,
                pe_state=None, raype_layer=None):
        """Forward pass with two input modes.

        Packed mode (FA only): ``x`` is ``(L, C)`` with ``L = sum(seqlens)``
        and ``packed_ctx = {"cu_seqlens": (B+1,), "max_seqlen": int}``.

        Padded mode (default): ``x`` is ``(B, N, C)`` with optional ``(B, N)``
        bool key-padding mask, dispatched through SDPA / fused_attn.

        ``pe_state`` bundles all shared PE inputs across layers:
            D, D_inv, rope_cs, d_prope, d_world, m_world, patch_ij, patch_hw,
            raype_aug_delta.
        ``raype_layer`` is per-block and passed separately.
        """
        pe = pe_state or {}
        prope_enabled = pe.get("prope_enabled", False)
        rope_enabled = pe.get("rope_enabled", False)
        raype_enabled = pe.get("raype_enabled", False)
        if raype_enabled:
            assert raype_layer is not None, "raype_enabled=True but raype_layer is None"

        if packed_ctx is not None:
            L, C = x.shape
            qkv = self.qkv(x).reshape(L, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(1)
            fuse_rope = self.compile_elementwise and x.is_cuda and rope_enabled and not prope_enabled
            if fuse_rope:
                from .fused import qk_norm_rope
                q, k = qk_norm_rope(q, k, self.q_norm, self.k_norm, pe["rope_cs"])
            else:
                q, k = self.q_norm(q), self.k_norm(k)
            if prope_enabled:
                q = prope.apply_blockdiag(pe["D"].transpose(-1, -2), q, pe["d_prope"])
                k = prope.apply_blockdiag(pe["D_inv"], k, pe["d_prope"])
                v = prope.apply_blockdiag(pe["D_inv"], v, pe["d_prope"])
                q, k = prope.apply_rope(q, k, pe["rope_cs"], pe["d_prope"])
            if rope_enabled and not fuse_rope:
                q, k = prope.apply_rope(q, k, pe["rope_cs"], 0)
            if raype_enabled:
                q, k = raype_layer(
                    q, k, pe["d_world"], pe["m_world"], pe["patch_ij"], pe["patch_hw"],
                    pe["raype_token_valid"], pe.get("raype_aug_delta"),
                )
            out = call_attention_packed(
                q, k, v,
                backend=self.attn_backend,
                cu_seqlens=packed_ctx["cu_seqlens"],
                max_seqlen=packed_ctx["max_seqlen"],
                is_causal=False,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softcap=0.0,
            )
            if prope_enabled:
                out = prope.apply_blockdiag(pe["D"], out, pe["d_prope"])
            out = out.reshape(L, C)
            out = self.proj(out)
            out = self.proj_drop(out)
            return out

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if rope_enabled:
            q, k = self.norm_rope(q, k, pe["rope_cs"])
        else:
            q, k = self.q_norm(q), self.k_norm(k)
        if prope_enabled:
            q = prope.apply_blockdiag(pe["D"].transpose(-1, -2), q, pe["d_prope"])
            k = prope.apply_blockdiag(pe["D_inv"], k, pe["d_prope"])
            v = prope.apply_blockdiag(pe["D_inv"], v, pe["d_prope"])
            q, k = prope.apply_rope(q, k, pe["rope_cs"], pe["d_prope"])
        if raype_enabled:
            q, k = raype_layer(
                q, k, pe["d_world"], pe["m_world"], pe["patch_ij"], pe["patch_hw"],
                pe["raype_token_valid"], pe.get("raype_aug_delta"),
            )
        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(1)
        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
                attn_mask=attn_mask,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn.masked_fill(attn_mask.logical_not(), float('-inf'))
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        if prope_enabled:
            x = prope.apply_blockdiag(pe["D"], x, pe["d_prope"])
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


#################################################################################
#                                 Core DiT Model                                #
#################################################################################

class DiTBlock(nn.Module):
    """
    A DiT block. When ``time_injection='adaln'`` uses adaLN-Zero to inject the
    timestep vector; with ``'add_to_z'`` or ``'add_to_x'`` it is a plain Pre-LN
    Transformer block. The caller adds t to condition or action tokens, respectively.

    ``adaln_style``:
      - ``'per_block_mlp'``: block owns ``Linear(D, 6D)``, consumes raw
        timestep vector ``c: (B, 1, D)``.
      - ``'shared_mlp'``: block owns only ``mod_bias: (1, 6, D)``; caller
        passes ``c: (B, 6, L, D)`` (produced by the outer shared cond_proj).
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 ln_elementwise_affine=False, attn_backend: str = "auto",
                 time_injection: str = "add_to_z",
                 qk_norm: bool = False,
                 adaln_style: str = "per_block_mlp",
                 compile_elementwise: bool = False,
                 **block_kwargs):
        super().__init__()
        assert time_injection in ("add_to_z", "add_to_x", "adaln"), \
            f"time_injection must be 'add_to_z', 'add_to_x' or 'adaln', got {time_injection!r}"
        if time_injection == "adaln":
            assert adaln_style in ("per_block_mlp", "shared_mlp"), \
                f"adaln_style must be 'per_block_mlp' or 'shared_mlp', got {adaln_style!r}"
        self.time_injection = time_injection
        self.adaln_style = adaln_style
        self.compile_elementwise = compile_elementwise
        self.hidden_size = hidden_size
        self.norm1 = LayerNorm(hidden_size, elementwise_affine=ln_elementwise_affine, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True,
                              qk_norm=qk_norm,
                              compile_elementwise=compile_elementwise,
                              attn_backend=attn_backend, **block_kwargs)
        self.norm2 = LayerNorm(hidden_size, elementwise_affine=ln_elementwise_affine, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        if self.time_injection == "adaln":
            if self.adaln_style == "per_block_mlp":
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(hidden_size, 6 * hidden_size, bias=True),
                )
            else:
                self.mod_bias = nn.Parameter(torch.zeros(1, 6, hidden_size))

    def _compute_mods(self, c, seq_ids=None, num_sequences=None):
        """Return the 6 modulation tensors.

        Batch-level input; block is agnostic to per-token seq/L.
        - ``per_block_mlp``: ``c: (B, 1, D)`` → MLP → chunk 6 × (B, 1, D).
        - ``shared_mlp``:    ``c: (B, 6, 1, D)`` → +bias → unbind 6 × (B, 1, D).

        When ``seq_ids: (L,) long`` is given (packed path), each of the 6
        outputs is scattered to ``(L, D)`` by ``mod[seq_ids]``. This avoids
        materializing L copies of the batch-level modulation before packing.
        """
        if self.adaln_style == "per_block_mlp":
            mods = self.adaLN_modulation(c).chunk(6, dim=-1)  # each (B, 1, D)
        else:
            assert c.dim() == 4 and c.shape[1] == 6, \
                f"shared_mlp expects c: (B, 6, 1, D), got {tuple(c.shape)}"
            mods = (self.mod_bias.unsqueeze(2) + c).unbind(dim=1)  # 6 × (B, 1, D)
        if seq_ids is None:
            return mods
        # Reuse packed metadata to avoid GPU synchronization.
        n_seq = num_sequences if num_sequences is not None else int(seq_ids.max()) + 1
        assert mods[0].shape[0] == n_seq, (
            f"adaLN cond batch {mods[0].shape[0]} != packed batch {n_seq}; "
            "the timestep tensor must carry the full batch dim"
        )
        return tuple(m.squeeze(1).index_select(0, seq_ids) for m in mods)  # 6 × (L, D)

    def forward(self, x, attn_mask=None, packed_ctx=None,
                pe_state=None, raype_layer=None, c=None, seq_ids=None):
        if self.time_injection == "adaln":
            assert c is not None, "DiTBlock(time_injection='adaln') requires c"
            if self.compile_elementwise and x.is_cuda and seq_ids is not None:
                from .fused import packed_norm_modulate, packed_gate_add
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._compute_mods(c)
                assert packed_ctx is not None and c.shape[0] == packed_ctx["cu_seqlens"].numel() - 1
                branch = self.attn(
                    packed_norm_modulate(self.norm1, x, shift_msa, scale_msa, seq_ids),
                    attn_mask=attn_mask, packed_ctx=packed_ctx,
                    pe_state=pe_state, raype_layer=raype_layer,
                )
                x = packed_gate_add(x, branch, gate_msa, seq_ids)
                branch = self.mlp(packed_norm_modulate(self.norm2, x, shift_mlp, scale_mlp, seq_ids))
                return packed_gate_add(x, branch, gate_mlp, seq_ids)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
                self._compute_mods(
                    c, seq_ids=seq_ids,
                    num_sequences=packed_ctx["cu_seqlens"].numel() - 1 if packed_ctx is not None else None,
                )
            x = x + gate_msa * self.attn(
                modulate(self.norm1(x), shift_msa, scale_msa),
                attn_mask=attn_mask, packed_ctx=packed_ctx,
                pe_state=pe_state, raype_layer=raype_layer,
            )
            x = x + gate_mlp * self.mlp(
                modulate(self.norm2(x), shift_mlp, scale_mlp)
            )
            return x
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, packed_ctx=packed_ctx,
                          pe_state=pe_state, raype_layer=raype_layer)
        x = x + self.mlp(self.norm2(x))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT. Owns ``Linear(D, 2D)`` for adaLN modulation
    when ``time_injection='adaln'``; expects ``c: (B, 1, D)``.
    """
    def __init__(self, hidden_size, out_channels, ln_elementwise_affine=False,
                 time_injection: str = "add_to_z"):
        super().__init__()
        assert time_injection in ("add_to_z", "add_to_x", "adaln"), \
            f"time_injection must be 'add_to_z', 'add_to_x' or 'adaln', got {time_injection!r}"
        self.time_injection = time_injection
        self.hidden_size = hidden_size
        self.norm_final = LayerNorm(hidden_size, elementwise_affine=ln_elementwise_affine, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        if self.time_injection == "adaln":
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 2 * hidden_size, bias=True),
            )

    def forward(self, x, c=None):
        if self.time_injection == "adaln":
            assert c is not None, "FinalLayer(time_injection='adaln') requires c"
            shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
            x = modulate(self.norm_final(x), shift, scale)
        else:
            x = self.norm_final(x)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """

    # Scope of the learnable ``positional_embedding``, per PE scheme: typed PE
    # covers the cond stream upstream, rotary / geometric schemes need none.
    PE_SCOPE = {
        "learnable": "all",
        "typed": "x_only",
        "prope": "none",
        "hwt_rope": "none",
        "t_rope": "none",
        "hwt_rope+raype": "none",
        "t_rope+raype": "none",
    }

    def __init__(
        self,
        action_dim=192,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        token_size=4096,
        future_action_window_size=1,
        past_action_window_size=0,
        learn_sigma=False,
        action_feature_length=1,
        max_sequence_length=None,
        use_state=False,
        ln_elementwise_affine=False,
        attn_backend: str = "auto",
        pe_config: Optional[dict] = None,
        time_injection: str = "add_to_z",
        qk_norm: bool = False,
        adaln_style: str = "shared_mlp",
        residual_init: str = "legacy",
        input_x_norm: bool = False,
        input_z_norm: bool = False,
        auxiliary_condition_dim: Optional[int] = None,
        loop_start: Optional[int] = None,
        loop_end: Optional[int] = None,
        loop_repeats: int = 1,
        compile_elementwise: bool = False,
    ):
        super().__init__()
        assert time_injection in ("add_to_z", "add_to_x", "adaln"), (
            f"time_injection must be 'add_to_z', 'add_to_x' or 'adaln', got {time_injection!r}"
        )
        if time_injection == "adaln":
            assert adaln_style in ("per_block_mlp", "shared_mlp"), (
                f"adaln_style must be 'per_block_mlp' or 'shared_mlp', got {adaln_style!r}"
            )
        assert residual_init in ("legacy", "scaled"), (
            f"residual_init must be 'legacy' or 'scaled', got {residual_init!r}"
        )
        if auxiliary_condition_dim is not None:
            assert time_injection == "adaln", "Auxiliary conditioning requires time_injection='adaln'"
        self.time_injection = time_injection
        self.adaln_style = adaln_style
        self.residual_init = residual_init
        # Keep physical modules registered once; execution indices also select RayPE.
        if type(loop_repeats) is not int or loop_repeats < 1:
            raise ValueError("loop_repeats must be a positive integer")
        if loop_start is None and loop_end is None and loop_repeats == 1:
            loop_start, loop_end = 0, depth
        if (type(loop_start) is not int or type(loop_end) is not int
                or not 0 <= loop_start < loop_end <= depth):
            raise ValueError(
                "loop_start and loop_end must define an integer interval "
                f"0 <= start < end <= depth ({depth}); required when loop_repeats > 1"
            )
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loop_repeats = loop_repeats
        self.block_execution_order = (
            tuple(range(loop_start))
            + tuple(range(loop_start, loop_end)) * loop_repeats
            + tuple(range(loop_end, depth))
        )
        self.depth = depth
        self.hidden_size = hidden_size

        head_dim = hidden_size // num_heads

        self.pe_config = pe_config
        pe_type = pe_config["pe_type"] if pe_config is not None else "learnable"
        assert pe_type in self.PE_SCOPE, (
            f"pe_type must be one of {sorted(self.PE_SCOPE)}, got {pe_type!r}"
        )
        self.pe_type = pe_type
        first_frame = (pe_config or {}).get("first_frame") or {}
        self.first_frame_t = first_frame.get("t", 0) if first_frame.get("enable", True) else 0
        self.pe_scope = self.PE_SCOPE[pe_type]

        self.prope_enabled = pe_type == "prope"
        self.rope_enabled = pe_type in ("hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")
        self.raype_enabled = pe_type in ("hwt_rope+raype", "t_rope+raype")

        if self.prope_enabled:
            prope_config = pe_config["prope"]
            ratio = float(prope_config["prope_dim_ratio"])
            d_prope = int(round(head_dim * ratio))
            d_prope = (d_prope // 4) * 4
            assert d_prope >= 4, f"d_prope={d_prope} < 4; increase head_dim or ratio"
            assert head_dim % 4 == 0, f"head_dim={head_dim} must be multiple of 4 for PRoPE"
            d_rope = head_dim - d_prope
            assert d_rope % 2 == 0, f"d_rope={d_rope} must be even for 1D RoPE"
            self.d_prope = d_prope
            self.d_rope = d_rope
            self.rope_base = float(prope_config["base"])
            self.prope_use_intrinsic = bool(prope_config.get("use_intrinsic", True))
            self.prope_translation_scale = float(prope_config.get("translation_scale", 1.0))
            self.rope_slots_per_image = int(prope_config["slots_per_image"])
            self.rope_action_start = int(prope_config["action_start"])
            assert self.rope_action_start >= self.rope_slots_per_image * len(prope.image_type_to_image_id_map()), \
                "prope.action_start must be >= slots_per_image * max_images"
            self.image_type_to_image_id = prope.image_type_to_image_id_map()
        elif self.rope_enabled:
            rope_config = pe_config["rope"]
            self.rope_base = float(rope_config["base"])
            self.rope_action_start = int(rope_config["action_start"])
            self.d_prope = 0
            self.d_rope = head_dim
            self.image_type_to_image_id = prope.image_type_to_image_id_map()
        else:
            self.d_prope = 0
            self.d_rope = 0

        overwatch.info(
            f"Create DiT with action_dim={action_dim}, hidden_size={hidden_size}, depth={depth}, "
            f"num_heads={num_heads}, mlp_ratio={mlp_ratio}, class_dropout_prob={class_dropout_prob}, "
            f"token_size={token_size}, future_action_window_size={future_action_window_size}, "
            f"past_action_window_size={past_action_window_size}, learn_sigma={learn_sigma}, "
            f"action_feature_length={action_feature_length}, max_sequence_length={max_sequence_length}, "
            f"use_state={use_state}, head_dim={head_dim}, "
            f"attn_backend={attn_backend} -> {resolve_attn_backend(attn_backend)}, "
            f"pe_scope={self.pe_scope}, pe_type={pe_type}, "
            f"time_injection={time_injection}, adaln_style={adaln_style}, "
            f"residual_init={residual_init}, qk_norm={qk_norm}, compile_elementwise={compile_elementwise}, "
            f"input_x_norm={input_x_norm}, input_z_norm={input_z_norm}, "
            f"loop=[{loop_start}:{loop_end}] x {loop_repeats}, "
            f"effective_depth={len(self.block_execution_order)}"
        )
        self.learn_sigma = learn_sigma
        self.in_channels = action_dim * 2
        self.out_channels = action_dim * 2 if learn_sigma else action_dim
        self.class_dropout_prob = class_dropout_prob
        self.num_heads = num_heads
        self.past_action_window_size = past_action_window_size
        self.future_action_window_size = future_action_window_size
        self.x_embedder = ActionEmbedder(action_size=self.in_channels, hidden_size=hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.action_feature_length = action_feature_length
        position_embedding_length = action_feature_length
        # if use_state:
        #     length += 1
        self.z_embedder = LabelEmbedder(in_size=token_size, hidden_size=hidden_size, dropout_prob=class_dropout_prob, conditions_shape=(1, position_embedding_length, token_size))

        # Optional per-token norm on each stream entering the transformer,
        # applied before the PE add. Nothing normalizes the VL features between
        # the LLM and z_embedder, so the two streams arrive at wildly different
        # scales; separate switches and separate affine because the corrections
        # go opposite ways.
        self.input_x_norm = LayerNorm(hidden_size, elementwise_affine=True) if input_x_norm else nn.Identity()
        self.input_z_norm = LayerNorm(hidden_size, elementwise_affine=True) if input_z_norm else nn.Identity()

        # num_patches = self.x_embedder.num_patches
        # # Will use fixed sin-cos embedding:

        # +1 for the conditional token, and 1 for the current action
        scale = hidden_size ** -0.5
        if self.pe_scope == "none":
            self.positional_embedding = None
        else:
            if self.pe_scope == "x_only":
                # Cover x (noisy action chunks) only.
                position_embedding_length = future_action_window_size + past_action_window_size + 1
                if max_sequence_length is not None:
                    # Explicit override means "max length of the x stream".
                    position_embedding_length = max_sequence_length
            else:
                # Cover c (cond) and x jointly.
                position_embedding_length = future_action_window_size + past_action_window_size + 1 + self.action_feature_length
                if use_state:
                    position_embedding_length += 1
                if max_sequence_length is not None:
                    position_embedding_length = max_sequence_length
            self.positional_embedding = nn.Parameter(
                scale * torch.randn(position_embedding_length, hidden_size))

        #self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.aux_embedder = None
        if auxiliary_condition_dim is not None:
            self.aux_embedder = nn.Sequential(
                nn.Linear(auxiliary_condition_dim, hidden_size), nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.null_aux_embedding = nn.Parameter(torch.zeros(1, hidden_size))
        self.attn_backend = attn_backend
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     ln_elementwise_affine=ln_elementwise_affine, attn_backend=attn_backend,
                     time_injection=time_injection,
                     qk_norm=qk_norm, adaln_style=adaln_style,
                     compile_elementwise=compile_elementwise) for _ in range(depth)
        ])
        # ---- RayPE: per-block RayPELayer (each holds its own scalar α, zero-init). ----
        if self.raype_enabled:
            raype_cfg = pe_config["raype"]
            gate_hidden = int(raype_cfg["gate_hidden"])
            self.raype_layers = nn.ModuleList([
                RayPELayer(head_dim=head_dim, gate_hidden=gate_hidden)
                for _ in range(depth)
            ])
            log_aug = raype_cfg["log_scale_aug"]
            self.raype_log_scale_aug = bool(log_aug["enabled"])
            self.raype_log_scale_aug_prob = float(log_aug["prob"])
            aug_range = log_aug["range"]
            self.raype_log_scale_aug_range = (float(aug_range[0]), float(aug_range[1]))
        else:
            self.raype_layers = None
        self.final_layer = FinalLayer(hidden_size, self.out_channels,
                                      ln_elementwise_affine=ln_elementwise_affine,
                                      time_injection=time_injection)
        # shared_mlp: outer Linear(D → 6D) whose output feeds all blocks as
        # ``e_mod: (B, 6, 1, D)``. The final_layer keeps its own Linear(D → 2D).
        if self.time_injection == "adaln" and self.adaln_style == "shared_mlp":
            self.cond_proj_blocks = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True),
            )
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # # Initialize (and freeze) pos_embed by sin-cos embedding:
        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        # w = self.x_embedder.proj.weight.data
        # nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        # nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.normal_(self.x_embedder.projector[0].weight, std=0.02)
        nn.init.constant_(self.x_embedder.projector[0].bias, 0)
        nn.init.normal_(self.x_embedder.projector[2].weight, std=0.02)
        nn.init.constant_(self.x_embedder.projector[2].bias, 0)

        # nn.init.normal_(self.history_embedder.linear.weight, std=0.02)
        # nn.init.constant_(self.history_embedder.linear.bias, 0)

        # Initialize label embedding table:
        if self.class_dropout_prob > 0:
            nn.init.normal_(self.z_embedder.uncondition, std=0.02)
        nn.init.normal_(self.z_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.z_embedder.linear.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # # Zero-out adaLN modulation layers in DiT blocks:
        # for block in self.blocks:
        #     nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
        #     nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        # nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        # nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        if self.time_injection == "adaln":
            # final_layer's D → 2D Linear is always zero-init (independent of adaln_style).
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
            if self.adaln_style == "per_block_mlp":
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            else:
                # Shared modulation starts at zero; each block has a random modulation bias.
                for block in self.blocks:
                    nn.init.normal_(block.mod_bias, std=self.hidden_size ** -0.5)
                nn.init.zeros_(self.cond_proj_blocks[-1].weight)
                nn.init.zeros_(self.cond_proj_blocks[-1].bias)

        # ---- Residual proj scaled init. ----
        # attn.proj + mlp.fc2 → std = 1 / sqrt(5 * L * D). Reduces variance
        # accumulation through deep residual stacks.
        if self.residual_init == "scaled":
            L = self.depth
            residual_std = 1.0 / (5.0 * L * self.hidden_size) ** 0.5
            for block in self.blocks:
                nn.init.normal_(block.attn.proj.weight, std=residual_std)
                if block.attn.proj.bias is not None:
                    nn.init.zeros_(block.attn.proj.bias)
                # timm Mlp: fc2 is the down-projection into hidden_size.
                nn.init.normal_(block.mlp.fc2.weight, std=residual_std)
                if block.mlp.fc2.bias is not None:
                    nn.init.zeros_(block.mlp.fc2.bias)

        # Runs after apply(_basic_init).
        if self.raype_layers is not None:
            for layer in self.raype_layers:
                nn.init.kaiming_uniform_(layer.G_s[0].weight, a=5 ** 0.5)
                nn.init.zeros_(layer.G_s[0].bias)
                nn.init.zeros_(layer.G_s[2].weight)
                nn.init.zeros_(layer.G_s[2].bias)
                nn.init.zeros_(layer.alpha)

    def forward(self, x, t, z, x_mask=None, z_attn_mask=None,
                return_all_hidden_states=False, x_attn_mask=None,
                intrinsic=None, cam2world=None, image_grid_patch=None, type_ids=None,
                patch_ij=None, patch_hw=None, view_calib_valid=None, auxiliary_condition=None,
                auxiliary_drop_mask=None, first_frame_offset=None):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        z: (N,) tensor of conditions
        auxiliary_condition: Optional (B, C_aux) state/FOV features for auxiliary adaLN.
        auxiliary_drop_mask: Optional bool (B,); True replaces auxiliary features with null, retaining t.
        z_attn_mask: optional [B, T_z] bool tensor over the cond stream.
        x_attn_mask: optional [B, T_x] bool tensor over the noisy-action stream.
            When supplied alone, all condition tokens are treated as valid.
        intrinsic/cam2world/image_grid_patch/type_ids: PRoPE inputs. Required
            when self.prope_enabled=True; ignored otherwise.
        """
        if z_attn_mask is None and x_attn_mask is not None:
            z_attn_mask = torch.ones(z.shape[:2], device=z.device, dtype=torch.bool)
        if x_mask is not None:
            # Ensure x_mask has the same number of dimensions as x
            if x_mask.ndim == 2:
                x_mask = x_mask.unsqueeze(-1)  # [B, T] -> [B, T, 1]
            x = x * x_mask
            x = torch.cat([x, x_mask], dim=2)
            x = x.to(next(self.x_embedder.parameters()).dtype)
        x = self.x_embedder(x)                   # (N, T, D)
        t = self.t_embedder(t)                   # (N, D)
        z = z.to(next(self.z_embedder.parameters()).dtype)
        z = self.z_embedder(z, self.training)    # (N, T_z, D)
        c = z
        block_c = final_c = None
        if self.time_injection == "add_to_x":
            x = x + t.unsqueeze(1)
        elif self.time_injection == "add_to_z":
            c = z + t.unsqueeze(1)
        else:  # adaln
            if self.aux_embedder is not None:
                assert auxiliary_condition is not None and z_attn_mask is not None, \
                    "Auxiliary adaLN requires auxiliary_condition and z_attn_mask"
                aux = self.aux_embedder(auxiliary_condition.to(self.aux_embedder[0].weight.dtype))
                keep_aux = z_attn_mask.bool().any(dim=1)
                if auxiliary_drop_mask is not None:
                    if auxiliary_drop_mask.shape != keep_aux.shape or auxiliary_drop_mask.dtype != torch.bool:
                        raise ValueError("auxiliary_drop_mask must be a bool tensor with shape (B,)")
                    keep_aux = keep_aux & ~auxiliary_drop_mask
                aux = torch.where(keep_aux[:, None], aux, self.null_aux_embedding)
                t = t + aux
            final_c = t.unsqueeze(1)
            if self.adaln_style == "shared_mlp":
                block_c = self.cond_proj_blocks(t).unflatten(-1, (6, self.hidden_size)).unsqueeze(-2)
            else:
                block_c = final_c
        x_len = x.shape[1]
        # Before the PE add, so the PE lands on a unit-scale stream.
        x = self.input_x_norm(x)
        c = self.input_z_norm(c)
        if self.pe_scope == "x_only":
            x = x + self.positional_embedding[:x_len]
        x = torch.cat((c, x), dim=1)             # (N, T_c+T_x, D)
        if self.pe_scope == "all":
            x = x + self.positional_embedding[:x.shape[1]]
        # Full-sequence key-padding mask over the [cond; action] concat.
        attn_mask = None
        if z_attn_mask is not None:
            B_full = z_attn_mask.shape[0]
            if x_attn_mask is None:
                x_part = torch.ones((B_full, x_len), device=z_attn_mask.device, dtype=torch.bool)
            else:
                assert x_attn_mask.shape == (B_full, x_len), \
                    f"x_attn_mask shape {tuple(x_attn_mask.shape)} != ({B_full}, {x_len})"
                x_part = x_attn_mask.bool()
            attn_mask = torch.cat([z_attn_mask.bool(), x_part], dim=1)

        # ---- PE per-token operator construction ----
        # Only schemes that reach attention build state; 'typed' / 'learnable'
        # get their positional signal elsewhere.
        D_op = D_inv_op = rope_cs = None
        d_world = m_world = full_patch_ij = full_patch_hw = raype_token_valid = None
        raype_aug_delta = None

        if self.prope_enabled or self.rope_enabled or self.raype_enabled:
            B_full, N_full = x.shape[0], x.shape[1]
            c_len = N_full - x_len
            assert type_ids is not None, \
                f"pe_type={self.pe_type!r} requires cond-stream type_ids"
            assert type_ids.shape == (B_full, c_len), (
                f"type_ids shape {tuple(type_ids.shape)} != ({B_full}, {c_len}); "
                "PE expects cond-stream type_ids covering the c tokens."
            )
            action_ids = torch.full(
                (B_full, x_len), prope.ACTION_TYPE_ID, dtype=torch.long, device=x.device,
            )
            full_type_ids = torch.cat([type_ids.to(x.device), action_ids], dim=1)

            if self.pe_type == "prope":
                assert intrinsic is not None and cam2world is not None, \
                    "pe_type=prope requires intrinsic / cam2world"
                assert intrinsic.shape[1] == cam2world.shape[1], (
                    "N_img dim must match across intrinsic / cam2world"
                )
                P_tilde = prope.build_P_tilde(
                    intrinsic, cam2world,
                    use_intrinsic=self.prope_use_intrinsic,
                    translation_scale=self.prope_translation_scale,
                )
                D_op, D_inv_op = prope.build_D_and_inv(P_tilde, full_type_ids, self.image_type_to_image_id)
                pos_id = prope.build_rope_pos_id(
                    full_type_ids, image_grid_patch,
                    self.image_type_to_image_id,
                    self.rope_slots_per_image, self.rope_action_start,
                )
                cos, sin = prope.build_rope_cs(pos_id, self.d_rope, base=self.rope_base)
                rope_cs = (cos, sin)
            else:
                # hwt_rope / t_rope (+/- raype). Require per-token patch_ij for
                # the cond stream; action tokens are appended with -1 sentinel.
                assert patch_ij is not None, \
                    f"pe_type={self.pe_type!r} requires patch_ij"
                assert patch_ij.shape == (B_full, c_len, 2), (
                    f"patch_ij shape {tuple(patch_ij.shape)} != ({B_full}, {c_len}, 2)"
                )
                action_patch_ij = torch.full(
                    (B_full, x_len, 2), -1, dtype=torch.long, device=x.device,
                )
                full_patch_ij = torch.cat([patch_ij.to(x.device), action_patch_ij], dim=1)

                if self.pe_type in ("hwt_rope", "hwt_rope+raype"):
                    pos_3d = prope.build_rope_pos_id_3d(
                        full_type_ids, full_patch_ij, self.rope_action_start,
                        history_t_minus_one=self.pe_config["rope"].get("history_t_minus_one", False),
                        first_frame_t=prope.resolve_first_frame_t(
                            self.first_frame_t, first_frame_offset, full_type_ids),
                    )
                    cos, sin = prope.build_rope_cs_mrope(
                        pos_3d, head_dim=self.d_rope,
                        mode="hwt_interleaved", base=self.rope_base,
                    )
                else:  # t_rope / t_rope+raype
                    pos_1d = prope.build_rope_pos_id_1d_running(full_type_ids, full_patch_ij, self.rope_action_start)
                    cos, sin = prope.build_rope_cs(pos_1d, self.d_rope, base=self.rope_base)
                rope_cs = (cos, sin)

                if self.raype_enabled:
                    assert patch_hw is not None and intrinsic is not None and cam2world is not None, \
                        "pe_type contains +raype but patch_hw / intrinsic / cam2world missing"
                    from .raype_geom import compute_plucker_per_token
                    action_patch_hw = torch.ones(
                        (B_full, x_len, 2), dtype=torch.long, device=x.device,
                    )
                    full_patch_hw = torch.cat([patch_hw.to(x.device), action_patch_hw], dim=1)
                    if attn_mask is not None:
                        # Zero-filled padding is not an image patch. Restore
                        # safe geometry after RoPE positions are constructed,
                        # preserving their numbering for every mask layout.
                        full_patch_ij = full_patch_ij.masked_fill(~attn_mask.unsqueeze(-1), -1)
                        full_patch_hw = full_patch_hw.masked_fill(~attn_mask.unsqueeze(-1), 1)
                    d_world, m_world, raype_token_valid = compute_plucker_per_token(
                        full_patch_ij, full_patch_hw, full_type_ids,
                        intrinsic, cam2world, self.image_type_to_image_id,
                        view_calib_valid,
                    )
                    if self.training and self.raype_log_scale_aug:
                        lo, hi = self.raype_log_scale_aug_range
                        # Per-clip scalar; broadcast to [B, N, 1]
                        rand = torch.rand(B_full, device=x.device)
                        mask = rand < self.raype_log_scale_aug_prob
                        delta = torch.zeros(B_full, device=x.device)
                        delta[mask] = torch.empty(int(mask.sum().item()), device=x.device).uniform_(lo, hi)
                        raype_aug_delta = delta.view(B_full, 1, 1)

        # FA backends pack the sequence once at input level so per-layer
        # attention runs on (L, C) varlen tensors; SDPA / fused_attn use the
        # padded (B, N, C) layout with a 4D attn_mask.
        resolved = resolve_attn_backend(self.attn_backend)
        use_packed = (
            resolved in ("fa2", "fa4")
            and x.dtype in (torch.bfloat16, torch.float16)
            and not return_all_hidden_states
        )

        if use_packed:
            from ...utils.attn_backend import pack_seq, unpack_seq, pack_like
            B, T, D = x.shape
            packed_mask = (
                attn_mask.bool() if attn_mask is not None
                else torch.ones(B, T, device=x.device, dtype=torch.bool)
            )
            x_packed, cu_seqlens, max_seqlen, valid_idx = pack_seq(x, packed_mask)
            if rope_cs is not None:
                cos_p, sin_p = pack_like(valid_idx, rope_cs[0], rope_cs[1])
                rope_cs_p = (cos_p, sin_p)
            else:
                rope_cs_p = None
            if D_op is not None:
                D_op_p, D_inv_op_p = pack_like(valid_idx, D_op, D_inv_op)
            else:
                D_op_p = D_inv_op_p = None
            if d_world is not None:
                d_world_p, m_world_p, patch_ij_p, patch_hw_p, raype_valid_p = pack_like(
                    valid_idx, d_world, m_world, full_patch_ij, full_patch_hw,
                    raype_token_valid,
                )
            else:
                d_world_p = m_world_p = patch_ij_p = patch_hw_p = raype_valid_p = None
            pe_state_packed = dict(
                prope_enabled=self.prope_enabled,
                rope_enabled=self.rope_enabled,
                raype_enabled=self.raype_enabled,
                D=D_op_p, D_inv=D_inv_op_p, rope_cs=rope_cs_p, d_prope=self.d_prope,
                d_world=d_world_p, m_world=m_world_p,
                patch_ij=patch_ij_p, patch_hw=patch_hw_p,
                raype_token_valid=raype_valid_p,
                raype_aug_delta=raype_aug_delta,
            )
            packed_ctx = {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen}
            # seq_ids[l] = which batch element packed token l came from.
            seq_ids = valid_idx // T
            for i in self.block_execution_order:
                block = self.blocks[i]
                x_packed = block(
                    x_packed, attn_mask=None, packed_ctx=packed_ctx,
                    pe_state=pe_state_packed,
                    raype_layer=self.raype_layers[i] if self.raype_enabled else None,
                    c=block_c, seq_ids=seq_ids,
                )
            x = unpack_seq(x_packed, valid_idx, B, T, D)
            hidden_states = None
        else:
            hidden_states = [x]
            pe_state = dict(
                prope_enabled=self.prope_enabled,
                rope_enabled=self.rope_enabled,
                raype_enabled=self.raype_enabled,
                D=D_op, D_inv=D_inv_op, rope_cs=rope_cs, d_prope=self.d_prope,
                d_world=d_world, m_world=m_world,
                patch_ij=full_patch_ij, patch_hw=full_patch_hw,
                raype_token_valid=raype_token_valid,
                raype_aug_delta=raype_aug_delta,
            )
            for i in self.block_execution_order:
                block = self.blocks[i]
                x = block(
                    x, attn_mask=attn_mask,
                    pe_state=pe_state,
                    raype_layer=self.raype_layers[i] if self.raype_enabled else None,
                    c=block_c,
                )
                hidden_states.append(x)
        # Project only action tokens; FinalLayer is token-wise.
        outputs = self.final_layer(x[:, -(1 + self.future_action_window_size):, :], c=final_c)
        if not return_all_hidden_states:
            return outputs  #[B, T, C]
        else:
            return outputs, hidden_states

    def forward_with_cfg(self, x, t, z, x_mask, cfg_scale, z_attn_mask=None, x_attn_mask=None,
                         intrinsic=None, cam2world=None, image_grid_patch=None, type_ids=None,
                         patch_ij=None, patch_hw=None, view_calib_valid=None, auxiliary_condition=None,
                         auxiliary_drop_mask=None, first_frame_offset=None):
        """
        Forward pass of Diffusion, but also batches the unconditional forward pass for classifier-free guidance.

        ``x`` and ``z`` are already stacked as ``[cond; uncond]`` along the
        batch dim; only the first half of ``x`` is used and duplicated here.
        auxiliary_drop_mask: Optional bool (2*B,) for the paired batch; True selects null auxiliary conditions.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        # Ensure x_mask has the same number of dimensions as half
        if x_mask.ndim == 2:
            x_mask = x_mask.unsqueeze(-1)  # [B, T] -> [B, T, 1]
        half = half * x_mask
        half = torch.cat([half, x_mask], dim=2)
        combined = torch.cat([half, half], dim=0).to(next(self.x_embedder.parameters()).dtype)
        model_out = self.forward(combined, t, z, z_attn_mask=z_attn_mask, x_attn_mask=x_attn_mask,
                                 intrinsic=intrinsic, cam2world=cam2world,
                                 image_grid_patch=image_grid_patch, type_ids=type_ids,
                                 patch_ij=patch_ij, patch_hw=patch_hw,
                                 view_calib_valid=view_calib_valid, auxiliary_condition=auxiliary_condition,
                                 auxiliary_drop_mask=auxiliary_drop_mask,
                                 first_frame_offset=first_frame_offset).float()
        # Guidance applies to the predicted velocity/noise only. Under
        # learn_sigma the trailing variance channels pass through untouched.
        eps_dim = self.out_channels // 2 if self.learn_sigma else self.out_channels
        eps, rest = model_out[:, :, :eps_dim], model_out[:, :, eps_dim:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=2)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   DiT Configs                                  #
#################################################################################

# def DiT_XL_2(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

# def DiT_XL_4(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

# def DiT_XL_8(**kwargs):
#     return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

# def DiT_L_2(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

# def DiT_L_4(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

# def DiT_L_8(**kwargs):
#     return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

# def DiT_B_2(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

# def DiT_B_4(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

# def DiT_B_8(**kwargs):
#     return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

# def DiT_S_2(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

# def DiT_S_4(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

# def DiT_S_8(**kwargs):
#     return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)
