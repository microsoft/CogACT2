"""Transformer backbone for multimodal action prediction."""


from typing import Final, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.vision_transformer import Mlp
from timm.layers import use_fused_attn

from cogact.overwatch import initialize_overwatch
from cogact.models.utils.attn_backend import (
    call_attention_packed,
    resolve_attn_backend,
)
from cogact.models.policy_head.diffusion import hwt_rope
from cogact.models.policy_head.diffusion.norms import LayerNorm, RMSNorm

overwatch = initialize_overwatch(__name__)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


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
        self.projector = nn.Sequential(
            nn.Linear(action_size, hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
    def forward(self, x):
        x = self.projector(x)
        return x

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

    def forward(self, x, attn_mask=None, packed_ctx=None,
                rope_cs=None):
        """Forward pass with two input modes.

        Packed mode (FA only): ``x`` is ``(L, C)`` with ``L = sum(seqlens)``
        and ``packed_ctx = {"cu_seqlens": (B+1,), "max_seqlen": int}``.

        Padded mode (default): ``x`` is ``(B, N, C)`` with optional ``(B, N)``
        bool key-padding mask, dispatched through SDPA / fused_attn.

        ``rope_cs`` contains the HWT RoPE cosine and sine tensors shared by all layers.
        """
        if packed_ctx is not None:
            L, C = x.shape
            qkv = self.qkv(x).reshape(L, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(1)
            fuse_rope = self.compile_elementwise and x.is_cuda
            if fuse_rope:
                from .fused import qk_norm_rope
                q, k = qk_norm_rope(q, k, self.q_norm, self.k_norm, rope_cs)
            else:
                q, k = self.q_norm(q), self.k_norm(k)
            if not fuse_rope:
                q, k = hwt_rope.apply_rope(q, k, rope_cs)
            # FP32 norm weights can promote Q/K; FA kernels do not apply SDPA's autocast.
            out = call_attention_packed(
                q.to(v.dtype), k.to(v.dtype), v,
                backend=self.attn_backend,
                cu_seqlens=packed_ctx["cu_seqlens"],
                max_seqlen=packed_ctx["max_seqlen"],
                is_causal=False,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softcap=0.0,
            )
            out = out.reshape(L, C)
            out = self.proj(out)
            out = self.proj_drop(out)
            return out

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = hwt_rope.apply_rope(q, k, rope_cs)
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

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DiTBlock(nn.Module):
    """DiT block with shared adaLN modulation and a learned (1, 6, D) bias."""
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 ln_elementwise_affine=False, attn_backend: str = "auto",
                 qk_norm: bool = False,
                 compile_elementwise: bool = False,
                 **block_kwargs):
        super().__init__()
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
        self.mod_bias = nn.Parameter(torch.zeros(1, 6, hidden_size))

    def _compute_mods(self, c, seq_ids=None, num_sequences=None):
        """Add the block bias and return six modulation tensors.

        Args:
            c: Shared modulation with shape (B, 6, 1, D).
            seq_ids: Optional (L,) packed token sequence IDs; None keeps batch layout.
            num_sequences: Packed batch size; None derives it from seq_ids.
        Returns:
            Six tensors of shape (B, 1, D), or (L, D) with seq_ids.
        """
        assert c.dim() == 4 and c.shape[1] == 6, \
            f"Shared modulation expects c: (B, 6, 1, D), got {tuple(c.shape)}"
        mods = (self.mod_bias.unsqueeze(2) + c).unbind(dim=1)  # 6 × (B, 1, D)
        if seq_ids is None:
            return mods
        # Reuse packed metadata to avoid GPU synchronization.
        n_seq = num_sequences if num_sequences is not None else int(seq_ids.max()) + 1
        assert mods[0].shape[0] == n_seq, (
            f"adaLN cond batch {mods[0].shape[0]} != packed batch {n_seq}; "
            "the timestep tensor must carry the full batch dim"
        )
        return tuple(m.squeeze(1).index_select(0, seq_ids) for m in mods)

    def forward(self, x, attn_mask=None, packed_ctx=None,
                rope_cs=None, c=None, seq_ids=None):
        """Apply shared adaLN attention and MLP to padded (B, T, D) or packed (L, D) x.

        Args:
            x: Input token features in padded or packed layout.
            attn_mask: Optional (B, T) key-padding mask for padded input.
            packed_ctx: Optional cumulative sequence lengths and maximum packed length.
            rope_cs: HWT cosine/sine tensors aligned with x.
            c: Shared modulation of shape (B, 6, 1, D).
            seq_ids: Optional (L,) sequence IDs for packed input.
        Returns:
            Updated token features with the same shape as x.
        """
        if self.compile_elementwise and x.is_cuda and seq_ids is not None:
            from .fused import packed_norm_modulate, packed_gate_add
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._compute_mods(c)
            assert packed_ctx is not None and c.shape[0] == packed_ctx["cu_seqlens"].numel() - 1
            branch = self.attn(
                packed_norm_modulate(self.norm1, x, shift_msa, scale_msa, seq_ids),
                attn_mask=attn_mask, packed_ctx=packed_ctx,
                rope_cs=rope_cs,
            )
            x = packed_gate_add(x, branch, gate_msa, seq_ids)
            branch = self.mlp(packed_norm_modulate(
                self.norm2, x, shift_mlp, scale_mlp, seq_ids))
            return packed_gate_add(x, branch, gate_mlp, seq_ids)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self._compute_mods(
                c, seq_ids=seq_ids,
                num_sequences=packed_ctx["cu_seqlens"].numel() - 1 if packed_ctx is not None else None,
            )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa),
            attn_mask=attn_mask, packed_ctx=packed_ctx,
            rope_cs=rope_cs,
        )
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    """Project DiT tokens after timestep-conditioned adaLN modulation."""
    def __init__(self, hidden_size, out_channels, ln_elementwise_affine=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.norm_final = LayerNorm(hidden_size, elementwise_affine=ln_elementwise_affine, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c=None):
        """Map (B, T, D) x and (B, 1, D) conditioning c to (B, T, out_channels)."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """Transformer action denoiser with shared adaLN and scaled residual initialization."""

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
        learn_sigma=False,
        action_feature_length=1,
        ln_elementwise_affine=False,
        attn_backend: str = "auto",
        pe_config: Optional[dict] = None,
        qk_norm: bool = False,
        input_x_norm: bool = False,
        input_z_norm: bool = False,
        auxiliary_condition_dim: Optional[int] = None,
        compile_elementwise: bool = False,
        first_frame_t=None,
    ):
        super().__init__()
        self.depth = depth
        self.hidden_size = hidden_size

        head_dim = hidden_size // num_heads

        self.pe_config = pe_config
        if pe_config is None or pe_config["pe_type"] != "hwt_rope":
            raise ValueError("DiT only supports pe_type='hwt_rope'")
        rope_config = pe_config["rope"]
        self.rope_base = float(rope_config["base"])
        self.rope_action_start = int(rope_config["action_start"])
        self.first_frame_t = first_frame_t
        self.d_rope = head_dim

        overwatch.info(
            f"Create DiT with action_dim={action_dim}, hidden_size={hidden_size}, depth={depth}, "
            f"num_heads={num_heads}, mlp_ratio={mlp_ratio}, class_dropout_prob={class_dropout_prob}, "
            f"token_size={token_size}, future_action_window_size={future_action_window_size}, "
            f"learn_sigma={learn_sigma}, "
            f"action_feature_length={action_feature_length}, head_dim={head_dim}, "
            f"attn_backend={attn_backend} -> {resolve_attn_backend(attn_backend)}, "
            f"pe_type=hwt_rope, "
            f"qk_norm={qk_norm}, compile_elementwise={compile_elementwise}, "
            f"input_x_norm={input_x_norm}, input_z_norm={input_z_norm}"
        )
        self.learn_sigma = learn_sigma
        self.in_channels = action_dim * 2
        self.out_channels = action_dim * 2 if learn_sigma else action_dim
        self.class_dropout_prob = class_dropout_prob
        self.num_heads = num_heads
        self.future_action_window_size = future_action_window_size
        self.x_embedder = ActionEmbedder(action_size=self.in_channels, hidden_size=hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.action_feature_length = action_feature_length
        self.z_embedder = LabelEmbedder(in_size=token_size, hidden_size=hidden_size, dropout_prob=class_dropout_prob, conditions_shape=(1, action_feature_length, token_size))

        # Normalize action and condition streams independently before concatenation.
        self.input_x_norm = LayerNorm(hidden_size, elementwise_affine=True) if input_x_norm else nn.Identity()
        self.input_z_norm = LayerNorm(hidden_size, elementwise_affine=True) if input_z_norm else nn.Identity()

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
                     qk_norm=qk_norm,
                     compile_elementwise=compile_elementwise) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, self.out_channels,
                                      ln_elementwise_affine=ln_elementwise_affine)
        # Shared (B, 6, 1, D) block modulation; the final layer has its own projection.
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

        nn.init.normal_(self.x_embedder.projector[0].weight, std=0.02)
        nn.init.constant_(self.x_embedder.projector[0].bias, 0)
        nn.init.normal_(self.x_embedder.projector[2].weight, std=0.02)
        nn.init.constant_(self.x_embedder.projector[2].bias, 0)
        # Initialize label embedding table:
        if self.class_dropout_prob > 0:
            nn.init.normal_(self.z_embedder.uncondition, std=0.02)
        nn.init.normal_(self.z_embedder.linear.weight, std=0.02)
        nn.init.constant_(self.z_embedder.linear.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        # Shared modulation starts at zero; each block has a random modulation bias.
        for block in self.blocks:
            nn.init.normal_(block.mod_bias, std=self.hidden_size ** -0.5)
        nn.init.zeros_(self.cond_proj_blocks[-1].weight)
        nn.init.zeros_(self.cond_proj_blocks[-1].bias)

        # Scale residual projections to limit variance through the transformer stack.
        L = self.depth
        residual_std = 1.0 / (5.0 * L * self.hidden_size) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=residual_std)
            if block.attn.proj.bias is not None:
                nn.init.zeros_(block.attn.proj.bias)
            nn.init.normal_(block.mlp.fc2.weight, std=residual_std)
            if block.mlp.fc2.bias is not None:
                nn.init.zeros_(block.mlp.fc2.bias)

    def forward(self, x, t, z, x_mask=None, z_attn_mask=None, x_attn_mask=None,
                type_ids=None, patch_ij=None, auxiliary_condition=None,
                auxiliary_drop_mask=None, first_frame_offset=None):
        """Predict action features after one pass through all transformer blocks.

        Args:
            x: Noisy actions (B, T_x, A), or actions concatenated with masks if x_mask is None.
            t: Diffusion timesteps (B,).
            z: Condition tokens (B, T_z, token_size).
            x_mask: Optional action mask broadcastable to x, concatenated after masking.
            z_attn_mask: Optional (B, T_z) valid-condition mask.
            x_attn_mask: Optional (B, T_x) valid-action mask; alone implies all z tokens valid.
            type_ids: (B, T_z) condition-token types for HWT RoPE.
            patch_ij: (B, T_z, 2) patch row/column, -1 for non-image tokens.
            auxiliary_condition: Optional (B, C_aux) state/FOV features for adaLN.
            auxiliary_drop_mask: Optional bool (B,); True selects null auxiliary features.
        Returns:
            Predicted features (B, future_action_window_size + 1, out_channels).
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
        block_c = self.cond_proj_blocks(t).unflatten(-1, (6, self.hidden_size)).unsqueeze(-2)
        x_len = x.shape[1]
        # Normalize each stream before concatenation.
        x = self.input_x_norm(x)
        c = self.input_z_norm(c)
        x = torch.cat((c, x), dim=1)             # (N, T_c+T_x, D)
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

        # Build HWT positions for the concatenated condition and action tokens.
        B_full, N_full = x.shape[0], x.shape[1]
        c_len = N_full - x_len
        assert type_ids is not None, "HWT RoPE requires cond-stream type_ids"
        assert type_ids.shape == (B_full, c_len), (
            f"type_ids shape {tuple(type_ids.shape)} != ({B_full}, {c_len}); "
            "PE expects cond-stream type_ids covering the c tokens."
        )
        action_ids = torch.full(
            (B_full, x_len), hwt_rope.ACTION_TYPE_ID, dtype=torch.long, device=x.device,
        )
        full_type_ids = torch.cat([type_ids.to(x.device), action_ids], dim=1)
        assert patch_ij is not None, "HWT RoPE requires patch_ij"
        assert patch_ij.shape == (B_full, c_len, 2), (
            f"patch_ij shape {tuple(patch_ij.shape)} != ({B_full}, {c_len}, 2)"
        )
        action_patch_ij = torch.full(
            (B_full, x_len, 2), -1, dtype=torch.long, device=x.device,
        )
        full_patch_ij = torch.cat([patch_ij.to(x.device), action_patch_ij], dim=1)
        pos_3d = hwt_rope.build_rope_pos_id_3d(
            full_type_ids, full_patch_ij, self.rope_action_start,
            history_t_minus_one=self.pe_config["rope"].get("history_t_minus_one", False),
            first_frame_t=self.first_frame_t, first_frame_offset=first_frame_offset,
        )
        cos, sin = hwt_rope.build_rope_cs_mrope(
            pos_3d, head_dim=self.d_rope, base=self.rope_base,
        )
        rope_cs = (cos, sin)

        # FA backends pack the sequence once at input level so per-layer
        # attention runs on (L, C) varlen tensors; SDPA / fused_attn use the
        # padded (B, N, C) layout with a 4D attn_mask.
        resolved = resolve_attn_backend(self.attn_backend)
        use_packed = (
            resolved in ("fa2", "fa4")
            and x.dtype in (torch.bfloat16, torch.float16)
        )

        if use_packed:
            from cogact.models.utils.attn_backend import pack_seq, unpack_seq, pack_like
            B, T, D = x.shape
            packed_mask = (
                attn_mask.bool() if attn_mask is not None
                else torch.ones(B, T, device=x.device, dtype=torch.bool)
            )
            x_packed, cu_seqlens, max_seqlen, valid_idx = pack_seq(x, packed_mask)
            cos_p, sin_p = pack_like(valid_idx, rope_cs[0], rope_cs[1])
            rope_cs_p = (cos_p, sin_p)
            packed_ctx = {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen}
            # seq_ids[l] = which batch element packed token l came from.
            seq_ids = valid_idx // T
            for block in self.blocks:
                x_packed = block(
                    x_packed, attn_mask=None, packed_ctx=packed_ctx,
                    rope_cs=rope_cs_p,
                    c=block_c, seq_ids=seq_ids,
                )
            x = unpack_seq(x_packed, valid_idx, B, T, D)
        else:
            for block in self.blocks:
                x = block(
                    x, attn_mask=attn_mask,
                    rope_cs=rope_cs,
                    c=block_c,
                )
        # Project only action tokens; FinalLayer is token-wise.
        outputs = self.final_layer(x[:, -(1 + self.future_action_window_size):, :], c=final_c)
        return outputs  #[B, T, C]

    def forward_with_cfg(self, x, t, z, x_mask, cfg_scale, z_attn_mask=None, x_attn_mask=None,
                         type_ids=None, patch_ij=None, auxiliary_condition=None,
                         auxiliary_drop_mask=None, first_frame_offset=None):
        """
        Forward pass of Diffusion, but also batches the unconditional forward pass for classifier-free guidance.

        ``x`` and ``z`` are already stacked as ``[cond; uncond]`` along the
        batch dim; only the first half of ``x`` is used and duplicated here.
        auxiliary_drop_mask: Optional bool (2*B,) for the paired batch; True selects null auxiliary conditions.
        """
        half = x[: len(x) // 2]
        # Ensure x_mask has the same number of dimensions as half
        if x_mask.ndim == 2:
            x_mask = x_mask.unsqueeze(-1)  # [B, T] -> [B, T, 1]
        half = half * x_mask
        half = torch.cat([half, x_mask], dim=2)
        combined = torch.cat([half, half], dim=0).to(next(self.x_embedder.parameters()).dtype)
        model_out = self.forward(combined, t, z, z_attn_mask=z_attn_mask, x_attn_mask=x_attn_mask,
                                 type_ids=type_ids, patch_ij=patch_ij,
                                 auxiliary_condition=auxiliary_condition,
                                 auxiliary_drop_mask=auxiliary_drop_mask, first_frame_offset=first_frame_offset).float()
        # Guidance applies to the predicted velocity/noise only. Under
        # learn_sigma the trailing variance channels pass through untouched.
        eps_dim = self.out_channels // 2 if self.learn_sigma else self.out_channels
        eps, rest = model_out[:, :, :eps_dim], model_out[:, :, eps_dim:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=2)
