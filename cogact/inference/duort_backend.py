"""Optional DuoRT dual-system CUDA-Graph runtime for CogACT2 inference."""

from __future__ import annotations

import copy
import threading
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cogact.models.policy_head.diffusion import hwt_rope
from cogact.models.policy_head.diffusion.models import DiT
from cogact.models.policy_head.flow_policy import build_time_schedule
from cogact.models.vl_encoder.feature_types import (
    IMAGE_FEATURE_TYPES,
    FeatureType,
    validate_first_frame_views,
)
from cogact.models.vl_encoder.qwen35vl import Qwen35VLEncoder
from cogact.utils.tensor_utils import concat_features

DUORT_BACKENDS = ("default", "duort")
DUORT_MODES = ("sync", "async")


def _require_duort() -> dict[str, Any]:
    try:
        from duort import (
            DualSystemDeployment,
            Engine,
            FastHead,
            SemanticStateView,
            SlowBackbone,
            SlowCaptureContext,
            TemporalChannel,
            mark_sliceable,
        )
    except ImportError as error:
        raise ImportError(
            "DuoRT backend requires the optional 'duort' package "
            "(install with 'pip install --no-deps --no-binary duort --no-build-isolation "
            "git+https://github.com/duort-project/duort.git')."
        ) from error
    return {
        "DualSystemDeployment": DualSystemDeployment,
        "Engine": Engine,
        "FastHead": FastHead,
        "SemanticStateView": SemanticStateView,
        "SlowBackbone": SlowBackbone,
        "SlowCaptureContext": SlowCaptureContext,
        "TemporalChannel": TemporalChannel,
        "mark_sliceable": mark_sliceable,
    }


def _unwrap_peft(module: nn.Module) -> nn.Module:
    base = getattr(module, "base_model", None)
    if base is not None and hasattr(base, "model"):
        return base.model
    return module


def _clone_module_sharing_tensors(
    module: nn.Module, *, bf16_autocast_linears: bool = False
) -> nn.Module:
    """Clone module wrapper hierarchy without mutating caller modules."""
    live_tensors = list(module.parameters()) + list(module.buffers())
    memo = {id(tensor): tensor for tensor in live_tensors}
    cloned = copy.deepcopy(module, memo=memo)
    if bf16_autocast_linears:
        with torch.no_grad():
            for sub in cloned.modules():
                if isinstance(sub, nn.Linear):
                    for attr in ("weight", "bias"):
                        param = getattr(sub, attr, None)
                        if isinstance(param, nn.Parameter) and param.dtype == torch.float32:
                            setattr(
                                sub,
                                attr,
                                nn.Parameter(
                                    param.detach().to(dtype=torch.bfloat16),
                                    requires_grad=False,
                                ),
                            )
    return cloned


def _pack_cond_stream(
    action_features: Tensor,
    cond_mask: Tensor,
    cond_type_ids: Tensor,
    cond_patch_ij: Tensor,
    *,
    channel_dim: int,
) -> Tensor:
    batch, seq_len, feat_dim = action_features.shape
    packed = torch.cat(
        (
            action_features.to(dtype=torch.bfloat16),
            cond_mask.to(dtype=torch.bfloat16).unsqueeze(-1),
            cond_type_ids.to(dtype=torch.bfloat16).unsqueeze(-1),
            cond_patch_ij.to(dtype=torch.bfloat16),
        ),
        dim=-1,
    )
    if packed.shape[-1] < channel_dim:
        packed = F.pad(packed, (0, channel_dim - packed.shape[-1]))
    return packed.reshape(1, batch * seq_len, channel_dim).contiguous()


def _unpack_cond_stream(
    packed: Tensor,
    *,
    batch_size: int,
    vlm_cond_len: int,
    hidden_dim: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    reshaped = packed.reshape(batch_size, vlm_cond_len, -1)
    action_features = reshaped[:, :, :hidden_dim]
    cond_mask = reshaped[:, :, hidden_dim] > 0.5
    cond_type_ids = reshaped[:, :, hidden_dim + 1].round().to(dtype=torch.long)
    cond_patch_ij = reshaped[:, :, hidden_dim + 2 : hidden_dim + 4].round().to(dtype=torch.long)
    return action_features, cond_mask, cond_type_ids, cond_patch_ij


def _build_slow_class(duort_symbols: dict[str, Any]) -> type:
    SlowBackbone = duort_symbols["SlowBackbone"]
    SlowCaptureContext = duort_symbols["SlowCaptureContext"]
    TemporalChannel = duort_symbols["TemporalChannel"]
    mark_sliceable = duort_symbols["mark_sliceable"]

    class CogACT2QwenSlowBackbone(SlowBackbone):
        """CUDA-Graph-clean System 2 wrapper around Qwen35VLEncoder (Qwen3.5 & Qwen3-VL)."""

        def __init__(
            self,
            encoder: Qwen35VLEncoder,
            *,
            batch_size: int,
            grid_thw_cpu: Tensor,
            pixel_values_shape: tuple[int, int],
            max_seq_len: int,
            vlm_cond_len: int,
            channel_dim: int,
            first_frame_enabled: bool,
            action_feature_length: int,
            auto_cast_bf16: bool,
            use_bf16: bool,
            device: torch.device,
        ) -> None:
            super().__init__()
            self.model_type = str(encoder.model_type)
            if self.model_type not in ("qwen3_5", "qwen3_vl"):
                raise ValueError(f"Unsupported Qwen35VLEncoder model_type={self.model_type!r}")
            self.vlm_model = _clone_module_sharing_tensors(
                encoder.model, bf16_autocast_linears=(auto_cast_bf16 and not use_bf16)
            ).eval()
            self.use_system_prompt = bool(encoder.processor.use_system_prompt)
            self.image_token_id = int(encoder.processor.image_token_id)
            text_cfg = getattr(self.vlm_model.config, "text_config", self.vlm_model.config)
            cfg_pad = getattr(text_cfg, "pad_token_id", None)
            if cfg_pad is None:
                cfg_pad = getattr(self.vlm_model.config, "pad_token_id", None)
            self.pad_id = int(encoder.pad_id if cfg_pad is None else cfg_pad)
            self.hidden_size = int(encoder.hidden_size)
            self.batch_size = int(batch_size)
            self.max_seq_len = int(max_seq_len)
            self.vlm_cond_len = int(vlm_cond_len)
            self.channel_dim = int(channel_dim)
            self.first_frame_enabled = bool(first_frame_enabled)
            self.action_feature_length = int(action_feature_length)
            self.auto_cast_bf16 = bool(auto_cast_bf16)

            visual = self.vlm_model.model.visual
            lm = self.vlm_model.model.language_model
            raw_visual = _unwrap_peft(visual)
            raw_lm = _unwrap_peft(lm)
            for sub_name, sub_cfg in (("vision", raw_visual.config), ("language", raw_lm.config)):
                impl = getattr(sub_cfg, "_attn_implementation", None)
                if impl is None:
                    sub_cfg._attn_implementation = "sdpa"
                elif impl != "sdpa":
                    raise ValueError(
                        f"DuoRT CUDA-Graph backend requires SDPA attention, got {sub_name} _attn_implementation={impl!r}"
                    )

            mark_sliceable(raw_visual.patch_embed)
            for blk in raw_visual.blocks:
                mark_sliceable(blk)
            mark_sliceable(raw_visual.merger)
            for layer in raw_lm.layers:
                attn_mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
                if attn_mod is not None:
                    mark_sliceable(attn_mod)
                mark_sliceable(layer.mlp)
                mark_sliceable(layer)

            if grid_thw_cpu.ndim != 2 or grid_thw_cpu.shape[1] != 3 or grid_thw_cpu.shape[0] <= 0:
                raise ValueError("image_grid_thw must have shape [num_images, 3]")
            if grid_thw_cpu.shape[0] % self.batch_size != 0:
                raise ValueError("image_grid_thw row count must be divisible by batch_size")

            merge = int(raw_visual.config.spatial_merge_size)
            views_per_sample = int(grid_thw_cpu.shape[0] // self.batch_size)
            raw_counts: list[int] = []
            merged_counts: list[int] = []
            for temporal, raw_h, raw_w in grid_thw_cpu.tolist():
                t_val, h_val, w_val = int(temporal), int(raw_h), int(raw_w)
                if t_val != 1 or h_val <= 0 or w_val <= 0 or h_val % merge or w_val % merge:
                    raise ValueError("CogACT2 Qwen images must be static and merge-aligned")
                raw_counts.append(h_val * w_val)
                merged_counts.append((h_val // merge) * (w_val // merge))

            if sum(raw_counts) != pixel_values_shape[0]:
                raise ValueError("pixel_values patch count disagrees with image_grid_thw")
            per_sample_merged = [
                sum(merged_counts[b * views_per_sample : (b + 1) * views_per_sample])
                for b in range(self.batch_size)
            ]
            if len(set(per_sample_merged)) != 1:
                raise ValueError("All samples in batch must share identical merged image token counts")

            self._grid_thw_cpu = grid_thw_cpu.detach().cpu().long()
            self._total_patches = int(pixel_values_shape[0])
            self._patch_width = int(pixel_values_shape[1])
            self._merged_per_sample = int(per_sample_merged[0])

            lengths_cpu = torch.tensor(raw_counts, dtype=torch.int32)
            self._cu_seqlens_cpu = F.pad(lengths_cpu.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)

            with torch.no_grad():
                grid_gpu = self._grid_thw_cpu.to(device=device)
                if self.model_type == "qwen3_5":
                    from transformers.models.qwen3_5.modeling_qwen3_5 import (
                        get_vision_bilinear_indices_and_weights,
                        get_vision_position_ids,
                    )

                    bil_idx, bil_w = get_vision_bilinear_indices_and_weights(
                        grid_gpu,
                        num_grid_per_side=raw_visual.num_grid_per_side,
                        spatial_merge_size=raw_visual.config.spatial_merge_size,
                        kwargs={},
                    )
                    pos_embeds = (raw_visual.pos_embed(bil_idx) * bil_w[:, :, None]).sum(0).detach()
                    vis_pos_ids = get_vision_position_ids(
                        grid_gpu, raw_visual.spatial_merge_size, kwargs={}
                    )
                    rotary = raw_visual.rotary_pos_emb(vis_pos_ids).reshape(self._total_patches, -1)
                else:
                    pos_embeds = raw_visual.fast_pos_embed_interpolate(grid_gpu).detach()
                    rotary = raw_visual.rot_pos_emb(grid_gpu).reshape(self._total_patches, -1)
                emb = torch.cat((rotary, rotary), dim=-1)
                vis_cos = emb.cos().detach()
                vis_sin = emb.sin().detach()

            self.register_buffer("_vis_pos_embeds", pos_embeds, persistent=False)
            self.register_buffer("_vis_cos", vis_cos, persistent=False)
            self.register_buffer("_vis_sin", vis_sin, persistent=False)

            channel_seq_len = self.batch_size * self.vlm_cond_len
            self.channel = TemporalChannel(
                hidden_dim=self.channel_dim,
                seq_len=channel_seq_len,
                mode="hidden",
            )
            self.obs_shape = (self._total_patches, self._patch_width)

            self._init_prompt_ring(
                prompt_len=1,
                embed_dim=4,
                default_seq_len=channel_seq_len,
                device=device,
            )
            slots = 4
            self.register_buffer(
                "slot_input_ids",
                torch.full(
                    (slots, self.batch_size, self.max_seq_len),
                    self.pad_id,
                    dtype=torch.long,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_attn_mask",
                torch.ones(
                    (slots, self.batch_size, self.max_seq_len), dtype=torch.bool, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_mrope_pos",
                torch.zeros(
                    (slots, 3, self.batch_size, self.max_seq_len), dtype=torch.long, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_text_pos",
                torch.zeros(
                    (slots, self.batch_size, self.max_seq_len), dtype=torch.long, device=device
                ),
                persistent=False,
            )
            default_img = (
                torch.arange(self._merged_per_sample, dtype=torch.long, device=device)
                .view(1, 1, -1)
                .repeat(slots, self.batch_size, 1)
            )
            self.register_buffer("slot_img_positions", default_img, persistent=False)
            self.register_buffer(
                "slot_gather_idx",
                torch.zeros(
                    (slots, self.batch_size, self.vlm_cond_len), dtype=torch.long, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_cond_mask",
                torch.ones(
                    (slots, self.batch_size, self.vlm_cond_len), dtype=torch.bool, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_cond_type_ids",
                torch.full(
                    (slots, self.batch_size, self.vlm_cond_len), -1, dtype=torch.long, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "slot_cond_patch_ij",
                torch.full(
                    (slots, self.batch_size, self.vlm_cond_len, 2),
                    -1,
                    dtype=torch.long,
                    device=device,
                ),
                persistent=False,
            )
            idx_1d = torch.arange(self.max_seq_len, dtype=torch.long, device=device)
            self.register_buffer("_q_idx", idx_1d[None, None, :, None], persistent=False)
            self.register_buffer("_k_idx", idx_1d[None, None, None, :], persistent=False)
            self.register_buffer("_cache_position", idx_1d, persistent=False)
            self._rope_cache: dict[tuple[Any, ...], tuple[Tensor, Tensor]] = {}

        @torch.no_grad()
        def prepare_prompt_payload(
            self, tokenize_results: dict[str, Any]
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            input_ids = tokenize_results["input_ids"]
            attn_mask = tokenize_results["attention_mask"]
            pixel_values = tokenize_results["pixel_values"]
            grid_thw = tokenize_results.get("image_grid_thw")
            type_ids = tokenize_results.get("type_ids")
            patch_ij = tokenize_results.get("patch_ij")
            if type_ids is None or patch_ij is None:
                raise ValueError("HWT RoPE requires tokenizer 'type_ids' and 'patch_ij'")
            if (
                input_ids.ndim != 2
                or int(input_ids.shape[0]) != self.batch_size
                or attn_mask.shape != input_ids.shape
                or type_ids.shape != input_ids.shape
            ):
                raise ValueError("Tokenized inputs must match calibrated batch_size and [B, L] shape")
            seq_len = int(input_ids.shape[1])
            if seq_len <= 0 or seq_len > self.max_seq_len:
                raise ValueError(
                    f"Tokenized Qwen prompt length {seq_len} exceeds duort_max_seq_len={self.max_seq_len}"
                )
            if patch_ij.shape != (self.batch_size, seq_len, 2):
                raise ValueError("Tokenizer patch_ij must have shape [B, L, 2]")
            if pixel_values.shape != (self._total_patches, self._patch_width):
                raise ValueError("Observed pixel_values shape changed after DuoRT calibration")

            ids_cpu = input_ids.detach().cpu().long()
            mask_cpu = attn_mask.detach().cpu().bool()
            if not bool(mask_cpu.any(dim=1).all()):
                raise ValueError("Each observation requires at least one valid VLM token")
            grid_cpu = (
                torch.tensor([[1, 16, 16]], dtype=torch.long).repeat(self.batch_size, 1)
                if grid_thw is None
                else grid_thw.detach().cpu().long()
            )
            if not torch.equal(grid_cpu, self._grid_thw_cpu):
                raise ValueError("Observed camera image_grid_thw changed after DuoRT calibration")

            type_cpu = type_ids.detach().cpu().long()
            patch_cpu = patch_ij.detach().cpu().long()

            pad_len = self.max_seq_len - seq_len
            if pad_len > 0:
                ids_padded = F.pad(ids_cpu, (0, pad_len), value=self.pad_id)
                mask_padded = F.pad(mask_cpu, (0, pad_len), value=False)
            else:
                ids_padded = ids_cpu
                mask_padded = mask_cpu

            img_mask_all = (ids_padded == self.image_token_id) & mask_padded
            img_pos_rows: list[Tensor] = []
            for b in range(self.batch_size):
                pos_b = torch.nonzero(img_mask_all[b], as_tuple=False).squeeze(-1)
                if int(pos_b.numel()) != self._merged_per_sample:
                    raise ValueError(
                        f"Expected {self._merged_per_sample} image placeholder tokens in sample {b}, "
                        f"got {int(pos_b.numel())}"
                    )
                img_pos_rows.append(pos_b.long())
            img_positions = torch.stack(img_pos_rows, dim=0)

            rope_key = (
                seq_len,
                bytes(mask_padded.numpy().tobytes()),
                bytes(img_positions.numpy().tobytes()),
            )
            cached_pos = self._rope_cache.get(rope_key)
            if cached_pos is None:
                mm_token_type_ids = (ids_padded == self.image_token_id).int()
                raw_model = _unwrap_peft(self.vlm_model.model)
                pos_ids, _ = raw_model.get_rope_index(
                    ids_padded,
                    mm_token_type_ids,
                    self._grid_thw_cpu,
                    None,
                    attention_mask=mask_padded.long(),
                )
                pos_ids = pos_ids.long().contiguous()
                if pos_ids.ndim == 3 and pos_ids.shape[0] == 4:
                    text_pos = pos_ids[0].contiguous()
                    mrope_pos = pos_ids[1:].contiguous()
                else:
                    mrope_pos = pos_ids
                    text_pos = pos_ids[0].contiguous()
                cached_pos = (mrope_pos, text_pos)
                if len(self._rope_cache) >= 16:
                    self._rope_cache.clear()
                self._rope_cache[rope_key] = cached_pos
            mrope_pos_3d, text_pos_2d = cached_pos

            gather_idx = torch.zeros((self.batch_size, self.vlm_cond_len), dtype=torch.long)
            cond_mask = torch.zeros((self.batch_size, self.vlm_cond_len), dtype=torch.bool)
            cond_type_ids = torch.full((self.batch_size, self.vlm_cond_len), -1, dtype=torch.long)
            cond_patch_ij = torch.full(
                (self.batch_size, self.vlm_cond_len, 2), -1, dtype=torch.long
            )

            if self.use_system_prompt:
                n_sys_raw = tokenize_results.get("n_system_tokens")
                if n_sys_raw is None:
                    raise ValueError("n_system_tokens is required when use_system_prompt=True")
                n_sys = torch.as_tensor(n_sys_raw).detach().cpu().long()
                if (
                    n_sys.shape != (self.batch_size,)
                    or n_sys.dtype != torch.long
                    or not bool(((n_sys > 0) & (n_sys < mask_cpu.sum(1))).all())
                ):
                    raise ValueError(
                        "n_system_tokens must contain a valid positive prefix length per sample"
                    )
                src_lists: list[Tensor] = []
                for b in range(self.batch_size):
                    keep_b = mask_cpu[b] & (torch.arange(seq_len) >= int(n_sys[b]))
                    src_b = torch.nonzero(keep_b, as_tuple=False).squeeze(-1)
                    src_lists.append(src_b)
                max_kept = max(int(s.numel()) for s in src_lists)
                if self.first_frame_enabled and max_kept > self.action_feature_length:
                    raise ValueError(
                        "First-frame conditioning exceeds action_feature_length; increase the token budget"
                    )
                kept_capped = min(max_kept, self.action_feature_length)
                if kept_capped > self.vlm_cond_len:
                    raise ValueError(
                        f"Post-system token count {kept_capped} exceeds calibrated vlm_cond_len={self.vlm_cond_len}"
                    )
                other_end = min(max_kept, self.vlm_cond_len)
                for b, src_b in enumerate(src_lists):
                    count_b = min(int(src_b.numel()), self.vlm_cond_len)
                    if count_b > 0:
                        gather_idx[b, :count_b] = src_b[:count_b]
                        cond_mask[b, :count_b] = True
                        cond_type_ids[b, :count_b] = type_cpu[b, src_b[:count_b]]
                        cond_patch_ij[b, :count_b] = patch_cpu[b, src_b[:count_b]]
                    if count_b < other_end:
                        cond_type_ids[b, count_b:other_end] = int(FeatureType.OTHER)
            else:
                valid_counts = mask_cpu.sum(dim=1)
                if self.first_frame_enabled and bool((valid_counts > self.action_feature_length).any()):
                    raise ValueError(
                        "First-frame conditioning exceeds action_feature_length; increase the token budget"
                    )
                max_valid_pos = 0
                for b in range(self.batch_size):
                    nz = torch.nonzero(mask_cpu[b], as_tuple=False).squeeze(-1)
                    if nz.numel() > 0:
                        max_valid_pos = max(max_valid_pos, int(nz[-1].item()) + 1)
                span_capped = min(max_valid_pos, self.action_feature_length)
                if span_capped > self.vlm_cond_len:
                    raise ValueError(
                        f"Active token span {span_capped} exceeds calibrated vlm_cond_len={self.vlm_cond_len}"
                    )
                take = min(seq_len, self.vlm_cond_len)
                idx_take = torch.arange(take, dtype=torch.long)
                for b in range(self.batch_size):
                    gather_idx[b, :take] = idx_take
                    cond_mask[b, :take] = mask_cpu[b, :take]
                    cond_type_ids[b, :take] = type_cpu[b, :take]
                    cond_patch_ij[b, :take] = patch_cpu[b, :take]

            if int(cond_type_ids.abs().max().item()) > 256 or int(cond_patch_ij.abs().max().item()) > 256:
                raise ValueError("Token type_ids or patch_ij exceed exact BF16 integer range")

            return (
                ids_padded,
                mask_padded,
                mrope_pos_3d,
                text_pos_2d,
                img_positions,
                gather_idx,
                cond_mask,
                cond_type_ids,
                cond_patch_ij,
            )

        @torch.no_grad()
        def set_prompt(
            self,
            prompt: Any,
            *,
            stream_id: int = 0,
            busy_rows: tuple[int, int] = (-1, -1),
        ) -> None:
            (
                ids_2d,
                mask_2d,
                mrope_3d,
                text_pos_2d,
                img_pos_2d,
                gather_2d,
                cond_mask_2d,
                cond_types_2d,
                cond_patch_3d,
            ) = prompt
            base_row = 4 * int(stream_id)
            cur_seq, cur_row = self._stream_prompt_meta[stream_id]
            target_row = base_row
            for offset in range(4):
                cand = base_row + offset
                if cand != cur_row and cand not in busy_rows:
                    target_row = cand
                    break
            dev = self.slot_input_ids.device
            self.slot_input_ids[target_row].copy_(ids_2d.to(device=dev, non_blocking=True))
            self.slot_attn_mask[target_row].copy_(mask_2d.to(device=dev, non_blocking=True))
            self.slot_mrope_pos[target_row].copy_(mrope_3d.to(device=dev, non_blocking=True))
            self.slot_text_pos[target_row].copy_(text_pos_2d.to(device=dev, non_blocking=True))
            self.slot_img_positions[target_row].copy_(img_pos_2d.to(device=dev, non_blocking=True))
            self.slot_gather_idx[target_row].copy_(gather_2d.to(device=dev, non_blocking=True))
            self.slot_cond_mask[target_row].copy_(cond_mask_2d.to(device=dev, non_blocking=True))
            self.slot_cond_type_ids[target_row].copy_(cond_types_2d.to(device=dev, non_blocking=True))
            self.slot_cond_patch_ij[target_row].copy_(cond_patch_3d.to(device=dev, non_blocking=True))
            self._stream_prompt_meta[stream_id] = (cur_seq, target_row)

        def forward(self, obs: Tensor, ctx: SlowCaptureContext) -> Tensor:
            if int(obs.size(0)) != 1:
                raise ValueError(f"Expected single folded DuoRT Slow stream, got {int(obs.size(0))}")
            dev = obs.device
            raw_visual = _unwrap_peft(self.vlm_model.model.visual)
            raw_lm = _unwrap_peft(self.vlm_model.model.language_model)

            with torch.autocast(
                "cuda",
                enabled=self.auto_cast_bf16,
                dtype=torch.bfloat16,
                cache_enabled=False,
            ):
                flat_px = obs.reshape(self._total_patches, self._patch_width)
                vis_hidden = raw_visual.patch_embed(flat_px)
                vis_hidden = vis_hidden + self._vis_pos_embeds.to(dtype=vis_hidden.dtype)
                pos_emb_pair = (self._vis_cos, self._vis_sin)

                deepstack_features: list[Tensor] = []
                ds_indexes = (
                    list(getattr(raw_visual, "deepstack_visual_indexes", ()))
                    if self.model_type == "qwen3_vl"
                    else []
                )
                for layer_num, blk in enumerate(raw_visual.blocks):
                    vis_hidden = blk(
                        vis_hidden,
                        cu_seqlens=self._cu_seqlens_cpu,
                        position_embeddings=pos_emb_pair,
                    )
                    if layer_num in ds_indexes:
                        ds_idx = ds_indexes.index(layer_num)
                        deepstack_features.append(raw_visual.deepstack_merger_list[ds_idx](vis_hidden))

                merged_tokens = raw_visual.merger(vis_hidden).reshape(
                    self.batch_size, self._merged_per_sample, self.hidden_size
                )

                rows = (
                    torch.zeros(1, dtype=torch.long, device=dev)
                    if ctx.prompt_slot_ids is None
                    else ctx.prompt_slot_ids.to(dtype=torch.long)
                )
                input_ids = self.slot_input_ids.index_select(0, rows).squeeze(0)
                attn_mask_2d = self.slot_attn_mask.index_select(0, rows).squeeze(0)
                mrope_pos = self.slot_mrope_pos.index_select(0, rows).squeeze(0)
                text_pos = self.slot_text_pos.index_select(0, rows).squeeze(0)
                img_pos = self.slot_img_positions.index_select(0, rows).squeeze(0)
                gather_idx = self.slot_gather_idx.index_select(0, rows).squeeze(0)
                cond_mask = self.slot_cond_mask.index_select(0, rows).squeeze(0)
                cond_types = self.slot_cond_type_ids.index_select(0, rows).squeeze(0)
                cond_patch = self.slot_cond_patch_ij.index_select(0, rows).squeeze(0)

                inputs_embeds = raw_lm.embed_tokens(input_ids)
                scatter_idx = img_pos.unsqueeze(-1).expand(-1, -1, inputs_embeds.size(-1))
                inputs_embeds = inputs_embeds.scatter(
                    1, scatter_idx, merged_tokens.to(dtype=inputs_embeds.dtype)
                )

                causal = (self._k_idx <= self._q_idx) & attn_mask_2d[:, None, None, :]
                causal = causal | ((self._k_idx == self._q_idx) & (~attn_mask_2d[:, None, :, None]))
                attn_mask_4d = torch.zeros(
                    (self.batch_size, 1, self.max_seq_len, self.max_seq_len),
                    dtype=inputs_embeds.dtype,
                    device=dev,
                ).masked_fill(~causal, torch.finfo(inputs_embeds.dtype).min)

                position_embeddings = raw_lm.rotary_emb(inputs_embeds, mrope_pos)
                layer_types = getattr(raw_lm.config, "layer_types", None)
                hidden_states = inputs_embeds
                for layer_idx, decoder_layer in enumerate(raw_lm.layers[: raw_lm.config.num_hidden_layers]):
                    if self.model_type == "qwen3_5" and layer_types is not None and layer_types[layer_idx] == "linear_attention":
                        layer_mask: Tensor | None = attn_mask_2d
                    else:
                        layer_mask = attn_mask_4d
                    hidden_states = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=layer_mask,
                        position_ids=text_pos,
                        past_key_values=None,
                        use_cache=False,
                        cache_position=self._cache_position,
                    )
                    if layer_idx < len(deepstack_features):
                        ds_batch = (
                            deepstack_features[layer_idx]
                            .reshape(self.batch_size, self._merged_per_sample, -1)
                            .to(dtype=hidden_states.dtype)
                        )
                        hidden_states = hidden_states.scatter_add(1, scatter_idx, ds_batch)

                last_hidden = raw_lm.norm(hidden_states)
                gather_3d = gather_idx.unsqueeze(-1).expand(-1, -1, self.hidden_size)
                action_features = torch.gather(last_hidden, 1, gather_3d) * cond_mask.unsqueeze(
                    -1
                ).to(dtype=last_hidden.dtype)
                packed = _pack_cond_stream(
                    action_features,
                    cond_mask,
                    cond_types,
                    cond_patch,
                    channel_dim=self.channel_dim,
                )
            ctx.write_hidden_state(packed)
            return packed

    return CogACT2QwenSlowBackbone


def _build_fast_class(duort_symbols: dict[str, Any]) -> type:
    FastHead = duort_symbols["FastHead"]
    SemanticStateView = duort_symbols["SemanticStateView"]
    TemporalChannel = duort_symbols["TemporalChannel"]

    class CogACT2FastHead(FastHead):
        """CUDA-Graph-clean System 1 Flow-Matching DiT head with hoisted conditioning."""

        fast_obs_is_noise = False
        rtc_conditioning_supported = False

        def __init__(
            self,
            vla: nn.Module,
            *,
            batch_size: int,
            state_width: int,
            extra_shapes: dict[str, tuple[int, ...]],
            vlm_cond_len: int,
            channel_dim: int,
            sample_step: int,
            sampler_type: str,
            rescale_t: float,
            polynomial_power: Optional[float],
            using_cfg: bool,
            cfg_baseline: str,
            auto_cast_bf16: bool,
            use_bf16: bool,
            num_slots: int,
            device: torch.device,
        ) -> None:
            super().__init__()
            if not isinstance(vla.act_head.net, DiT):
                raise TypeError("CogACT2FastHead requires a DiT action-head network")
            bf16_linears = bool(auto_cast_bf16 and not use_bf16)
            self.state_encoder = _clone_module_sharing_tensors(
                vla.state_encoder, bf16_autocast_linears=bf16_linears
            ).eval()
            self.extra_encoders = nn.ModuleDict(
                {
                    name: _clone_module_sharing_tensors(enc, bf16_autocast_linears=bf16_linears).eval()
                    for name, enc in vla.extra_encoders.items()
                }
            )
            self.extra_encoder_configs = copy.deepcopy(vla.extra_encoder_configs)
            self.dit: DiT = _clone_module_sharing_tensors(
                vla.act_head.net, bf16_autocast_linears=bf16_linears
            ).eval()

            self.batch_size = int(batch_size)
            self.state_width = int(state_width)
            self.hidden_size = int(vla.hidden_size)
            self.vlm_cond_len = int(vlm_cond_len)
            self.channel_dim = int(channel_dim)
            self.action_window = int(vla.future_action_window_size + 1)
            self.in_channels = int(vla.act_head.in_channels)
            self.cfg_type = str(vla.cfg_type)
            self.use_attn_mask = bool(vla.use_attn_mask)
            self.state_fov_injection = str(vla.state_fov_injection)
            self.use_fov_in_adaln = bool(vla.use_fov_in_adaln)
            self.auxiliary_condition_dim = vla.auxiliary_condition_dim
            self.predict_x0 = bool(vla.act_head.predict_x0)
            self.predict_x0_v = bool(vla.act_head.predict_x0_v)
            self.using_cfg = bool(using_cfg)
            self.cfg_baseline = str(cfg_baseline)
            self.sample_step = int(sample_step)
            self.sampler_type = str(sampler_type)
            self.rescale_t = float(rescale_t)
            self.polynomial_power = polynomial_power
            self.auto_cast_bf16 = bool(auto_cast_bf16)
            self.model_dtype = torch.bfloat16 if use_bf16 else torch.float32
            self.requires_relative_first_frame = (
                bool(vla.first_frame.get("enable")) and vla.first_frame.get("t") == "relative"
            )

            t_seq = build_time_schedule(
                self.sample_step,
                sampler_type=self.sampler_type,
                rescale_t=self.rescale_t,
                polynomial_power=self.polynomial_power,
            )
            self._t_pairs = [(float(t_seq[i]), float(t_seq[i + 1])) for i in range(len(t_seq) - 1)]

            self.action_dim = self.in_channels
            self.chunk_size = self.batch_size * self.action_window
            self.obs_shape = (2,)
            self.step_dt_ms = max(50.0, 120.0 / max(1, self.chunk_size - 1))
            self.max_q_len = max(64, self.chunk_size)
            self.max_q_heads = 32

            self.register_buffer(
                "_image_type_ids",
                torch.tensor([int(kind) for kind in IMAGE_FEATURE_TYPES], dtype=torch.long, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_history_type_ids",
                torch.tensor(
                    [
                        int(FeatureType.IMAGE_HISTORY_0),
                        int(FeatureType.IMAGE_HISTORY_1),
                        int(FeatureType.IMAGE_HISTORY_2),
                        int(FeatureType.IMAGE_HISTORY_HEAD),
                        int(FeatureType.IMAGE_HISTORY_LEFT),
                        int(FeatureType.IMAGE_HISTORY_RIGHT),
                    ],
                    dtype=torch.long,
                    device=device,
                ),
                persistent=False,
            )
            b_eff_init = (2 * self.batch_size) if (self.using_cfg and self.cfg_baseline != "none") else self.batch_size
            freq_dim = int(self.dit.t_embedder.frequency_embedding_size)
            step_t_freqs = []
            for t_cur, _ in self._t_pairs:
                t_b = torch.full((b_eff_init,), t_cur * 1000.0, device=device, dtype=torch.float32)
                half_f = freq_dim // 2
                freqs = torch.exp(
                    -np.log(10000.0)
                    * torch.arange(0, half_f, device=device, dtype=torch.float32)
                    / half_f
                )
                args_f = t_b[:, None] * freqs[None]
                emb_f = torch.cat([torch.cos(args_f), torch.sin(args_f)], dim=-1)
                if freq_dim % 2:
                    emb_f = torch.cat([emb_f, torch.zeros_like(emb_f[:, :1])], dim=-1)
                step_t_freqs.append(emb_f)
            self.register_buffer(
                "_step_t_freqs",
                torch.stack(step_t_freqs, dim=0) if step_t_freqs else torch.empty((0, b_eff_init, freq_dim), device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_current_state",
                torch.zeros(
                    (num_slots, self.batch_size, self.state_width),
                    dtype=self.model_dtype,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_current_state_mask",
                torch.zeros(
                    (num_slots, self.batch_size, self.state_width), dtype=torch.bool, device=device
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_drop_state",
                torch.zeros((num_slots, self.batch_size), dtype=torch.bool, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_has_drop_state",
                torch.zeros((num_slots,), dtype=torch.bool, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_action_mask",
                torch.ones(
                    (num_slots, self.batch_size, self.action_window, self.in_channels),
                    dtype=torch.bool,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_noise",
                torch.zeros(
                    (num_slots, self.batch_size, self.action_window, self.in_channels),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_cfg_scale",
                torch.ones((num_slots,), dtype=torch.float32, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_first_frame_offset",
                torch.zeros((num_slots, self.batch_size), dtype=torch.long, device=device),
                persistent=False,
            )
            self.register_buffer(
                "_buf_out_fp32",
                torch.zeros(
                    (num_slots, self.batch_size, self.action_window, self.in_channels),
                    dtype=torch.float32,
                    device=device,
                ),
                persistent=False,
            )

            self._extra_shapes = dict(extra_shapes)
            for name in self.extra_encoders:
                val_shape = self._extra_shapes[name]
                self.register_buffer(
                    f"_buf_extra_{name}",
                    torch.zeros((num_slots, *val_shape), dtype=self.model_dtype, device=device),
                    persistent=False,
                )
                if self.extra_encoder_configs[name].get("concat_mask", False):
                    mask_shape = self._extra_shapes[name + "_mask"]
                    self.register_buffer(
                        f"_buf_extra_{name}_mask",
                        torch.zeros((num_slots, *mask_shape), dtype=torch.bool, device=device),
                        persistent=False,
                    )
                if (name + "_valid") in self._extra_shapes:
                    valid_shape = self._extra_shapes[name + "_valid"]
                    self.register_buffer(
                        f"_buf_extra_{name}_valid",
                        torch.ones((num_slots, *valid_shape), dtype=torch.bool, device=device),
                        persistent=False,
                    )

        def validate_channel(self, channel: TemporalChannel) -> None:
            if channel.mode != "hidden" or channel.feature_dim != self.channel_dim:
                raise ValueError("CogACT2FastHead channel mismatch")

        def _encode_extras_slot(self, slots: Tensor, drop_state: Tensor, has_drop: Tensor) -> tuple[list[dict[str, Tensor]], dict[str, Tensor]]:
            extras: list[dict[str, Tensor]] = []
            raw_map: dict[str, Tensor] = {}
            for name, encoder in self.extra_encoders.items():
                cfg = self.extra_encoder_configs[name]
                x = getattr(self, f"_buf_extra_{name}").index_select(0, slots).squeeze(0)
                raw_map[name] = x
                mask_in = None
                if cfg.get("concat_mask", False):
                    mask_in = getattr(self, f"_buf_extra_{name}_mask").index_select(0, slots).squeeze(0)
                    if name == "history_state":
                        eff_drop = drop_state & has_drop.view(1)
                        mask_in = mask_in.masked_fill(eff_drop.reshape(-1, 1, 1), False)
                        x = x * mask_in
                    x = torch.cat([x, mask_in.to(x.dtype)], dim=-1)
                embed = encoder(x)
                if embed.ndim == 2:
                    embed = embed.unsqueeze(1)
                b_sz, l_sz, _ = embed.shape
                if mask_in is not None and mask_in.ndim == 3:
                    token_mask = mask_in.to(torch.bool).any(dim=-1)
                else:
                    token_mask = torch.ones(b_sz, l_sz, dtype=torch.bool, device=embed.device)
                if hasattr(self, f"_buf_extra_{name}_valid"):
                    valid = getattr(self, f"_buf_extra_{name}_valid").index_select(0, slots).squeeze(0)
                    if valid.ndim == 1:
                        valid = valid.unsqueeze(1)
                    token_mask = token_mask & valid
                extras.append(
                    {
                        "embed": embed,
                        "token_mask": token_mask,
                        "type_ids": torch.full((b_sz, l_sz), -1, dtype=torch.long, device=embed.device),
                    }
                )
            return extras, raw_map

        def forward(
            self, fast_obs: Tensor, state: SemanticStateView, _frozen_prefix: Tensor
        ) -> Tensor:
            slots = fast_obs[:, 0].to(dtype=torch.long)
            cur_state = self._buf_current_state.index_select(0, slots).squeeze(0)
            cur_state_mask = self._buf_current_state_mask.index_select(0, slots).squeeze(0)
            drop_state = self._buf_drop_state.index_select(0, slots).squeeze(0)
            has_drop = self._buf_has_drop_state.index_select(0, slots).squeeze(0)
            action_mask = self._buf_action_mask.index_select(0, slots).squeeze(0)
            noisy_action = self._buf_noise.index_select(0, slots).squeeze(0).float()
            cfg_scale = self._buf_cfg_scale.index_select(0, slots).squeeze(0)
            ff_offset = self._buf_first_frame_offset.index_select(0, slots).squeeze(0)

            packed, _delta_s = state.read_hidden()
            vlm_feat, vlm_mask, vlm_type_ids, vlm_patch_ij = _unpack_cond_stream(
                packed,
                batch_size=self.batch_size,
                vlm_cond_len=self.vlm_cond_len,
                hidden_dim=self.hidden_size,
            )

            with torch.autocast(
                "cuda",
                enabled=self.auto_cast_bf16,
                dtype=torch.bfloat16,
                cache_enabled=False,
            ):
                state_in = torch.cat([cur_state, cur_state_mask.to(cur_state.dtype)], dim=1)
                state_embeds = self.state_encoder(state_in)
                extras, raw_extras = self._encode_extras_slot(slots, drop_state, has_drop)

                vlm_feat_cast = vlm_feat.to(dtype=state_embeds.dtype)
                action_feature_list: list[tuple[Tensor, Any]] = [(vlm_feat_cast, vlm_mask)]
                action_type_id_list: list[Tensor] = [vlm_type_ids]
                action_patch_ij_list: list[Tensor] = [vlm_patch_ij]
                for extra in extras:
                    emb = extra["embed"].to(dtype=state_embeds.dtype)
                    action_feature_list.insert(0, (emb, extra["token_mask"]))
                    action_type_id_list.insert(0, extra["type_ids"])
                    action_patch_ij_list.insert(
                        0, torch.full((*emb.shape[:2], 2), -1, dtype=torch.long, device=emb.device)
                    )

                state_embed_3d = state_embeds.unsqueeze(1) if state_embeds.ndim == 2 else state_embeds
                eff_drop = drop_state & has_drop.view(1)
                state_tok_mask = (~eff_drop).unsqueeze(1)
                action_feature_list.insert(0, (state_embeds, state_tok_mask))
                action_type_id_list.insert(
                    0,
                    torch.full(
                        state_embed_3d.shape[:2],
                        int(FeatureType.NUMERIC_STATE),
                        dtype=torch.long,
                        device=state_embeds.device,
                    ),
                )
                action_patch_ij_list.insert(
                    0,
                    torch.full(
                        (*state_embed_3d.shape[:2], 2), -1, dtype=torch.long, device=state_embeds.device
                    ),
                )

                cond_features, cond_attn_mask = concat_features(action_feature_list, move_to_left=False)
                cond_type_ids = torch.cat(action_type_id_list, dim=1)
                cond_patch_ij = torch.cat(action_patch_ij_list, dim=1)
                visual_token_mask = torch.isin(cond_type_ids, self._image_type_ids)

                auxiliary: Optional[Tensor] = None
                if self.state_fov_injection == "adaln":
                    st_f = cur_state.to(dtype=cond_features.dtype).reshape(self.batch_size, -1)
                    stm_f = cur_state_mask.to(dtype=cond_features.dtype).reshape(self.batch_size, -1)
                    stm_f = stm_f.masked_fill(eff_drop.reshape(-1, 1), 0)
                    aux_parts = [st_f * stm_f, stm_f]
                    if self.use_fov_in_adaln:
                        fov_f = raw_extras["fov"].to(dtype=cond_features.dtype).reshape(self.batch_size, -1)
                        aux_parts.append(fov_f)
                    auxiliary = torch.cat(aux_parts, dim=-1)

                x_attn_mask = action_mask.any(dim=-1)
                paired_cfg = self.using_cfg and self.cfg_baseline != "none"
                dit = self.dit

                if paired_cfg:
                    type_ids_eff = torch.cat([cond_type_ids, cond_type_ids], dim=0)
                    patch_ij_eff = torch.cat([cond_patch_ij, cond_patch_ij], dim=0)
                    x_attn_eff = torch.cat([x_attn_mask, x_attn_mask], dim=0)
                    ff_eff = (
                        torch.cat([ff_offset, ff_offset], dim=0)
                        if self.requires_relative_first_frame
                        else None
                    )
                    aux_eff = torch.cat([auxiliary, auxiliary], dim=0) if auxiliary is not None else None
                    if self.cfg_type == "attn_mask":
                        z_eff = torch.cat([cond_features, cond_features], dim=0)
                        cond_m = cond_attn_mask.bool()
                        if self.cfg_baseline == "visual_only":
                            uncond_m = cond_m & visual_token_mask
                        else:
                            uncond_m = torch.zeros_like(cond_m)
                        z_attn_eff: Optional[Tensor] = torch.cat([cond_m, uncond_m], dim=0)
                        aux_drop: Optional[Tensor] = torch.cat(
                            [
                                torch.zeros(self.batch_size, dtype=torch.bool, device=z_eff.device),
                                torch.ones(self.batch_size, dtype=torch.bool, device=z_eff.device),
                            ],
                            dim=0,
                        )
                    else:
                        uncond = dit.z_embedder.uncondition.unsqueeze(0).expand(self.batch_size, -1, -1)
                        if cond_features.shape[1] == uncond.shape[1] + 1:
                            uncond = torch.cat([cond_features[:, :1], uncond], dim=1)
                        z_eff = torch.cat([cond_features, uncond.to(dtype=cond_features.dtype)], dim=0)
                        z_attn_eff = (
                            torch.cat([cond_attn_mask.bool(), cond_attn_mask.bool()], dim=0)
                            if self.use_attn_mask
                            else None
                        )
                        aux_drop = None
                else:
                    z_eff = cond_features
                    z_attn_eff = cond_attn_mask.bool() if self.use_attn_mask else None
                    x_attn_eff = x_attn_mask
                    type_ids_eff = cond_type_ids
                    patch_ij_eff = cond_patch_ij
                    aux_eff = auxiliary
                    aux_drop = None
                    ff_eff = ff_offset if self.requires_relative_first_frame else None

                # Hoist Euler-step-invariant condition projection, adaLN aux, mask, and 3D HWT RoPE.
                if z_attn_eff is None:
                    z_attn_eff = torch.ones(z_eff.shape[:2], device=z_eff.device, dtype=torch.bool)
                z_proj = dit.z_embedder(z_eff.to(next(dit.z_embedder.parameters()).dtype), False)
                c_tokens = dit.input_z_norm(z_proj)

                aux_hoisted: Optional[Tensor] = None
                if dit.aux_embedder is not None and aux_eff is not None:
                    aux_val = dit.aux_embedder(aux_eff.to(dit.aux_embedder[0].weight.dtype))
                    keep_aux = z_attn_eff.any(dim=1)
                    if aux_drop is not None:
                        keep_aux = keep_aux & (~aux_drop)
                    aux_hoisted = torch.where(keep_aux[:, None], aux_val, dit.null_aux_embedding)

                full_attn_mask = torch.cat([z_attn_eff, x_attn_eff.bool()], dim=1)
                b_eff = int(c_tokens.shape[0])
                action_ids = torch.full(
                    (b_eff, self.action_window),
                    hwt_rope.ACTION_TYPE_ID,
                    dtype=torch.long,
                    device=c_tokens.device,
                )
                full_type_ids = torch.cat([type_ids_eff, action_ids], dim=1)
                action_patch_ij = torch.full(
                    (b_eff, self.action_window, 2), -1, dtype=torch.long, device=c_tokens.device
                )
                full_patch_ij = torch.cat([patch_ij_eff, action_patch_ij], dim=1)
                non_image_pos, image_mask = hwt_rope._running_p_and_state_anchor(
                    full_type_ids, full_patch_ij, dit.rope_action_start
                )
                if dit.pe_config["rope"].get("history_t_minus_one", False):
                    image_t = -torch.isin(full_type_ids, self._history_type_ids).long()
                else:
                    image_t = torch.zeros_like(non_image_pos)
                ff_t = dit.first_frame_t
                if ff_t is not None:
                    if ff_t == "relative":
                        assert ff_eff is not None
                        rel_t = ff_eff.to(dtype=torch.float32)[:, None] / 25.0
                        image_t = torch.where(image_t == -1, rel_t.clamp_min(-1.0), image_t.float())
                        image_t = torch.where(
                            full_type_ids == int(FeatureType.IMAGE_INITIAL_HEAD), rel_t, image_t
                        )
                    else:
                        image_t = torch.where(
                            full_type_ids == int(FeatureType.IMAGE_INITIAL_HEAD),
                            torch.full_like(image_t, int(ff_t)),
                            image_t,
                        )
                pos_3d = torch.stack(
                    [
                        torch.where(image_mask, image_t, non_image_pos.to(dtype=image_t.dtype)),
                        torch.where(
                            image_mask,
                            full_patch_ij[..., 0].clamp(min=0).to(dtype=image_t.dtype),
                            non_image_pos.to(dtype=image_t.dtype),
                        ),
                        torch.where(
                            image_mask,
                            full_patch_ij[..., 1].clamp(min=0).to(dtype=image_t.dtype),
                            non_image_pos.to(dtype=image_t.dtype),
                        ),
                    ],
                    dim=-1,
                )
                rope_cs = hwt_rope.build_rope_cs_mrope(
                    pos_3d, head_dim=dit.d_rope, base=dit.rope_base
                )

                x_emb_dtype = next(dit.x_embedder.parameters()).dtype
                t_mlp_dtype = next(dit.t_embedder.mlp.parameters()).dtype
                x_mask_f = action_mask.to(dtype=torch.float32)
                eps_dim = dit.out_channels // 2 if dit.learn_sigma else dit.out_channels

                for step_idx, (t_cur, t_prev) in enumerate(self._t_pairs):
                    half = noisy_action * x_mask_f
                    half_in = torch.cat([half, x_mask_f], dim=2)
                    x_in = (
                        torch.cat([half_in, half_in], dim=0) if paired_cfg else half_in
                    ).to(dtype=x_emb_dtype)
                    x_tok = dit.input_x_norm(dit.x_embedder(x_in))

                    t_emb = dit.t_embedder.mlp(self._step_t_freqs[step_idx].to(dtype=t_mlp_dtype))
                    if aux_hoisted is not None:
                        t_emb = t_emb + aux_hoisted
                    final_c = t_emb.unsqueeze(1)
                    block_c = dit.cond_proj_blocks(t_emb).unflatten(-1, (6, dit.hidden_size)).unsqueeze(-2)

                    seq = torch.cat((c_tokens, x_tok), dim=1)
                    for block in dit.blocks:
                        seq = block(seq, attn_mask=full_attn_mask, rope_cs=rope_cs, c=block_c)
                    model_out = dit.final_layer(seq[:, -self.action_window :, :], c=final_c).float()

                    if paired_cfg:
                        eps, rest = model_out[:, :, :eps_dim], model_out[:, :, eps_dim:]
                        cond_eps, uncond_eps = torch.split(eps, self.batch_size, dim=0)
                        pred_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
                        pred = (
                            torch.cat([pred_eps, rest[: self.batch_size]], dim=2)
                            if rest.shape[2] > 0
                            else pred_eps
                        )
                    else:
                        pred = model_out

                    if self.predict_x0:
                        pred = (noisy_action - pred) / t_cur
                    elif self.predict_x0_v:
                        pred = noisy_action / t_cur - pred
                    noisy_action = noisy_action - (t_cur - t_prev) * pred

            self._buf_out_fp32.index_copy_(0, slots, noisy_action.unsqueeze(0))
            return noisy_action.reshape(1, self.chunk_size, self.in_channels).to(dtype=torch.bfloat16)

    return CogACT2FastHead


class DuoRTCogACTRunner:
    """Drop-in DuoRT execution wrapper around CogACT2.predict_action_batch."""

    def __init__(
        self,
        vla: nn.Module,
        *,
        auto_cast_bf16: bool = True,
        use_bf16: bool = False,
        mode: str = "sync",
        max_seq_len: Optional[int] = None,
        slow_rate_hz: float = 5.0,
        fast_rate_hz: float = 20.0,
        max_slice_ms: float = 8.0,
        compile_fast: bool = True,
    ) -> None:
        if mode not in DUORT_MODES:
            raise ValueError(f"duort_mode must be one of {DUORT_MODES}, got {mode!r}")
        if not auto_cast_bf16 and not use_bf16:
            raise ValueError(
                "DuoRT backend uses bfloat16 TemporalChannel buffers and cannot be combined with --fp32 or fp32 presets"
            )
        if max_seq_len is not None and (type(max_seq_len) is not int or max_seq_len <= 0):
            raise ValueError("max_seq_len must be a positive integer or None")
        if slow_rate_hz <= 0 or fast_rate_hz <= 0 or max_slice_ms <= 0:
            raise ValueError("DuoRT rates and slice budgets must be positive")
        if len(getattr(vla, "backbone_list", ())) != 1 or not isinstance(
            vla.backbone_list[0], Qwen35VLEncoder
        ):
            raise TypeError("DuoRTCogACTRunner requires a single Qwen35VLEncoder backbone")
        if not isinstance(getattr(vla.act_head, "net", None), DiT):
            raise TypeError("DuoRTCogACTRunner requires a FlowModel DiT action head")
        attn_backend = getattr(vla.act_head.net, "attn_backend", "sdpa")
        if attn_backend != "sdpa":
            raise ValueError(
                f"DuoRT CUDA-Graph backend requires SDPA attention, got attn_backend={attn_backend!r}"
            )
        encoder_0: Qwen35VLEncoder = vla.backbone_list[0]
        for sub_name, sub_mod in (("vision", encoder_0.vision_tower), ("language", encoder_0.language_model)):
            impl = getattr(_unwrap_peft(sub_mod).config, "_attn_implementation", None)
            if impl not in (None, "sdpa"):
                raise ValueError(
                    f"DuoRT CUDA-Graph backend requires SDPA attention, got {sub_name} _attn_implementation={impl!r}"
                )
        device = next(vla.parameters()).device
        if device.type != "cuda":
            raise ValueError("DuoRTCogACTRunner requires a CUDA-resident CogACT2 model")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())

        self._duort = _require_duort()
        self.vla = vla
        self.device = device
        self.auto_cast_bf16 = bool(auto_cast_bf16)
        self.use_bf16 = bool(use_bf16)
        self.mode = mode
        self.max_seq_len: Optional[int] = None if max_seq_len is None else int(max_seq_len)
        self.slow_rate_hz = float(slow_rate_hz)
        self.fast_rate_hz = float(fast_rate_hz)
        self.max_slice_ms = float(max_slice_ms)
        self.compile_fast = bool(compile_fast)

        self._lock = threading.Lock()
        self._engine: Any = None
        self._slow_module: Any = None
        self._fast_module: Any = None
        self._parity: int = 0
        self._calibrated_sig: Optional[tuple[Any, ...]] = None
        self._last_instruction: Optional[tuple[str, ...]] = None
        self._last_infer_mono: Optional[float] = None

    @property
    def calibration_info(self) -> Optional[dict[str, Any]]:
        return None if self._engine is None else self._engine.calibration_info

    def reset(self) -> None:
        """Clear cross-request Slow/Fast ring state before a new session or episode."""
        with self._lock:
            if self._engine is not None:
                self._engine.reset()
            self._parity = 0
            self._last_instruction = None
            self._last_infer_mono = None

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.stop()
                self._engine = None

    def _ensure_calibrated(
        self,
        tokenize_results: Optional[dict[str, Any]],
        *,
        batch_size: int,
        state_width: int,
        extra_shapes: dict[str, tuple[int, ...]],
        sample_step: int,
        sampler_type: str,
        rescale_t: float,
        polynomial_power: Optional[float],
        using_cfg: bool,
        cfg_baseline: str,
    ) -> None:
        sig = (
            batch_size,
            state_width,
            tuple(sorted(extra_shapes.items())),
            sample_step,
            sampler_type,
            float(rescale_t),
            polynomial_power,
            using_cfg,
            cfg_baseline,
        )
        if self._engine is not None:
            if sig != self._calibrated_sig:
                raise ValueError(
                    "DuoRT static CUDA-Graph configuration (batch_size, schedule, or CFG mode) "
                    "changed after calibration"
                )
            return
        assert tokenize_results is not None

        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False):
            SlowCls = _build_slow_class(self._duort)
            FastCls = _build_fast_class(self._duort)
            DualSystemDeployment = self._duort["DualSystemDeployment"]
            Engine = self._duort["Engine"]

            encoder: Qwen35VLEncoder = self.vla.backbone_list[0]
            px = tokenize_results["pixel_values"]
            grid = tokenize_results.get("image_grid_thw")
            grid_cpu = (
                torch.tensor([[1, 16, 16]], dtype=torch.long).repeat(batch_size, 1)
                if grid is None
                else grid.detach().cpu().long()
            )
            seq_len = int(tokenize_results["input_ids"].shape[1])
            if seq_len <= 0:
                raise ValueError("Tokenized Qwen prompt must be non-empty")
            if self.max_seq_len is not None:
                if seq_len > self.max_seq_len:
                    raise ValueError(
                        f"Tokenized Qwen prompt length {seq_len} exceeds duort_max_seq_len={self.max_seq_len}"
                    )
                eff_seq_len = self.max_seq_len
            else:
                eff_seq_len = ((seq_len + 64 + 63) // 64) * 64

            act_feat_len = int(self.vla.action_feature_length)
            if self.vla.cfg_type == "attn_mask":
                if encoder.processor.use_system_prompt and tokenize_results.get("n_system_tokens") is not None:
                    min_sys = int(torch.as_tensor(tokenize_results["n_system_tokens"]).detach().cpu().min().item())
                    max_post_sys = max(1, eff_seq_len - max(0, min_sys))
                else:
                    max_post_sys = eff_seq_len
                vlm_cond_len = min(act_feat_len, max_post_sys)
            else:
                vlm_cond_len = act_feat_len
            channel_dim = ((int(self.vla.hidden_size) + 4 + 3) // 4) * 4
            first_frame = self.vla.configs.get("first_frame") or {}

            slow = SlowCls(
                encoder,
                batch_size=batch_size,
                grid_thw_cpu=grid_cpu,
                pixel_values_shape=(int(px.shape[0]), int(px.shape[1])),
                max_seq_len=eff_seq_len,
                vlm_cond_len=vlm_cond_len,
                channel_dim=channel_dim,
                first_frame_enabled=bool(first_frame.get("enable", False)),
                action_feature_length=act_feat_len,
                auto_cast_bf16=self.auto_cast_bf16,
                use_bf16=self.use_bf16,
                device=self.device,
            ).to(self.device)

            init_payload = slow.prepare_prompt_payload(tokenize_results)
            for slot_row in range(4):
                slow.slot_input_ids[slot_row].copy_(init_payload[0].to(self.device))
                slow.slot_attn_mask[slot_row].copy_(init_payload[1].to(self.device))
                slow.slot_mrope_pos[slot_row].copy_(init_payload[2].to(self.device))
                slow.slot_text_pos[slot_row].copy_(init_payload[3].to(self.device))
                slow.slot_img_positions[slot_row].copy_(init_payload[4].to(self.device))
                slow.slot_gather_idx[slot_row].copy_(init_payload[5].to(self.device))
                slow.slot_cond_mask[slot_row].copy_(init_payload[6].to(self.device))
                slow.slot_cond_type_ids[slot_row].copy_(init_payload[7].to(self.device))
                slow.slot_cond_patch_ij[slot_row].copy_(init_payload[8].to(self.device))

            fast = FastCls(
                self.vla,
                batch_size=batch_size,
                state_width=state_width,
                extra_shapes=extra_shapes,
                vlm_cond_len=vlm_cond_len,
                channel_dim=channel_dim,
                sample_step=sample_step,
                sampler_type=sampler_type,
                rescale_t=rescale_t,
                polynomial_power=polynomial_power,
                using_cfg=using_cfg,
                cfg_baseline=cfg_baseline,
                auto_cast_bf16=self.auto_cast_bf16,
                use_bf16=self.use_bf16,
                num_slots=2,
                device=self.device,
            ).to(self.device)

            dev_idx = int(self.device.index or 0)
            deployment = DualSystemDeployment(
                channel=slow.channel,
                slow_replicas=[[slow]],
                fast_shards=[fast],
                action_dim=fast.action_dim,
                chunk_size=fast.chunk_size,
                slow_obs_shape=slow.obs_shape,
                fast_obs_shape=fast.obs_shape,
                fast_obs_is_noise=False,
                rtc_conditioning_supported=False,
                step_dt_ms=fast.step_dt_ms,
                max_q_len=fast.max_q_len,
                max_q_heads=fast.max_q_heads,
            )
            deadline_ms = min(40.0, 0.8 * (1000.0 / self.fast_rate_hz))
            self._engine = Engine(
                deployment=deployment,
                num_streams=1,
                slow_devices=dev_idx,
                fast_devices=dev_idx,
                slow_rate_hz=self.slow_rate_hz,
                fast_rate_hz=self.fast_rate_hz,
                deadline_ms=deadline_ms,
                max_slice_ms=self.max_slice_ms,
                slow_batch_size=1,
                buckets=(1,),
                compile_fast=self.compile_fast,
                rtc_inpaint=False,
                interpolate_actions=False,
                auto_start=True,
            )
            self._slow_module = slow
            self._fast_module = fast
            self._calibrated_sig = sig

    @torch.inference_mode()
    def predict_action_batch(
        self,
        image,
        instruction: list[str],
        current_state,
        current_state_mask,
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        cfg_scale: float = 1.0,
        action_mask_torch: Optional[Tensor] = None,
        is_hand: bool = True,
        statistics_path=None,
        rescale_t: float = 1.0,
        start_t: float = 1.0,
        ground_truth_action=None,
        return_dict: bool = False,
        num_samples: int = 1,
        sampler_type: str = "uniform",
        polynomial_power: Optional[float] = None,
        image_types=None,
        rtc=None,
        cfg_baseline: str = "all_masked",
        inference_seeds: Optional[list[int]] = None,
        **kwargs,
    ) -> dict[str, np.ndarray]:
        del use_ddim, statistics_path, ground_truth_action, return_dict
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        if cfg_scale > 1.0 and cfg_baseline == "visual_only" and self.vla.cfg_type != "attn_mask":
            raise ValueError("visual-only CFG requires cfg_type='attn_mask'")
        if is_hand:
            raise NotImplementedError("Hand action decoding is not implemented")
        if num_samples != 1:
            raise ValueError("DuoRT backend requires num_samples=1")
        if rtc is not None:
            raise ValueError("DuoRT backend does not support guided RTC dictionary sampling")
        if start_t is not None and start_t < 1.0:
            raise ValueError("DuoRT backend does not support partial-noise start_t < 1.0")
        if kwargs.get("sampling_trace") is not None:
            raise ValueError("DuoRT CUDA-Graph backend does not support per-step sampling_trace")

        if isinstance(image, np.ndarray):
            image = self.vla.preprocess_ndarray_image(image)
        batch_size = len(image)
        if batch_size < 1:
            raise ValueError("image batch must be non-empty")

        if image_types is None and getattr(self.vla.processor, "use_system_prompt", False):
            raise ValueError("Qwen system prompt requires explicit image_types during inference")
        if image_types is None:
            image_types = [self.vla._default_image_types(len(imgs)) for imgs in image]

        first_frame = self.vla.configs.get("first_frame") or {}
        for roles in image_types:
            validate_first_frame_views(roles, first_frame.get("enable", False))

        if action_mask_torch is None:
            raise ValueError("action_mask_torch must be provided for inference")
        t_win = int(self.vla.future_action_window_size + 1)
        in_ch = int(self.vla.act_head.in_channels)
        if action_mask_torch.dim() == 2:
            x_mask = action_mask_torch[:, None, :].expand(-1, t_win, -1)
        elif action_mask_torch.dim() == 3:
            if int(action_mask_torch.shape[1]) != t_win:
                raise ValueError(
                    f"action_mask_torch has T={action_mask_torch.shape[1]} != {t_win}"
                )
            x_mask = action_mask_torch
        else:
            raise ValueError(f"action_mask_torch must be 2-D or 3-D, got {tuple(action_mask_torch.shape)}")
        if tuple(x_mask.shape) != (batch_size, t_win, in_ch):
            raise ValueError(f"action_mask_torch expanded shape {tuple(x_mask.shape)} != ({batch_size}, {t_win}, {in_ch})")

        st_tensor = torch.as_tensor(current_state)
        stm_tensor = torch.as_tensor(current_state_mask, dtype=torch.bool)
        if st_tensor.ndim != 2 or int(st_tensor.shape[0]) != batch_size or stm_tensor.shape != st_tensor.shape:
            raise ValueError("current_state and current_state_mask must have matching [B, S] shape")
        state_width = int(st_tensor.shape[1])

        ff_offset_in = kwargs.get("first_frame_offset")
        if first_frame.get("enable") and first_frame.get("t") == "relative":
            if ff_offset_in is None:
                raise ValueError("first_frame.t=relative requires first_frame_offset")
        if ff_offset_in is not None:
            ff_offset_t = torch.as_tensor(ff_offset_in)
            if ff_offset_t.shape != (batch_size,) or ff_offset_t.dtype not in (torch.int32, torch.int64):
                raise ValueError("first_frame_offset must be an integer tensor with shape (B,)")
            if bool((ff_offset_t.detach().cpu() > 0).any()):
                raise ValueError("first_frame_offset must be nonpositive")
        else:
            ff_offset_t = None

        extra_tensors: dict[str, Tensor] = {}
        extra_shapes: dict[str, tuple[int, ...]] = {}
        for name, cfg in self.vla.extra_encoder_configs.items():
            if name not in kwargs or kwargs[name] is None:
                raise ValueError(f"Extra encoder '{name}' is enabled but key '{name}' was not provided")
            val_t = torch.as_tensor(kwargs[name])
            if int(val_t.shape[0]) != batch_size:
                raise ValueError(f"Extra encoder '{name}' batch size mismatch")
            extra_tensors[name] = val_t
            extra_shapes[name] = tuple(int(d) for d in val_t.shape)
            if cfg.get("concat_mask", False):
                m_key = name + "_mask"
                if m_key not in kwargs or kwargs[m_key] is None:
                    raise ValueError(f"Extra encoder '{name}' requires mask key '{m_key}'")
                m_t = torch.as_tensor(kwargs[m_key], dtype=torch.bool)
                if m_t.shape != val_t.shape:
                    raise ValueError(f"Extra encoder '{name}' mask shape mismatch")
                extra_tensors[m_key] = m_t
                extra_shapes[m_key] = tuple(int(d) for d in m_t.shape)
            v_key = name + "_valid"
            if kwargs.get(v_key) is not None:
                v_t = torch.as_tensor(kwargs[v_key], dtype=torch.bool)
                extra_tensors[v_key] = v_t
                extra_shapes[v_key] = tuple(int(d) for d in v_t.shape)

        if inference_seeds is None:
            noise = torch.randn(batch_size, t_win, in_ch, device=self.device, dtype=torch.float32)
        else:
            if len(inference_seeds) != batch_size or any(
                type(s) is not int or not 0 <= s < 2**63 for s in inference_seeds
            ):
                raise ValueError("inference_seeds must contain one uint63 seed per sample")
            noise = torch.stack(
                [
                    torch.randn(
                        t_win,
                        in_ch,
                        device=self.device,
                        dtype=torch.float32,
                        generator=torch.Generator(device=self.device).manual_seed(seed),
                    )
                    for seed in inference_seeds
                ]
            )

        using_cfg = bool(cfg_scale > 1.0 and cfg_baseline != "none")

        with torch.autocast("cuda", enabled=False):
            with self._lock:
                instr_key = tuple(str(t) for t in instruction)
                now_mono = time.monotonic()
                if (
                    self.mode == "async"
                    and self._engine is not None
                    and (
                        (self._last_instruction is not None and instr_key != self._last_instruction)
                        or (self._last_infer_mono is not None and (now_mono - self._last_infer_mono) > 1.0)
                    )
                ):
                    self._engine.reset()
                    self._parity = 0
                self._last_instruction = instr_key
                self._last_infer_mono = now_mono

                wait_slow = self.mode == "sync"
                has_slow = (
                    False
                    if self._engine is None
                    else bool(self._engine.scheduler.stream_has_slow(0))
                )
                need_slow_push = (self._engine is None) or wait_slow or (not has_slow) or self._engine.should_refresh_slow(0)

                tokenize_results: Optional[dict[str, Any]] = None
                if need_slow_push:
                    raw_tok = self.vla.batch_tokenize_text_image(
                        instruction, image, img_types_list=image_types
                    )
                    if not isinstance(raw_tok, dict):
                        raise TypeError("Qwen35VLEncoder batch_tokenize_text_image must return a dict")
                    tokenize_results = raw_tok

                self._ensure_calibrated(
                    tokenize_results,
                    batch_size=batch_size,
                    state_width=state_width,
                    extra_shapes=extra_shapes,
                    sample_step=int(num_ddim_steps),
                    sampler_type=str(sampler_type),
                    rescale_t=float(rescale_t),
                    polynomial_power=polynomial_power,
                    using_cfg=using_cfg,
                    cfg_baseline=str(cfg_baseline),
                )

                assert self._engine is not None and self._fast_module is not None and self._slow_module is not None

                if cfg_scale > 1.0 and cfg_baseline == "visual_only" and tokenize_results is not None:
                    img_ids = torch.tensor([int(k) for k in IMAGE_FEATURE_TYPES], dtype=torch.long)
                    t_ids = tokenize_results["type_ids"].detach().cpu().long()
                    a_msk = tokenize_results["attention_mask"].detach().cpu().bool()
                    if not bool((torch.isin(t_ids, img_ids) & a_msk).any(dim=1).all()):
                        raise ValueError(
                            "visual-only CFG requires a valid image token in every sample"
                        )

                slot = self._parity
                self._parity ^= 1

                fm = self._fast_module
                fm._buf_current_state[slot].copy_(
                    st_tensor.to(device=self.device, dtype=fm.model_dtype), non_blocking=True
                )
                fm._buf_current_state_mask[slot].copy_(
                    stm_tensor.to(device=self.device, dtype=torch.bool), non_blocking=True
                )
                drop_in = kwargs.get("drop_state")
                if drop_in is not None:
                    drop_t = torch.as_tensor(drop_in, dtype=torch.bool)
                    if drop_t.shape != (batch_size,):
                        raise ValueError("drop_state must have shape (B,)")
                    fm._buf_drop_state[slot].copy_(drop_t.to(device=self.device), non_blocking=True)
                    fm._buf_has_drop_state[slot].fill_(True)
                else:
                    fm._buf_drop_state[slot].zero_()
                    fm._buf_has_drop_state[slot].fill_(False)

                fm._buf_action_mask[slot].copy_(
                    x_mask.to(device=self.device, dtype=torch.bool), non_blocking=True
                )
                fm._buf_noise[slot].copy_(noise, non_blocking=True)
                fm._buf_cfg_scale[slot].fill_(float(cfg_scale))
                if ff_offset_t is not None:
                    fm._buf_first_frame_offset[slot].copy_(
                        ff_offset_t.to(device=self.device, dtype=torch.long), non_blocking=True
                    )
                else:
                    fm._buf_first_frame_offset[slot].zero_()

                for key, val_t in extra_tensors.items():
                    buf = getattr(fm, f"_buf_extra_{key}")
                    buf[slot].copy_(
                        val_t.to(device=self.device, dtype=buf.dtype), non_blocking=True
                    )

                slow_obs: Optional[Tensor] = None
                if need_slow_push:
                    assert tokenize_results is not None
                    payload = self._slow_module.prepare_prompt_payload(tokenize_results)
                    self._engine.set_prompt(payload, stream_id=0)
                    slow_obs = tokenize_results["pixel_values"].to(
                        device=self.device, dtype=torch.bfloat16
                    )

                torch.cuda.current_stream(self.device).synchronize()
                fast_obs = torch.tensor([float(slot), 0.0], dtype=torch.bfloat16, device=self.device)
                self._engine.infer_chunk(
                    slow_obs=slow_obs,
                    fast_obs=fast_obs,
                    stream_id=0,
                    wait_slow=wait_slow,
                    cpu=False,
                )
                samples_np = fm._buf_out_fp32[slot].detach().cpu().numpy()

        return {
            "action": samples_np.copy(),
            "sampler_action_chunk": samples_np,
        }


__all__ = ["DUORT_BACKENDS", "DUORT_MODES", "DuoRTCogACTRunner"]
