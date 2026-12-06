"""Unit and GPU numerical-equivalence tests for the optional DuoRT inference backend."""

from __future__ import annotations

import copy
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.inference import serve as inference
from cogact.inference.duort_backend import (
    DuoRTCogACTRunner,
    _clone_module_sharing_tensors,
    _pack_cond_stream,
    _require_duort,
    _unpack_cond_stream,
)
from cogact.inference.service import CogACTService
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.models.vl_encoder.qwen35vl import Qwen35VLEncoder
from cogact.models.vla.inference import CogACT2


def _has_cuda_and_duort() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from duort import channel

        channel._load_ext()
        return True
    except Exception:
        return False


class _SyntheticQwenProcessor:
    def __init__(self, *, use_system_prompt: bool, image_token_id: int = 151, pad_id: int = 0):
        self.use_system_prompt = use_system_prompt
        self.image_token_id = image_token_id
        self.pad_id = pad_id
        self.merge_size = 2

    def batch_tokenize_text_and_images(self, langs, imgs, image_types_list=None):
        batch = len(langs)
        n_views = len(imgs[0])
        # Each synthetic image is 1x4x4 raw patches -> 2x2 = 4 merged tokens.
        merged_per_view = 4
        patch_dim = 3 * 2 * 16 * 16
        raw_per_view = 16
        rows_ids = []
        rows_mask = []
        rows_types = []
        rows_patch = []
        n_sys = []
        grids = []
        px_chunks = []

        for b in range(batch):
            text_seed = sum(ord(ch) for ch in langs[b]) + b
            gen = torch.Generator().manual_seed(text_seed)
            sys_ids = [10, 11, 12] if self.use_system_prompt else []
            seq_ids = list(sys_ids)
            seq_types = [int(FeatureType.TEXT)] * len(sys_ids)
            seq_patch = [[-1, -1]] * len(sys_ids)

            roles = image_types_list[b]
            for v_idx in range(n_views):
                role = int(roles[v_idx])
                seq_ids.extend([20, self.image_token_id, self.image_token_id, self.image_token_id, self.image_token_id, 21])
                seq_types.extend([int(FeatureType.TEXT), role, role, role, role, int(FeatureType.TEXT)])
                seq_patch.extend([[-1, -1], [0, 0], [0, 1], [1, 0], [1, 1], [-1, -1]])
                grids.append([1, 4, 4])
                img_arr = np.asarray(imgs[b][v_idx], dtype=np.float32).mean() / 255.0
                px_chunks.append(torch.randn(raw_per_view, patch_dim, generator=gen) * 0.2 + img_arr)

            # Vary valid text suffix length across samples to exercise padding & system-token stripping.
            extra_tail = 34 if "long tail truncation check" in langs[b] else 0
            tail_len = 3 + (len(langs[b]) % 3) + extra_tail
            seq_ids.extend([30 + i for i in range(tail_len)])
            seq_types.extend([int(FeatureType.TEXT)] * tail_len)
            seq_patch.extend([[-1, -1]] * tail_len)

            rows_ids.append(torch.tensor(seq_ids, dtype=torch.long))
            rows_mask.append(torch.ones(len(seq_ids), dtype=torch.long))
            rows_types.append(torch.tensor(seq_types, dtype=torch.long))
            rows_patch.append(torch.tensor(seq_patch, dtype=torch.long))
            if self.use_system_prompt:
                n_sys.append(len(sys_ids))

        max_t = max(r.numel() for r in rows_ids)
        padded_ids = torch.stack(
            [torch.nn.functional.pad(r, (0, max_t - r.numel()), value=self.pad_id) for r in rows_ids]
        )
        padded_mask = torch.stack(
            [torch.nn.functional.pad(r, (0, max_t - r.numel()), value=0) for r in rows_mask]
        )
        padded_types = torch.stack(
            [torch.nn.functional.pad(r, (0, max_t - r.numel()), value=int(FeatureType.OTHER)) for r in rows_types]
        )
        padded_patch = torch.stack(
            [torch.nn.functional.pad(r, (0, 0, 0, max_t - r.shape[0]), value=-1) for r in rows_patch]
        )
        out = {
            "input_ids": padded_ids,
            "attention_mask": padded_mask,
            "type_ids": padded_types,
            "patch_ij": padded_patch,
            "pixel_values": torch.cat(px_chunks, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }
        if self.use_system_prompt:
            out["n_system_tokens"] = torch.tensor(n_sys, dtype=torch.long)
        return out


def _build_synthetic_cogact2(
    device: torch.device,
    *,
    use_system_prompt: bool = True,
    first_frame_relative: bool = False,
) -> CogACT2:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    torch.manual_seed(17)
    qwen_cfg = Qwen3_5Config(
        vision_config={
            "model_type": "qwen3_5_vision",
            "depth": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 4,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 64,
        },
        text_config={
            "model_type": "qwen3_5_text",
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_conv_kernel_dim": 4,
            "pad_token_id": 0,
            "rope_parameters": {"rope_type": "default", "mrope_section": [6, 5, 5]},
        },
        image_token_id=151,
        video_token_id=152,
        vision_start_token_id=153,
        vision_end_token_id=154,
    )
    qwen_cfg._attn_implementation = "sdpa"
    qwen_cfg.text_config._attn_implementation = "sdpa"
    qwen_cfg.vision_config._attn_implementation = "sdpa"
    hf_model = Qwen3_5ForConditionalGeneration(qwen_cfg).eval()
    processor = _SyntheticQwenProcessor(use_system_prompt=use_system_prompt)

    def _fake_encoder_init(self, model_name_or_path, configs, **kwargs):
        nn.Module.__init__(self)
        self.model_name_or_path = model_name_or_path
        self.configs = configs
        self.kwargs = kwargs
        self.use_lora = False
        self.rope_on_cpu = True
        self.pack_vlm_tokens = False
        self.model_type = "qwen3_5"
        self.backbone = copy.deepcopy(hf_model)
        self.processor = processor
        self.print_flag = False

    state_dim = StateFeature.ALL_FEATURES[1]
    model_cfg = {
        "action_chunk_size": 4,
        "rotation_type": "6d",
        "vl_encoders": [
            {
                "name": "Qwen35VLEncoder",
                "model_name_or_path": "synthetic/qwen3_5",
                "use_system_prompt": use_system_prompt,
            }
        ],
        "state_encoder": {
            "state_mask_prob": 0.0,
            "use_state_in_llm": False,
            "use_state_in_act_head": True,
        },
        "extra_encoders": {
            "fov": {"enabled": True, "dim": 4, "num_tokens": 1, "concat_mask": False},
            "history_state": {
                "enabled": True,
                "dim": state_dim,
                "num_tokens": 1,
                "concat_mask": True,
            },
        },
        "first_frame": (
            {"enable": True, "mode": "prepend", "t": "relative"}
            if first_frame_relative
            else {"enable": False}
        ),
        "act_head": {
            "type": "flow_matching",
            "action_feature_length": 48,
            "use_attn_mask": True,
            "cfg_type": "attn_mask",
            "state_fov_injection": "adaln",
            "position_embedding": {
                "pe_type": "hwt_rope",
                "rope": {"base": 10000.0, "action_start": 64, "history_t_minus_one": True},
            },
            "flow_matching_config": {
                "class_dropout_prob": 0.1,
                "loss_config": {"loss_calculator_type": "SimpleLossCalculator"},
                "net": {
                    "model_type": "DiT-T",
                    "mlp_ratio": 2.0,
                    "attn_backend": "sdpa",
                    "qk_norm": True,
                    "input_x_norm": True,
                    "input_z_norm": True,
                    "time_injection": "adaln",
                    "residual_init": "scaled",
                },
            },
        },
    }
    with patch.object(Qwen35VLEncoder, "__init__", _fake_encoder_init):
        vla = CogACT2(model_cfg).float().to(device).eval()

    with torch.no_grad():
        nn.init.normal_(vla.act_head.net.final_layer.linear.weight, std=0.05)
        nn.init.normal_(vla.act_head.net.cond_proj_blocks[-1].weight, std=0.05)
    return vla


class DuoRTBackendContractTests(unittest.TestCase):
    def test_pack_and_unpack_cond_stream_roundtrip(self):
        torch.manual_seed(5)
        feats = torch.randn(2, 10, 12, dtype=torch.bfloat16)
        mask = torch.tensor([[True] * 7 + [False] * 3, [True] * 10], dtype=torch.bool)
        types = torch.tensor(
            [[int(FeatureType.IMAGE_HEAD)] * 4 + [int(FeatureType.TEXT)] * 3 + [-1] * 3] * 2,
            dtype=torch.long,
        )
        patch_ij = torch.full((2, 10, 2), -1, dtype=torch.long)
        patch_ij[:, :4, 0] = torch.tensor([0, 0, 1, 1])
        patch_ij[:, :4, 1] = torch.tensor([0, 1, 0, 1])

        packed = _pack_cond_stream(feats, mask, types, patch_ij, channel_dim=16)
        self.assertEqual(packed.shape, (1, 20, 16))
        self.assertEqual(packed.dtype, torch.bfloat16)
        u_f, u_m, u_t, u_p = _unpack_cond_stream(
            packed, batch_size=2, vlm_cond_len=10, hidden_dim=12
        )
        self.assertTrue(torch.equal(u_f, feats))
        self.assertTrue(torch.equal(u_m, mask))
        self.assertTrue(torch.equal(u_t, types))
        self.assertTrue(torch.equal(u_p, patch_ij))

    def test_clone_module_preserves_caller_parameters_and_forward(self):
        src = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        cloned = _clone_module_sharing_tensors(src, bf16_autocast_linears=True)
        self.assertEqual(src[0].weight.dtype, torch.float32)
        self.assertEqual(cloned[0].weight.dtype, torch.bfloat16)
        self.assertEqual(src[1].weight.data_ptr(), cloned[1].weight.data_ptr())
        cloned[0].forward = lambda x: torch.zeros_like(x)
        x = torch.ones(2, 8)
        self.assertFalse(torch.allclose(src(x), torch.zeros_like(x)))

    def test_invalid_backend_and_precision_combinations_fail_fast(self):
        for bad_kwargs in (
            {"backend": "unknown"},
            {"backend": "duort", "duort_mode": "invalid"},
            {"backend": "duort", "duort_max_seq_len": 0},
            {"backend": "duort", "fp32": True},
            {"backend": "duort", "inference_preset": "fp32_trim"},
            {"backend": "duort", "attn_backend": "fa4"},
            {"backend": "duort", "attn_backend": "eager"},
            {"backend": "duort", "attn_backend": "auto"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                CogACTService(saved_model_path="/not-a-checkpoint", **bad_kwargs)

        with patch.object(CogACTService, "load_action_feature_config"), patch(
            "cogact.inference.service.load", side_effect=RuntimeError("stop-after-load")
        ) as mocked_load, patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "stop-after-load"):
                CogACTService(saved_model_path="/synthetic", backend="duort", attn_backend=None)
            self.assertEqual(mocked_load.call_args.kwargs["attn_backend"], "sdpa")

    def test_cli_serving_options_and_reset_endpoint(self):
        parser = inference.server_parser("test")
        args = parser.parse_args(
            ["--checkpoint", "unused", "--backend", "duort", "--duort-mode", "async", "--duort-max-seq-len", "512"]
        )
        model_opts, _ = inference.serving_options(args, {"attn_backend": "sdpa"})
        self.assertEqual(
            model_opts,
            {"attn_backend": "sdpa", "backend": "duort", "duort_mode": "async", "duort_max_seq_len": 512},
        )

        bad_mode = parser.parse_args(["--checkpoint", "unused", "--duort-mode", "async"])
        with self.assertRaisesRegex(ValueError, "require --backend duort"):
            inference.serving_options(bad_mode, {})

        bad_batch = parser.parse_args(["--checkpoint", "unused", "--backend", "duort", "--max-batch-size", "2"])
        with self.assertRaisesRegex(ValueError, "--max-batch-size 1"):
            inference.serving_options(bad_batch, {})

        svc = Mock()
        stateless_app = inference.create_app(svc, {"cfg_scale": 1.0, "cfg_baseline": "none"}, ("IMAGE_HEAD",))
        stateless_app.testing = True
        self.assertEqual(stateless_app.test_client().post("/reset").status_code, 404)

        async_app = inference.create_app(
            svc, {"cfg_scale": 1.0, "cfg_baseline": "none", "duort_mode": "async"}, ("IMAGE_HEAD",)
        )
        async_app.testing = True
        resp = async_app.test_client().post("/reset")
        self.assertEqual(resp.status_code, 200)
        svc.reset.assert_called_once()

        with patch.dict(sys.modules, {"duort": None}):
            with self.assertRaisesRegex(ImportError, "pip install --no-deps --no-binary duort"):
                _require_duort()


@unittest.skipUnless(_has_cuda_and_duort(), "Requires CUDA GPU and compiled duort")
class DuoRTGpuEquivalenceTests(unittest.TestCase):
    def _sample_inputs(
        self,
        device: torch.device,
        *,
        batch_size: int = 1,
        include_initial_head: bool = False,
        seed_base: int = 100,
    ):
        state_dim = StateFeature.ALL_FEATURES[1]
        act_dim = ActionFeature.ALL_FEATURES[1]
        roles = (
            [FeatureType.IMAGE_INITIAL_HEAD, FeatureType.IMAGE_HISTORY_HEAD, FeatureType.IMAGE_HEAD]
            if include_initial_head
            else [FeatureType.IMAGE_HISTORY_HEAD, FeatureType.IMAGE_HEAD, FeatureType.IMAGE_RIGHT]
        )
        images = [
            [Image.new("RGB", (32, 32), (20 * (b + 1) + 5 * v, 40, 80)) for v in range(len(roles))]
            for b in range(batch_size)
        ]
        instructions = [f"pick up object {b}" for b in range(batch_size)]
        rng = np.random.default_rng(7)
        cur_state = rng.standard_normal((batch_size, state_dim)).astype(np.float32) * 0.2
        cur_mask = np.zeros((batch_size, state_dim), dtype=bool)
        cur_mask[:, :9] = True
        cur_state *= cur_mask
        hist_state = torch.from_numpy(
            rng.standard_normal((batch_size, 1, state_dim)).astype(np.float32) * 0.2
        ).to(device)
        hist_mask = torch.zeros((batch_size, 1, state_dim), dtype=torch.bool, device=device)
        hist_mask[:, :, :9] = True
        fov = torch.full((batch_size, 1, 4), 0.35, dtype=torch.float32, device=device)
        act_mask = torch.zeros((batch_size, act_dim), dtype=torch.bool, device=device)
        act_mask[:, :10] = True
        return {
            "image": images,
            "instruction": instructions,
            "current_state": cur_state,
            "current_state_mask": cur_mask,
            "image_types": [list(roles) for _ in range(batch_size)],
            "action_mask_torch": act_mask,
            "is_hand": False,
            "fov": fov,
            "history_state": hist_state,
            "history_state_mask": hist_mask,
            "inference_seeds": [seed_base + b for b in range(batch_size)],
        }

    def test_sync_numerical_equivalence_cfg_and_relative_first_frame(self):
        device = torch.device("cuda:0")
        vla = _build_synthetic_cogact2(device, use_system_prompt=True, first_frame_relative=True)
        inputs = self._sample_inputs(device, batch_size=2, include_initial_head=True, seed_base=500)

        with torch.inference_mode(), torch.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=False):
            ref_0 = vla.predict_action_batch(
                **inputs,
                cfg_scale=1.5,
                cfg_baseline="visual_only",
                num_ddim_steps=4,
                first_frame_offset=torch.tensor([0, -25], dtype=torch.long, device=device),
            )["action"]
            ref_later = vla.predict_action_batch(
                **inputs,
                cfg_scale=1.5,
                cfg_baseline="visual_only",
                num_ddim_steps=4,
                first_frame_offset=torch.tensor([-10, -75], dtype=torch.long, device=device),
            )["action"]

        runner = DuoRTCogACTRunner(
            vla, auto_cast_bf16=True, use_bf16=False, mode="sync", max_seq_len=64
        )
        try:
            out_0 = runner.predict_action_batch(
                **inputs,
                cfg_scale=1.5,
                cfg_baseline="visual_only",
                num_ddim_steps=4,
                first_frame_offset=torch.tensor([0, -25], dtype=torch.long),
            )["action"]
            out_later = runner.predict_action_batch(
                **inputs,
                cfg_scale=1.5,
                cfg_baseline="visual_only",
                num_ddim_steps=4,
                first_frame_offset=torch.tensor([-10, -75], dtype=torch.long),
            )["action"]
            cos_0 = float(
                np.dot(out_0.ravel(), ref_0.ravel())
                / (np.linalg.norm(out_0.ravel()) * np.linalg.norm(ref_0.ravel()))
            )
            cos_later = float(
                np.dot(out_later.ravel(), ref_later.ravel())
                / (np.linalg.norm(out_later.ravel()) * np.linalg.norm(ref_later.ravel()))
            )
            self.assertGreater(cos_0, 0.9995)
            self.assertGreater(cos_later, 0.9995)
            np.testing.assert_allclose(out_0, ref_0, atol=1.5e-2, rtol=1.5e-2)
            np.testing.assert_allclose(out_later, ref_later, atol=1.5e-2, rtol=1.5e-2)
        finally:
            runner.close()

    def test_async_reset_outside_inference_mode_and_max_seq_len_guard(self):
        device = torch.device("cuda:0")
        vla = _build_synthetic_cogact2(device, use_system_prompt=False, first_frame_relative=False)
        in_ep1 = self._sample_inputs(device, batch_size=1, include_initial_head=False, seed_base=42)
        in_ep2 = self._sample_inputs(device, batch_size=1, include_initial_head=False, seed_base=42)
        in_ep2["image"] = [[Image.new("RGB", (32, 32), (250, 10, 10)) for _ in range(3)]]
        in_ep2["instruction"] = ["place the red block inside the drawer"]

        with torch.inference_mode(), torch.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=False):
            expected_ep2 = vla.predict_action_batch(
                **in_ep2, cfg_scale=1.0, cfg_baseline="none", num_ddim_steps=4
            )["action"]

        runner = DuoRTCogACTRunner(
            vla,
            auto_cast_bf16=True,
            use_bf16=False,
            mode="async",
            max_seq_len=64,
            slow_rate_hz=0.5,
        )
        try:
            out_ep1 = runner.predict_action_batch(
                **in_ep1, cfg_scale=1.0, cfg_baseline="none", num_ddim_steps=4
            )["action"]
            self.assertFalse(torch.is_inference_mode_enabled())
            runner.reset()
            actual_ep2 = runner.predict_action_batch(
                **in_ep2, cfg_scale=1.0, cfg_baseline="none", num_ddim_steps=4
            )["action"]
            np.testing.assert_allclose(actual_ep2, expected_ep2, atol=1.5e-2, rtol=1.5e-2)
            self.assertFalse(np.allclose(actual_ep2, out_ep1, atol=1e-3))
        finally:
            runner.close()

        tiny_runner = DuoRTCogACTRunner(
            vla, auto_cast_bf16=True, use_bf16=False, mode="sync", max_seq_len=8
        )
        try:
            with self.assertRaisesRegex(ValueError, "exceeds duort_max_seq_len"):
                tiny_runner.predict_action_batch(
                    **in_ep1, cfg_scale=1.0, cfg_baseline="none", num_ddim_steps=4
                )
        finally:
            tiny_runner.close()

        # Verify non-first-frame prompts exceeding action_feature_length=48 truncate cleanly like eager CogACT2.
        vla_sys = _build_synthetic_cogact2(device, use_system_prompt=True, first_frame_relative=False)
        in_long = self._sample_inputs(device, batch_size=1, include_initial_head=False, seed_base=99)
        in_long["instruction"] = ["long tail truncation check"]
        with torch.inference_mode(), torch.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=False):
            ref_long = vla_sys.predict_action_batch(
                **in_long, cfg_scale=1.5, cfg_baseline="visual_only", num_ddim_steps=4
            )["action"]
        trunc_runner = DuoRTCogACTRunner(
            vla_sys, auto_cast_bf16=True, use_bf16=False, mode="sync", max_seq_len=64
        )
        try:
            out_long = trunc_runner.predict_action_batch(
                **in_long, cfg_scale=1.5, cfg_baseline="visual_only", num_ddim_steps=4
            )["action"]
            np.testing.assert_allclose(out_long, ref_long, atol=1.5e-2, rtol=1.5e-2)
        finally:
            trunc_runner.close()


if __name__ == "__main__":
    unittest.main()
