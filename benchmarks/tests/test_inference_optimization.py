"""Protect condition positions and seeded sampling when enabling inference presets."""
import unittest

import torch

from cogact.inference import resolve_inference_preset
from cogact.inference.service import CogACTService
from cogact.models.loss import SimpleLossCalculator
from cogact.models.policy_head.build import NET_MODELS
from cogact.models.policy_head.diffusion import hwt_rope
from cogact.models.policy_head.diffusion.models import DiT
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.models.policy_head.inference import FlowModel, build_inference_net, trim_condition_suffix
from cogact.models.vla.inference import CogACT2


class InferenceOptimizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.features = torch.randn(2, 8, 8)
        self.mask = torch.tensor([[1, 0, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
        self.ids = torch.full((2, 8), -1, dtype=torch.long)
        self.ids[:, 0] = FeatureType.IMAGE_HEAD
        self.patches = torch.full((2, 8, 2), -1, dtype=torch.long)
        self.patches[:, 0] = 0
        self.visual = torch.zeros_like(self.mask)
        self.visual[:, 0] = True

    def trim(self, mask=None):
        return trim_condition_suffix(self.features, self.mask if mask is None else mask,
                                     self.ids, self.patches, self.visual)

    def test_preserves_interior_holes_and_action_rope_positions(self):
        features, mask, ids, patches, visual = self.trim()
        self.assertEqual(features.shape, (2, 6, 8))
        self.assertFalse(mask[0, 1])
        for old, new in zip((self.features, self.mask, self.ids, self.patches, self.visual),
                            (features, mask, ids, patches, visual)):
            self.assertTrue(torch.equal(old[:, :6], new))
        def positions(types, ij):
            return hwt_rope.build_rope_pos_id_3d(
                torch.cat([types, types.new_full((2, 3), hwt_rope.ACTION_TYPE_ID)], dim=1),
                torch.cat([ij, ij.new_full((2, 3, 2), -1)], dim=1), 32,
            )
        before, after = positions(self.ids, self.patches), positions(ids, patches)
        self.assertTrue(torch.equal(torch.cat([before[:, :6], before[:, -3:]], dim=1), after))

    def test_empty_and_unpadded_conditions_are_preserved(self):
        for mask in (torch.zeros_like(self.mask), torch.ones_like(self.mask)):
            actual = self.trim(mask)
            self.assertTrue(torch.equal(actual[0], self.features))
            self.assertTrue(torch.equal(actual[1], mask))
        with self.assertRaisesRegex(ValueError, "mask matching"):
            trim_condition_suffix(self.features, None, self.ids, self.patches, self.visual)
        with self.assertRaisesRegex(ValueError, "metadata"):
            trim_condition_suffix(self.features, self.mask, self.ids[:, :2], self.patches, self.visual)

    def test_unsupported_dit_layouts_are_rejected(self):
        for option in ({"time_injection": "add_to_z"}, {"adaln_style": "per_block_mlp"},
                       {"residual_init": "legacy"}, {"loop_repeats": 2}):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, next(iter(option))):
                build_inference_net(option, first_frame={"enable": False}, cfg_type="attn_mask", class_dropout_prob=0)

    def test_first_frame_backbones_match_shared_checkpoint_layouts(self):
        options = dict(token_size=8, action_dim=4, future_action_window_size=2, cfg_type="attn_mask",
                       class_dropout_prob=0.1, attn_backend="sdpa",
                       pe_config={"pe_type": "hwt_rope", "rope": {"base": 10000., "action_start": 32}})
        with torch.device("meta"):
            for name in NET_MODELS:
                with self.subTest(model_type=name):
                    shared = build_inference_net({"model_type": name}, first_frame={"enable": False}, **options)
                    anchored = build_inference_net({"model_type": name}, first_frame={"enable": True, "t": -2}, **options)
                    self.assertIs(type(shared), DiT)
                    self.assertIs(type(anchored), DiT)
                    self.assertEqual(anchored.first_frame_t, -2)
                    self.assertEqual(anchored.num_heads, shared.num_heads)
                    self.assertEqual({k: v.shape for k, v in anchored.state_dict().items()},
                                     {k: v.shape for k, v in shared.state_dict().items()})

    def make_flow(self, *, loss_config=None, first_frame=False):
        options = dict(action_dim=4, hidden_size=64, depth=1, num_heads=2, token_size=8,
                       future_action_window_size=2, action_feature_length=8, class_dropout_prob=0,
                       attn_backend='sdpa', qk_norm=True,
                       pe_config={'pe_type':'hwt_rope','rope':{'base':10000.,'action_start':32}})
        net = DiT(first_frame_t="relative" if first_frame else None, **options)
        # Nonzero gates/projection make the test exercise attention and conditions.
        with torch.no_grad():
            net.blocks[0].mod_bias.normal_(std=.2)
            net.final_layer.linear.weight.normal_(std=.1)
        if loss_config is None:
            loss_config = {'loss_calculator_type': 'SimpleLossCalculator'}
        return FlowModel(net, in_channels=4, future_action_window_size=2,
                         loss_config=loss_config, cfg_type='attn_mask').eval()

    @torch.inference_mode()
    def sample(self, flow, *, cfg_scale=1.5, cfg_baseline='visual_only', **kwargs):
        action_mask = torch.ones(2, 3, 4, dtype=torch.bool)
        action_mask[:, 0, 1] = False
        return flow.sample(self.features, chunk_size=3, action_mask=action_mask, sample_step=2,
                           cfg_scale=cfg_scale, cfg_baseline=cfg_baseline, attn_mask=self.mask,
                           type_ids=self.ids, patch_ij=self.patches,
                           visual_token_mask=self.visual, inference_seeds=[11, 22], **kwargs)

    def test_first_frame_offsets_survive_trimming_and_cfg_batch_duplication(self):
        reference = self.make_flow()
        anchored = self.make_flow(first_frame=True)
        anchored.load_state_dict(reference.state_dict(), strict=True)
        self.ids[:, 0] = FeatureType.IMAGE_INITIAL_HEAD
        reference.enable_condition_trimming()
        anchored.enable_condition_trimming()
        expected = self.sample(reference)
        at_start = self.sample(anchored, first_frame_offset=torch.tensor([0, 0]))
        torch.testing.assert_close(at_start, expected, atol=0, rtol=0)
        later = self.sample(anchored, first_frame_offset=torch.tensor([0, -51]))
        torch.testing.assert_close(later[0], expected[0], atol=0, rtol=0)
        self.assertFalse(torch.equal(later[1], expected[1]))

    def test_shared_loss_config_strict_load_and_sampling(self):
        reference = self.make_flow()
        config = {
            'loss_calculator_type': 'SimpleLossCalculator',
            'trans_weight': 10.0,
            'huber_clamp_losses': [{'name': 'point_xyz', 'threshold': 0.04},
                                   {'name': 'cam_robot_trans', 'threshold': 0.02}],
        }
        flow = self.make_flow(loss_config=config)
        self.assertIsInstance(flow.loss_calculator, SimpleLossCalculator)
        self.assertEqual(flow.loss_calculator.trans_weight, 10.0)
        self.assertEqual(flow.loss_calculator.huber_clamp_losses, config['huber_clamp_losses'])
        flow.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(self.sample(flow), self.sample(reference), atol=0, rtol=0)

    def test_unsupported_checkpoint_loss_is_rejected_by_shared_factory(self):
        with self.assertRaisesRegex(AssertionError, "Unknown loss_calculator_type='KeypointLossCalculator'"):
            self.make_flow(loss_config={'loss_calculator_type': 'KeypointLossCalculator'})

    def test_unknown_huber_clamp_name_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "unknown huber_clamp_losses name='unknown'"):
            self.make_flow(loss_config={
                'loss_calculator_type': 'SimpleLossCalculator',
                'huber_clamp_losses': [{'name': 'unknown', 'threshold': 0.02}],
            })

    def test_flow_loss_reports_training_entrypoint_before_sampling(self):
        flow = self.make_flow().train()
        actions = torch.zeros(2, 3, 4)
        action_mask = torch.ones_like(actions, dtype=torch.bool)
        rng_state = torch.get_rng_state()
        with self.assertRaisesRegex(NotImplementedError, 'cogact/models/policy_head/flow_policy'):
            flow.loss(actions, self.features, action_mask, return_all_hidden_states=True,
                      global_step=0, attn_mask=self.mask)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_none_baseline_matches_unguided_dit_sampling(self):
        flow = self.make_flow()
        expected = self.sample(flow, cfg_scale=1.0)
        actual = self.sample(flow, cfg_scale=1.5, cfg_baseline='none')
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_seeded_cfg_sampling_preserves_rows_and_checkpoint_state(self):
        flow = self.make_flow()
        lengths = []
        flow.net.z_embedder.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
        state = {k:v.clone() for k,v in flow.state_dict().items()}
        reference = self.sample(flow)
        self.assertEqual(set(lengths), {8})
        lengths.clear()
        flow.enable_condition_trimming()
        actual = self.sample(flow)
        self.assertEqual(set(lengths), {6})
        self.assertEqual(actual.shape, (2, 3, 4))
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
        self.assertEqual(state.keys(), flow.state_dict().keys())
        self.assertTrue(all(torch.equal(v, flow.state_dict()[k]) for k,v in state.items()))

    def test_unsupported_positional_encoding_backend_and_training_are_rejected(self):
        flow = self.make_flow()
        flow.net.pe_config["pe_type"] = "learnable"
        with self.assertRaisesRegex(ValueError, "hwt_rope"):
            flow.enable_condition_trimming()
        flow.net.pe_config["pe_type"] = "hwt_rope"
        flow.net.attn_backend = "fa4"
        with self.assertRaisesRegex(ValueError, "SDPA"):
            flow.enable_condition_trimming()
        flow.net.attn_backend = "sdpa"
        flow.train()
        with self.assertRaisesRegex(ValueError, 'eval-mode'):
            flow.enable_condition_trimming()

    def test_bad_preset_or_weight_backend_combinations_fail_before_loading(self):
        for options in ({'inference_preset':'typo'},
                        {'fp32':True, 'use_bf16':True},
                        {'inference_preset':'fp32_trim','use_bf16':True},
                        {'inference_preset':'bf16_trim','attn_backend':'fa4'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CogACTService(saved_model_path='/not-a-checkpoint', **options)

    def test_vla_rejects_unsupported_checkpoint_layouts_before_loading(self):
        for pe, options, field in (
            ("prope", {}, "pe_type"), ("hwt_rope+raype", {}, "pe_type"),
            ("hwt_rope", {"vlm_feature_layer": [-2, -1]}, "vlm_feature_layer"),
            ("hwt_rope", {"learnable_token_count": 1}, "learnable_token_count"),
            ("hwt_rope", {"action_repeat_factor": 2}, "action_repeat_factor"),
            ("hwt_rope", {"extra_encoders": {"history_action": {"enabled": True}}}, "history_action"),
            ("hwt_rope", {"state_encoder": {"use_state_in_act_head": False}}, "use_state_in_act_head"),
        ):
            model = {"state_encoder": {}, "act_head": {"position_embedding": {"pe_type": pe}}, **options}
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, field):
                CogACT2(model)

    def test_precision_switch_preserves_the_selected_padding_mode(self):
        for preset, switches, expected in (
            ("none", {}, "none"),
            ("none", {"fp32": True}, "fp32"),
            ("none", {"trim_condition_padding": True}, "bf16_trim"),
            ("none", {"fp32": True, "trim_condition_padding": True}, "fp32_trim"),
            ("bf16_trim", {"fp32": True}, "fp32_trim"),
            ("fp32", {"trim_condition_padding": True}, "fp32_trim"),
            ("none", {"auto_cast_bf16": False, "trim_condition_padding": True}, "fp32_trim"),
        ):
            with self.subTest(preset=preset, switches=switches):
                self.assertEqual(resolve_inference_preset(preset, **switches), expected)


if __name__ == '__main__':
    unittest.main()
