"""Protect condition positions and seeded sampling when enabling inference presets."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from benchmarks.inference import resolve_inference_preset
from benchmarks.inference.cogact.inference.model_inference_batch import CogACTService
from benchmarks.inference.cogact.models.policy_head.diffusion import prope
from benchmarks.inference.cogact.models.policy_head.diffusion.models import DiT
from benchmarks.inference.cogact.models.policy_head.flow_policy import FlowModel, trim_condition_suffix
from benchmarks.inference.cogact.models.vla_builder import load_vla_checkpoint


class InferenceOptimizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.features = torch.randn(2, 8, 8)
        self.mask = torch.tensor([[1, 0, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
        self.ids = torch.full((2, 8), -1, dtype=torch.long)
        self.ids[:, 0] = next(iter(prope.image_type_to_image_id_map()))
        self.patches = torch.full((2, 8, 2), -1, dtype=torch.long)
        self.patches[:, 0] = 0
        self.hw = torch.ones_like(self.patches)
        self.visual = torch.zeros_like(self.mask)
        self.visual[:, 0] = True

    def trim(self, mask=None):
        return trim_condition_suffix(self.features, self.mask if mask is None else mask,
                                     self.ids, self.patches, self.hw, self.visual)

    def test_preserves_interior_holes_and_action_rope_positions(self):
        features, mask, ids, patches, hw, visual = self.trim()
        self.assertEqual(features.shape, (2, 6, 8))
        self.assertFalse(mask[0, 1])
        for old, new in zip((self.features, self.mask, self.ids, self.patches, self.hw, self.visual),
                            (features, mask, ids, patches, hw, visual)):
            self.assertTrue(torch.equal(old[:, :6], new))
        def positions(types, ij):
            return prope.build_rope_pos_id_3d(
                torch.cat([types, types.new_full((2, 3), prope.ACTION_TYPE_ID)], dim=1),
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
            trim_condition_suffix(self.features, None, self.ids, self.patches, self.hw, self.visual)
        with self.assertRaisesRegex(ValueError, "metadata"):
            trim_condition_suffix(self.features, self.mask, self.ids[:, :2], self.patches, self.hw, self.visual)

    def make_flow(self, *, loss_config=None, predict_x0=False, predict_x0_v=False):
        net = DiT(action_dim=4, hidden_size=64, depth=1, num_heads=2, token_size=8,
                  future_action_window_size=2, action_feature_length=8, class_dropout_prob=0,
                  attn_backend='sdpa', time_injection='adaln', qk_norm=True,
                  pe_config={'pe_type':'hwt_rope','rope':{'base':10000.,'action_start':32}})
        # Nonzero gates/projection make the test exercise attention and conditions.
        with torch.no_grad():
            net.blocks[0].mod_bias.normal_(std=.2)
            net.final_layer.linear.weight.normal_(std=.1)
        if loss_config is None:
            loss_config = {'loss_calculator_type': 'SimpleLossCalculator'}
        return FlowModel(net, in_channels=4, future_action_window_size=2,
                         loss_config=loss_config, predict_x0=predict_x0, predict_x0_v=predict_x0_v,
                         cfg_type='attn_mask').eval()

    @torch.inference_mode()
    def sample(self, flow, *, cfg_scale=1.5, cfg_baseline='visual_only'):
        action_mask = torch.ones(2, 3, 4, dtype=torch.bool)
        action_mask[:, 0, 1] = False
        return flow.sample(self.features, chunk_size=3, action_mask=action_mask, sample_step=2,
                           cfg_scale=cfg_scale, cfg_baseline=cfg_baseline, attn_mask=self.mask,
                           type_ids=self.ids, patch_ij=self.patches, patch_hw=self.hw,
                           visual_token_mask=self.visual, inference_seeds=[11, 22])

    def test_keypoint_checkpoint_loads_and_samples_without_mano_assets(self):
        reference = self.make_flow(predict_x0=True)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'weights_ema.pt'
            torch.save(reference.state_dict(), checkpoint)
            flow = self.make_flow(predict_x0=True, loss_config={
                'loss_calculator_type': 'KeypointLossCalculator',
                'kp_loss_weight': 100.0,
                'kp_1st_order_loss_weight': 100.0,
                'kp_2nd_order_loss_weight': 100.0,
                'first_order_weight': 1.0,
                'second_order_weight': 1.0,
                'mano_model_path': str(Path(tmp) / 'training-only-mano'),
            })
            load_vla_checkpoint(flow, checkpoint, strict=True)
            torch.testing.assert_close(self.sample(flow), self.sample(reference), atol=0, rtol=0)

    def test_training_loss_configs_preserve_checkpoint_settings_and_sample(self):
        reference = self.make_flow()
        expected = self.sample(reference)
        simple_settings = {
            'trans_weight': 10.0,
            'huber_clamp_losses': [{'name': 'point_xyz', 'threshold': 0.04},
                                   {'name': 'cam_robot_trans', 'threshold': 0.02}],
        }
        configs = {
            'SimpleLossCalculator': simple_settings,
            'FingertipPositionLossCalculator': simple_settings,
            'ExperimentalLossCalculator': {
                'svd_weight': 1.5, 'matrix_from_6d_weight': 0.25,
                'first_order_weight': 0.5, 'enable_bucket_loss': False,
            },
            'DerivativeAwareLossCalculator': {
                'vel_match_weight': 2.0, 'vel_match_trans_eps': 0.01, 'vel_match_rot_eps': 0.02,
                'minimize_accel_weight': 0.5, 'minimize_accel_trans_eps': 0.03, 'minimize_accel_rot_eps': 0.04,
                'minimize_jerk_weight': 0.75, 'minimize_jerk_trans_eps': 0.05, 'minimize_jerk_rot_eps': 0.06,
                'derivative_loss_start_step': 123, 'trans_weight': 1.5,
            },
        }
        for loss_type, settings in configs.items():
            with self.subTest(loss_type=loss_type):
                saved_config = {'loss_calculator_type': loss_type, **settings}
                original = deepcopy(saved_config)
                flow = self.make_flow(loss_config=saved_config)
                self.assertEqual(saved_config, original)
                flow.load_state_dict(reference.state_dict(), strict=True)
                torch.testing.assert_close(self.sample(flow), expected, atol=0, rtol=0)

    def test_keypoint_requires_clean_action_prediction_even_with_zero_weights(self):
        config = {'loss_calculator_type': 'KeypointLossCalculator', 'kp_loss_weight': 0}
        for x0, x0_v in ((False, False), (False, True), (True, True)):
            with self.subTest(x0=x0, x0_v=x0_v), self.assertRaisesRegex(AssertionError, 'requires predict_x0'):
                self.make_flow(loss_config=config, predict_x0=x0, predict_x0_v=x0_v)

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
        for attribute, value in (('pe_type','learnable'), ('attn_backend','fa4')):
            original = getattr(flow.net, attribute)
            setattr(flow.net, attribute, value)
            with self.assertRaisesRegex(ValueError, 'hwt_rope'):
                flow.enable_condition_trimming()
            setattr(flow.net, attribute, original)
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
