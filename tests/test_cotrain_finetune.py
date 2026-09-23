"""CPU regressions; run: python -m unittest discover -s tests -v."""

import copy
from pathlib import Path
import tempfile
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from cogact.datasets.utils.action_feature import ActionFeature
from cogact.models.loss.simple_loss import SimpleLossCalculator
from cogact.models.policy_head.flow_policy import FlowModel
from cogact.models.vla_builder import load_vla_checkpoint
from cogact.utils.action_layout import validate_training_action_layout
from cogact.utils.data_utils import (
    PaddedCollatorForCotrainV2, PaddedCollatorForVLADataV2, build_collator,
)


def config(name="cogact_v4_cotrain_finetune"):
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = compose(config_name=name, overrides=[
            "data_mount_dir=/tmp/data", "output_root=/tmp/output", "task_name=test",
            "wandb_project=test", "wandb_entity=test",
        ])
    return OmegaConf.to_container(cfg, resolve=True)


class Processor:
    def batch_tokenize_text_and_images(self, instructions, images, image_types_list=None):
        return {"input_ids": torch.ones(len(instructions), 2, dtype=torch.long)}


def sample(rows=30, is_vla=True):
    return dict(
        instruction="move", image_list=[], image_types=["IMAGE_HEAD"], is_vla=is_vla,
        action_labels=torch.randn(rows, 470), action_masks=torch.rand(rows, 470) > 0.2,
        intrinsic_normalized=torch.eye(3)[None], cam2world=torch.eye(4)[None],
        current_state=torch.randn(504), current_state_mask=torch.ones(504, dtype=torch.bool),
        dataset_name="test", vis_data={"source": "test"},
    )


class CotrainTests(unittest.TestCase):
    def test_yaml_and_factory(self):
        cfg = config()
        validate_training_action_layout(cfg)
        collator = build_collator(Processor(), cfg["train_dataset"])
        self.assertIsInstance(collator, PaddedCollatorForCotrainV2)
        self.assertEqual(collator.vla_prepend_rows, 21)
        self.assertEqual(collator.robot_action_chunk_size, 30)
        self.assertEqual(cfg["model"]["action_chunk_size"], 51)
        self.assertTrue(cfg["pretrain_model_load_strict"])
        self.assertEqual(cfg["model"]["cognition_token_number"], 64)
        self.assertEqual(cfg["model"]["act_head"]["position_embedding"]["pe_type"], "hwt_rope+raype")

    def test_baseline_unchanged(self):
        cfg = config("cogact_v4")
        validate_training_action_layout(cfg)
        collator = build_collator(Processor(), cfg["train_dataset"])
        self.assertIs(type(collator), PaddedCollatorForVLADataV2)
        original = sample()
        batch = collator([original])
        torch.testing.assert_close(batch["action_labels"][0], original["action_labels"])
        zero = PaddedCollatorForCotrainV2(Processor(), 0, 30)([original])
        torch.testing.assert_close(zero["action_labels"], batch["action_labels"])
        torch.testing.assert_close(zero["action_masks"], batch["action_masks"])

    def test_prefix_tail_and_no_mutation(self):
        original = sample()
        saved = copy.deepcopy(original)
        collator = build_collator(Processor(), config()["train_dataset"])
        for _ in range(2):
            batch = collator([original, original])
            self.assertEqual(batch["action_labels"].shape, (2, 51, 470))
            self.assertEqual(batch["action_masks"].dtype, torch.bool)
            self.assertEqual(batch["action_labels"][:, :21].count_nonzero(), 0)
            self.assertFalse(batch["action_masks"][:, :21].any())
            for key in ("action_labels", "action_masks"):
                torch.testing.assert_close(batch[key][0, 21:], saved[key])
                torch.testing.assert_close(original[key], saved[key])
            for key in ("intrinsic_normalized", "cam2world", "current_state", "current_state_mask"):
                torch.testing.assert_close(batch[key][0], saved[key])
            self.assertEqual(batch["image_types"], [original["image_types"]] * 2)
            self.assertNotIn("is_vla", batch)
            self.assertIn("is_vla", original)

    def test_already_laid_out_sample(self):
        collator = build_collator(Processor(), config()["train_dataset"])
        ready = sample(rows=51, is_vla=False)
        batch = collator([sample(), ready])
        torch.testing.assert_close(batch["action_labels"][1], ready["action_labels"])
        torch.testing.assert_close(batch["action_masks"][1], ready["action_masks"])
        ordinary = sample()
        del ordinary["is_vla"]
        self.assertEqual(collator([ordinary])["action_labels"].shape[1], 51)

    def test_bad_samples_rejected(self):
        collator = build_collator(Processor(), config()["train_dataset"])
        bad_mask = sample()
        bad_mask["action_masks"] = bad_mask["action_masks"].float()
        bad_shape = sample()
        bad_shape["action_masks"] = bad_shape["action_masks"][:, :-1]
        for bad in (sample(51), sample(30, False), bad_mask, bad_shape):
            with self.subTest(shape=bad["action_labels"].shape), self.assertRaises(ValueError):
                collator([bad])
        for prefix in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                PaddedCollatorForCotrainV2(Processor(), prefix, 30)

    def test_inconsistent_yaml_rejected(self):
        paths = [
            ("action_chunk_size",), ("model", "action_chunk_size"),
            ("robot_action_chunk_size",), ("vla_prepend_rows",),
            ("train_dataset", "collator", "vla_prepend_rows"),
            ("train_dataset", "frame_dataset", "action_chunk_size"),
            ("train_dataset", "datasets_params", "common", "action_chunk_size"),
        ]
        for path in paths:
            cfg = config()
            target = cfg
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_training_action_layout(cfg)
        cfg = config()
        cfg["model"]["act_head"]["flow_matching_config"]["random_chunk"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "random_chunk"):
            validate_training_action_layout(cfg)
        cfg = config()
        cfg["train_dataset"]["collator"]["class"] = "PaddedCollatorForVLADataV2"
        with self.assertRaises(ValueError):
            validate_training_action_layout(cfg)
        with self.assertRaises(ValueError):
            build_collator(Processor(), cfg["train_dataset"])

    def test_masked_loss_and_gradient(self):
        calculator = SimpleLossCalculator(enable_bucket_loss=False)
        target = torch.randn(2, 51, 470)
        score = torch.randn_like(target, requires_grad=True)
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[:, 21:, ActionFeature.ROBOT_LEFT_ALL[0]:ActionFeature.ROBOT_RIGHT_ALL[1]] = True
        loss = calculator.compute_loss(score, target, mask)["loss"]
        tail_loss = calculator.compute_loss(score[:, 21:], target[:, 21:], mask[:, 21:])["loss"]
        torch.testing.assert_close(loss, tail_loss)
        loss.backward()
        self.assertEqual(score.grad[:, :21].count_nonzero(), 0)
        self.assertGreater(score.grad[:, 21:].count_nonzero(), 0)
        with torch.no_grad():
            score[:, :21] = 1e6
        torch.testing.assert_close(calculator.compute_loss(score, target, mask)["loss"], loss)
        empty_score = score.detach().clone().requires_grad_()
        empty_loss = calculator.compute_loss(empty_score, target, torch.zeros_like(mask))["loss"]
        empty_loss.backward()
        self.assertEqual(empty_loss.item(), 0)
        self.assertEqual(empty_score.grad.count_nonzero(), 0)

    def test_flow_masks_noisy_input_and_supervision(self):
        class Net(torch.nn.Module):
            def forward(self, x, t, z, **kwargs):
                self.input = x.detach().clone()
                self.score = torch.ones(x.shape[0], x.shape[1], 470, requires_grad=True)
                return self.score
        net = Net()
        flow = FlowModel(net, 470, 50,
                         loss_config={"loss_calculator_type": "SimpleLossCalculator"},
                         predict_x0=True, cfg_type="attn_mask", class_dropout_prob=0)
        batch = build_collator(Processor(), config()["train_dataset"])([sample()])
        losses, _ = flow.loss(batch["action_labels"], torch.ones(1, 2, 4), batch["action_masks"],
                              attn_mask=torch.ones(1, 2, dtype=torch.bool))
        losses["loss"].backward()
        self.assertEqual(net.input.shape, (1, 51, 940))
        self.assertEqual(net.input[:, :21].count_nonzero(), 0)
        self.assertEqual(net.score.grad[:, :21].count_nonzero(), 0)
        self.assertGreater(net.score.grad[:, 21:].count_nonzero(), 0)

    def test_strict_checkpoint_rejects_partial_load(self):
        model = torch.nn.Linear(3, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            torch.save(model.state_dict(), path)
            load_vla_checkpoint(model, path, strict=True)
            torch.save({"weight": model.weight.detach()}, path)
            with self.assertRaises(RuntimeError):
                load_vla_checkpoint(model, path, strict=True)


if __name__ == "__main__":
    unittest.main()
