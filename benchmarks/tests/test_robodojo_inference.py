"""RoboDojo model inputs served over HTTP and batched for inference."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from cogact.inference import serve as inference
from cogact.inference.client import encode_image
from cogact.inference.extra_params import construct_extra_params
from cogact.inference.service import CogACTService
from cogact.models.policy_head.diffusion.hwt_rope import build_rope_pos_id_3d
from cogact.models.vla.inference import CogACT2
from cogact.models.vl_encoder.feature_types import FeatureType as F
from cogact.models.vl_encoder.qwen3vl import Qwen3VLProcessor
from benchmarks.robodojo import protocol


class FirstFrameTests(unittest.TestCase):
    def test_fov_uses_only_each_rows_current_cameras(self):
        roles = [F.IMAGE_HISTORY_HEAD, F.IMAGE_RIGHT, F.IMAGE_HEAD, F.IMAGE_INITIAL_HEAD]
        cameras = [np.diag([n, n, 1]) for n in (1, 2, 3, 4)]
        order = [0, 2, 1, 3]
        config = {"train_dataset": {"datasets_params": {"common": {"view_number": 2}}}}
        # Read the values passed to normalization, before moving the result to CUDA.
        norm = Mock()
        norm.normalize.side_effect = lambda name, values: values
        with patch.object(torch.Tensor, "to", autospec=True, return_value=None):
            construct_extra_params(config, protocol.DATASET, {"fov": {}}, norm,
                                   [cameras, [cameras[i] for i in order]],
                                   [roles, [roles[i] for i in order]], None, [[], []])
        values = norm.normalize.call_args.args[1]
        expected = 2 * np.arctan(0.5 / np.array([2., 3.]))
        np.testing.assert_allclose(values[:, :, 0], [expected, expected[::-1]])

    def test_per_view_resize_follows_each_rows_current_head(self):
        service = object.__new__(CogACTService)
        service.first_frame = {"enable": True}
        service._native_resize_short_edge = None
        sizes = [(11, 7), (9, 5), (3, 3)]
        service.image_size = sizes
        anchor = F.IMAGE_INITIAL_HEAD
        roles = [[F.IMAGE_HISTORY_HEAD, F.IMAGE_HEAD, F.IMAGE_LEFT, F.IMAGE_RIGHT, anchor],
                 [F.IMAGE_LEFT, F.IMAGE_HISTORY_HEAD, F.IMAGE_RIGHT, F.IMAGE_HEAD, anchor]]
        resized = service.preprocess_image([[Image.new("RGB", (4, 4))] * 5 for _ in roles], image_types=roles)
        self.assertEqual([[im.size for im in row] for row in resized],
                         [[sizes[i] for i in indices] for indices in ([0, 0, 1, 2, 0], [0, 2, 1, 2, 2])])
        self.assertIs(service.image_size, sizes)

    def test_action_head_marks_the_first_frame_as_visual(self):
        model = CogACT2.__new__(CogACT2)
        torch.nn.Module.__init__(model)
        model.extra_encoders = torch.nn.ModuleDict()
        model.first_frame = {"enable": True, "t": "relative"}
        model.action_feature_length = 4
        model.state_fov_injection = "none"
        roles = torch.tensor([[F.IMAGE_INITIAL_HEAD, F.TEXT, F.IMAGE_HEAD]] * 2)
        inputs = dict(
            hidden=torch.zeros(2, 3, 8), hidden_mask=torch.ones(2, 3, dtype=torch.bool),
            vlm_out={"patch_ij": torch.zeros(2, 3, 2, dtype=torch.long)},
            type_ids_after=roles, state_embeds=torch.zeros(2, 8),
        )
        _, _, _, condition = model._build_act_head_inputs(**inputs, act_head_extras=[])
        # State, first-frame image, text, current image, padding.
        self.assertEqual(condition["visual_token_mask"].tolist(), [[False, True, False, True, False]] * 2)
        model.action_feature_length = 2
        with self.assertRaisesRegex(ValueError, "exceeds action_feature_length"):
            model._build_act_head_inputs(**inputs, act_head_extras=[])

    def test_shared_processor_keeps_first_frame_prompt_and_token_roles_in_order(self):
        hf = Mock()
        hf.image_processor.merge_size = 2
        hf.tokenizer.convert_tokens_to_ids.side_effect = {"<|image_pad|>": 9, "<|im_start|>": 1}.__getitem__
        hf.apply_chat_template.return_value = {
            "input_ids": torch.tensor([[1, 7, 1, 9, 9, 9]]),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * 3),
            "pixel_values": torch.zeros(3, 4),
        }
        processor = Qwen3VLProcessor(hf, use_system_prompt=True)
        roles = [F.IMAGE_HEAD, F.IMAGE_HISTORY_HEAD, F.IMAGE_INITIAL_HEAD]
        result = processor.tokenize_text_and_images("Place A.", [0, 1, 2], roles, return_dict=True)
        system, user = hf.apply_chat_template.call_args.args[0]
        self.assertIn("the first-person observation at the episode start followed by "
                      "the historical first-person observation about a second ago followed by "
                      "the first-person observation", system["content"][0]["text"])
        self.assertEqual([item["image"] for item in user["content"] if "image" in item], [2, 1, 0])
        self.assertEqual([item["text"] for item in user["content"] if "text" in item], [
            "\nFirst-person observation at the episode start:\n",
            "\nHistorical first-person observation about a second ago:\n",
            "\nFirst-person observation:\n", "Place A.",
        ])
        self.assertEqual(result["n_system_tokens"].tolist(), [2])
        self.assertEqual(result["type_ids"][0, -3:].tolist(), [19, 16, 1])

    def test_http_accepts_independent_first_frames_before_queueing(self):
        queue = Mock()
        queue.submit.return_value.result.return_value = {}
        options = dict(cfg_scale=1., cfg_baseline="all_masked", requires_observation_frame_id=True)
        client = inference.create_app(Mock(), {**options, **inference.batching_metadata(2, 20)},
                                      protocol.IMAGE_TYPES, queue_factory=lambda *args: queue).test_client()

        def payload(frame, first):
            imgs = [encode_image(np.full((3, 4, 3), v, np.uint8)) for v in (8, 12, 21, 31, first)]
            return dict(images=imgs, image_types=list(protocol.IMAGE_TYPES), seed=3,
                        instruction="Place A.", state={}, observation_frame_id=frame)

        for frame, first in ((51, 10), (0, 99), (51, 10)):
            self.assertEqual(client.post("/infer", json=payload(frame, first)).status_code, 200)
            captured = queue.submit.call_args.args[0]
            self.assertEqual(captured["observation_frame_ids"], [frame])
            self.assertEqual([im.getpixel((0, 0))[0] for im in captured["image_list"][0]], [8, 12, 21, 31, first])
            self.assertEqual(captured["image_types"][0], [F[name] for name in protocol.IMAGE_TYPES])

        valid = payload(0, 10)
        for changes in ({"observation_frame_id": -1}, {"observation_frame_id": True},
                        {"images": valid["images"][:-1]}, {"intrinsics": [np.eye(3).tolist()] * 4}):
            self.assertEqual(client.post("/infer", json={**valid, **changes}).status_code, 400)
        del valid["observation_frame_id"]
        self.assertEqual(client.post("/infer", json=valid).status_code, 400)
        self.assertEqual(queue.submit.call_count, 3)
        self.assertEqual(client.post("/reset", json={}).status_code, 404)

    def test_native_resize_and_fractional_relative_rope(self):
        service = object.__new__(CogACTService)
        service.dataset_class = protocol.DATASET
        service.first_frame = dict(enable=True)
        service.configs = {"train_dataset": {"datasets_params": {
            "common": {"action_space": "camera"},
            protocol.DATASET: {"resize_short_edge": protocol.RESIZE_SHORT_EDGE},
        }}}
        service._configure_dataset_params()
        service.image_size = service._resolve_image_size(None)
        # History and first-frame images follow the same resize as the live views.
        sizes = [(640, 480), (640, 480), (300, 480), (300, 480), (640, 480)]
        images = [Image.new("RGB", size) for size in sizes]
        resized = service.preprocess_image([images])[0]
        self.assertEqual([image.size for image in resized],
                         [(384, 288), (384, 288), (288, 448), (288, 448), (384, 288)])
        ids = torch.tensor([[F.IMAGE_INITIAL_HEAD, F.IMAGE_HISTORY_HEAD, F.IMAGE_HEAD]] * 3)
        patch = torch.zeros((*ids.shape, 2), dtype=torch.int64)
        positions = build_rope_pos_id_3d(ids, patch, 512, history_t_minus_one=True,
                                         first_frame_t="relative", first_frame_offset=torch.tensor([0, -12, -51]))
        torch.testing.assert_close(positions[:, :, 0], torch.tensor([[0., 0., 0.], [-.48, -.48, 0.],
                                                                    [-2.04, -1., 0.]]))
        fixed = build_rope_pos_id_3d(ids, patch, 512, history_t_minus_one=True, first_frame_t=-2)
        self.assertEqual(fixed[:, :, 0].tolist(), [[-2, -1, 0]] * 3)

    def test_server_rejects_mismatched_first_frame_layout_before_loading(self):
        valid = list(protocol.IMAGE_TYPES)
        for enabled, roles in ((False, valid), (True, valid[:-1]), (True, valid + ["IMAGE_INITIAL_HEAD"]),
                               (True, ["IMAGE_INITIAL_HEAD"])):
            checkpoint = Mock(config={"model": {"first_frame": {"enable": enabled}}})
            with self.subTest(enabled=enabled, roles=roles), patch.object(inference, "open_model") as load:
                with self.assertRaisesRegex(ValueError, "IMAGE_INITIAL_HEAD"):
                    inference.serve(checkpoint, {}, {}, image_types=roles, port=0, metadata={}, source_dir=None)
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
