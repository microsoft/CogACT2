"""RoboDojo model inputs served over HTTP and batched for inference."""
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
import torch

from benchmarks.inference import inference
from benchmarks.inference.cogact.inference.first_frame_memory import FirstFrameMemory
from benchmarks.inference.cogact.inference.model_inference_batch import CogACTService
from benchmarks.inference.cogact.models.policy_head.diffusion import prope
from benchmarks.inference.cogact.models.vl_encoder.feature_types import FeatureType as F
from benchmarks.inference.cogact.utils.first_frame import build_first_frame_content
from benchmarks.robodojo import protocol


class FirstFrameTests(unittest.TestCase):
    def test_http_snapshot_current_head_before_queue_and_scoped_reset(self):
        service = object.__new__(CogACTService)
        service.first_frame = dict(enable=True, t="relative", max_sessions=2)
        service.first_frame_memory = FirstFrameMemory(service.first_frame)
        service.step = Mock(return_value=[{}])
        options = dict(cfg_scale=1., cfg_baseline="all_masked", requires_session_id=True)
        queue = Mock()
        queue.submit.return_value.result.return_value = {}
        client = inference.create_app(service, {**options, **inference.batching_metadata(2, 20)},
                                      protocol.IMAGE_TYPES, queue_factory=lambda *args: queue).test_client()

        def post(sid, frame, head):
            imgs = [inference.encode_image(np.full((3, 4, 3), v, np.uint8)) for v in (8, head, 21, 31)]
            return client.post("/infer", json=dict(images=imgs, image_types=list(protocol.IMAGE_TYPES), seed=3,
                               instruction="Place A.", state={}, session_id=sid, observation_frame_id=frame))

        self.assertEqual(post("A", 3, 10).status_code, 200)
        self.assertEqual(post("B", 8, 11).status_code, 200)
        self.assertEqual(post("A", 54, 12).status_code, 200)
        captured = queue.submit.call_args.args[0]
        self.assertEqual(client.post("/reset", json={}).status_code, 400)
        self.assertEqual(client.post("/reset", json={"session_ids": ["A"]}).status_code, 200)
        self.assertEqual(post("A", 0, 99).status_code, 200)
        self.assertEqual(post("B", 9, 70).status_code, 200)
        self.assertEqual(queue.submit.call_args.args[0]["image_list"][0][-1].getpixel((0, 0))[0], 11)
        self.assertEqual(captured["first_frame_offsets"], [-51])
        images, types = captured["image_list"][0], captured["image_types"][0]
        content = build_first_frame_content("Place A.", images, types, service.first_frame)
        self.assertEqual([item["image"].getpixel((0, 0))[0] for item in content if "image" in item],
                         [10, 8, 12, 21, 31])
        self.assertEqual(content[-1]["text"], "Place A.")
        self.assertIn("Historical first-person observation about a second ago:", content[2]["text"])
        self.assertEqual(post("B", -1, 3).status_code, 400)

    def test_native_resize_and_fractional_relative_rope(self):
        service = object.__new__(CogACTService)
        service.dataset_class = protocol.DATASET
        service.first_frame = dict(enable=True)
        service.configs = {"train_dataset": {"datasets_params": {"common": {"resize_short_edge": 256}}}}
        service.image_size = service._resolve_image_size(None)
        img = Image.fromarray(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(service.preprocess_image([[img]])[0][0].size, (352, 256))
        ids = torch.tensor([[F.IMAGE_INITIAL_HEAD, F.IMAGE_HISTORY_HEAD, F.IMAGE_HEAD]] * 3)
        patch = torch.zeros((*ids.shape, 2), dtype=torch.int64)
        t = prope.resolve_first_frame_t("relative", torch.tensor([0, -12, -51]), ids)
        positions = prope.build_rope_pos_id_3d(ids, patch, 512, True, first_frame_t=t)
        torch.testing.assert_close(positions[:, :, 0], torch.tensor([[0., 0., 0.], [-.48, -.48, 0.],
                                                                    [-2.04, -1., 0.]]))


if __name__ == "__main__":
    unittest.main()
