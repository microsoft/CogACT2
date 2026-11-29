"""RoboDojo native frame clock, dual-arm geometry, episode boundaries and scoring."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from benchmarks.robodojo import adapter, protocol
from benchmarks.robodojo.evaluate import check_layouts
from benchmarks.robodojo.summarize import budgets, read_cell, result_path, summarize


def observation(frame, layout=0):
    vision = {}
    for i, cam in enumerate(protocol.CAMERAS):
        matrix = np.eye(4)
        matrix[:3, 3] = [7 + frame, i, 1]
        vision[cam] = dict(color=np.full((8, 12, 4), frame + i, dtype=np.uint8),
                           intrinsic_matrix=[[6, 0, 6], [0, 8, 4], [0, 0, 1]],
                           extrinsic_matrix=matrix)
    state = {}
    for side in ("left", "right"):
        state[side + "_ee_pose"] = [0.1, 0.2, 0.3, 0.5, -0.5, 0.5, -0.5]
        state[side + "_ee_joint_state"] = [0.25]
    return dict(vision=vision, state=state, env_origin=[5, 0, 0], instruction="Stack the Bowls.",
                episode_identity=dict(task="stack_bowls", eval_seed=0, layout_id=layout), control_step=frame)


def echo(payload):
    actions = {k: np.repeat([v], 30, axis=0) for k, v in payload["state"].items()}
    return dict(action=actions, action_type_info=dict(translation_type="abs", rotation_type="abs",
                action_space="camera", camera_to_robot_converted=True, needs_step_by_step=False))


class AdapterTests(unittest.TestCase):
    def test_control_frame_history_calibration_echo_and_reset(self):
        client = Mock()
        client.predict.side_effect = echo
        model = adapter.Model(client, protocol.EXECUTE_STEPS)
        for f in range(41):
            obs = observation(f)
            model.update_obs(obs)
            if f in (0, 20, 40):
                action = model.get_action()
                payload = client.predict.call_args.args[0]
                self.assertEqual(payload["instruction"], "Stack the Bowls.")
                self.assertEqual(payload["observation_frame_id"], f)
                self.assertEqual(payload["image_types"], list(protocol.IMAGE_TYPES))
                past = max(0, f - 25)
                values = [Image.open(BytesIO(base64.b64decode(rgb))).getpixel((0, 0))[0]
                          for rgb in payload["images"]]
                self.assertEqual(values, [past, f, f + 1, f + 2, 0])
                np.testing.assert_allclose(payload["intrinsics"][0], [[.5, 0, .5], [0, 1, .5], [0, 0, 1]])
                np.testing.assert_allclose(np.asarray(payload["extrinsics"][0])[:3, 3], [-2 - past, 0, 1])
                np.testing.assert_allclose(np.asarray(payload["extrinsics"][-1])[:3, 3], [-2, 0, 1])
                self.assertEqual(len(action), 20)
                self.assertEqual(set(action[0]), set(obs["state"]))
                for k, v in obs["state"].items():
                    actual = np.asarray(action[0][k])
                    if k.endswith("pose"):
                        # A quaternion and its negation describe the same rotation.
                        if actual[3] < 0:
                            actual[3:] *= -1
                    np.testing.assert_allclose(actual, v)
                if f == 0:
                    initial = payload
        model.reset()
        second = observation(0, layout=1)
        second["vision"][protocol.CAMERAS[0]]["color"][:] = 99
        model.update_obs(second)
        model.get_action()
        next_episode = client.predict.call_args.args[0]
        self.assertEqual(next_episode["images"][-1], next_episode["images"][1])
        self.assertNotEqual(next_episode["images"][-1], initial["images"][-1])
        model.reset()
        model.update_obs(observation(0))
        model.get_action()
        self.assertEqual(client.predict.call_args.args[0], initial)
        self.assertNotIn("session_id", initial)

    def test_missing_frame_or_layout_change_does_not_advance_episode(self):
        client = Mock()
        client.predict.side_effect = echo
        model = adapter.Model(client, 1)
        with self.assertRaises(ValueError):
            model.update_obs(observation(1))
        model.update_obs(observation(0))
        for obs in (observation(2), observation(1, layout=1)):
            with self.assertRaises(ValueError):
                model.update_obs(obs)
        model.update_obs(observation(1))
        model.get_action()
        self.assertEqual(client.predict.call_args.args[0]["observation_frame_id"], 1)


class SmokeAssetTests(unittest.TestCase):
    def test_selected_layouts_require_their_room_and_background(self):
        with tempfile.TemporaryDirectory() as temp:
            assets = Path(temp)
            layouts = assets / "Eval_Layout/RoboDojo/arx_x5/1"
            layouts.mkdir(parents=True)
            (layouts / "stack_bowls_2.json").write_text(json.dumps(
                {"Room": {"default": "studio"}, "Background": {"category_name": "studio.hdr"}}))
            second = layouts / "stack_bowls_10.json"
            second.write_text(json.dumps({"Background": {"category_name": "evening.hdr"}}))
            (layouts / "stack_bowls_random_0.json").write_text("unselected task")

            with self.assertRaisesRegex(FileNotFoundError, "Room/studio"):
                check_layouts(assets, "stack_bowls", 1, 1, smoke=True)
            room = assets / "Room/studio"
            room.mkdir(parents=True)
            (room / "room.usd").touch()
            with self.assertRaisesRegex(FileNotFoundError, "Background/studio.hdr"):
                check_layouts(assets, "stack_bowls", 1, 1, smoke=True)
            (assets / "Background").mkdir()
            (assets / "Background/studio.hdr").touch()
            check_layouts(assets, "stack_bowls", 1, 1, smoke=True)
            with self.assertRaisesRegex(FileNotFoundError, "Background/evening.hdr"):
                check_layouts(assets, "stack_bowls", 1, 2, smoke=True)
            second.write_text("{}")
            check_layouts(assets, "stack_bowls", 1, 2, smoke=True)


class ResultTests(unittest.TestCase):
    def test_full_and_capped_native_coverage(self):
        plan = budgets(protocol.NATIVE_EPISODES, protocol.SEEDS, None)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = dict(benchmark="RoboDojo", status="complete", tasks=list(protocol.NATIVE_EPISODES),
                       seeds=list(protocol.SEEDS), episode_cap=None, results=[])
            for (task, seed), count in plan.items():
                path = root / result_path(task, seed)
                path.parent.mkdir(parents=True)
                # Only generalization random halves earn partial credit; binary success is zero.
                score = 0.5 if task.endswith("_random") else 0.0
                points = {str(i): dict(layout_id=i + 4, success=False, score=score) for i in range(count)}
                path.write_text(json.dumps(dict(eval_time=count, details=points, score=score*100, success_rate=0)))
                run["results"].append(dict(task=task, seed=seed))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(run))
            result = summarize(manifest)
            self.assertEqual((result["episodes"], len(result["cells"]), result["scope"]), (6300, 162, "full"))
            self.assertEqual(result["overall"], dict(success_rate=0, score=5))
            self.assertEqual(result["dimensions"]["Generalization"]["score"], 25)
            run.update(tasks=["stack_bowls_random"], seeds=[1], episode_cap=50,
                       results=[dict(task="stack_bowls_random", seed=1)])
            manifest.write_text(json.dumps(run))
            result = summarize(manifest)
            self.assertEqual((result["scope"], result["episodes"], result["observed_score"]), ("subset", 25, 50))
            self.assertNotIn("overall", result)
            run["results"] *= 2
            manifest.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, "coverage"):
                summarize(manifest)

    def test_refuse_missing_duplicate_and_invalid_episode_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cell.json"
            for key, value in (("layout_id", 0), ("success", 1), ("score", float("nan")), ("score", 0.5)):
                rows = [dict(layout_id=i, success=True, score=1.) for i in range(2)]
                rows[1][key] = value
                path.write_text(json.dumps(dict(eval_time=2, details=dict(enumerate(rows)), score=100., success_rate=1.)))
                with self.assertRaises(ValueError):
                    read_cell(path, 2)
                with self.assertRaises(ValueError):
                    read_cell(path, 3)


if __name__ == "__main__":
    unittest.main()
