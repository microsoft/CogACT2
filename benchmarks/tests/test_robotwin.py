"""Offline release contracts; no simulator, model weights or GPU required."""
import base64
from contextlib import nullcontext
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from benchmarks.robotwin import adapter, evaluate, protocol
from benchmarks.robotwin.evaluate import ObservedEnvironment, ObservedClient, validate_episode
from benchmarks.robotwin.summarize import read_episodes, summarize
from benchmarks.robotwin.setup.runtime import record_assets, verify_assets


def observation():
    camera = dict(color=np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
                  intrinsic_matrix=np.array([[2, 0, 2], [0, 2, 1.5], [0, 0, 1]]),
                  extrinsics_matrix=np.eye(4)[:3])
    quat = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
    state = {f"{arm}_ee_pose": np.r_[[.3, -.2, .8], quat] for arm in ("left", "right")}
    state.update(left_ee_joint_state=[0.3], right_ee_joint_state=[1.0])
    vision = {name: copy.deepcopy(camera) for name in protocol.CAMERAS}
    for index, view in enumerate(vision.values()):
        view["color"] += index * 40
    return dict(vision=vision,
                state=state, instruction="Put The Bottle Here")


def prediction():
    # Independent canonical-frame targets: a 90-degree world Z rotation.
    action = {}
    for arm, grip in (("LEFT", .7), ("RIGHT", 0.)):
        action[f"ROBOT_{arm}_TRANS"] = [[.3, -.2, .8]] * 30
        action[f"ROBOT_{arm}_ROT_MAT"] = [[[0, 1, 0], [0, 0, 1], [1, 0, 0]]] * 30
        action[f"ROBOT_{arm}_GRIPPER"] = [[grip]] * 30
    return dict(action=action,
                action_type_info=dict(translation_type="abs", rotation_type="abs", action_space="camera",
                                      camera_to_robot_converted=True, needs_step_by_step=False))


class AdapterTests(unittest.TestCase):
    def test_images_pose_grippers_and_execution_prefix(self):
        obs = observation()
        inputs = adapter.model_input(obs, obs["vision"]["cam_head"], 123)
        expected = prediction()
        self.assertEqual(inputs["instruction"], "Put The Bottle Here")
        self.assertEqual(inputs["seed"], 123)
        self.assertEqual(inputs["image_types"], list(protocol.IMAGE_TYPES))
        self.assertEqual(len(inputs["images"]), 4)
        for key, values in expected["action"].items():
            np.testing.assert_allclose(inputs["state"][key], values[0], atol=1e-7)
        cameras = ("cam_head", "cam_head", "cam_left_wrist", "cam_right_wrist")
        for name, encoded, intrinsic, extrinsic in zip(cameras, inputs["images"], inputs["intrinsics"], inputs["extrinsics"]):
            camera = obs["vision"][name]
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded)))), camera["color"])
            np.testing.assert_allclose(intrinsic, [[.5, 0, .5], [0, 2/3, .5], [0, 0, 1]])
            np.testing.assert_array_equal(extrinsic, np.eye(4))
        actions = adapter.model_actions(expected, 20)
        self.assertEqual(len(actions), 20)
        for arm in ("left", "right"):
            np.testing.assert_allclose(actions[0][arm + "_ee_pose"], obs["state"][arm + "_ee_pose"], atol=1e-7)
            np.testing.assert_allclose(actions[0][arm + "_ee_joint_state"], obs["state"][arm + "_ee_joint_state"], atol=1e-7)

    def test_invalid_predictions_are_rejected(self):
        response = prediction()
        response["action"]["ROBOT_LEFT_TRANS"][-1] = [float("nan")] * 3
        with self.assertRaises(ValueError):
            adapter.model_actions(response, 25)
        response = prediction()
        response["action_type_info"]["camera_to_robot_converted"] = False
        with self.assertRaises(ValueError):
            adapter.model_actions(response, 25)

    def test_history_and_request_seeds_reset_per_episode(self):
        client = Mock()
        client.predict.return_value = prediction()
        model = adapter.Model(client)
        model.prepare_case({"seed": 100000})
        model.reset()
        for step in range(35):
            obs = observation()
            obs["vision"]["cam_head"]["color"][:] = step
            model.update_obs(obs)
            self.assertEqual(int(model.history[0]["color"][0, 0, 0]), max(0, step - 30))
        for chunk in range(2):
            self.assertEqual(len(model.get_action()["actions"]), 20)
            self.assertEqual(client.predict.call_args.args[0]["seed"],
                             adapter.sampling_seed(100000, chunk))
        first_seed = client.predict.call_args_list[0].args[0]["seed"]
        self.assertNotEqual(first_seed, client.predict.call_args.args[0]["seed"])
        model.reset()
        self.assertEqual(len(model.history), 0)
        self.assertIsNone(model.observation)
        self.assertEqual(model.chunk_index, 0)
        model.update_obs(obs)
        model.get_action()
        self.assertEqual(client.predict.call_args.args[0]["seed"], first_seed)

    def test_hidden_rollout_error_cannot_be_a_score(self):
        class Env:
            take_action_cnt = 0
            step_lim = 50
            eval_success = False
            def take_action(self):
                self.take_action_cnt += 1
                raise RuntimeError("planner crashed")
        env = ObservedEnvironment(Env())
        try:
            env.take_action()
        except RuntimeError:
            pass  # Simulate the upstream catch.
        with self.assertRaises(RuntimeError):
            validate_episode(dict(type="episode_done", success=False), env, SimpleNamespace(errors=[]))

    def test_expert_exceptions_retain_tracebacks_without_a_skiplist(self):
        for method in ("setup_demo", "play_once"):
            for error in (AssertionError("target_pose cannot be None"),
                          TypeError("'NoneType' object is not subscriptable"),
                          ValueError("expert failed"), np.linalg.LinAlgError("singular")):
                with self.subTest(method=method, error=type(error).__name__):
                    def expert_call():
                        raise error
                    env = ObservedEnvironment(SimpleNamespace(**{method: expert_call}, plan_success=True))
                    with self.assertRaises(type(error)):
                        getattr(env, method)()
                    row = dict(type="seed_skipped", reason="expert_error")
                    validate_episode(row, env, ObservedClient(None))
                    self.assertEqual((row["steps"], row["policy_calls"]), (0, 0))
                    details = row["seed_rejection_details"]
                    self.assertEqual(details[0]["method"], method)
                    self.assertIn("expert_call", details[0]["traceback"])
                    self.assertIn(str(error), details[0]["traceback"])

    def test_rejection_cannot_hide_cleanup_actions_or_policy_calls(self):
        class UnStableError(Exception):
            pass
        for method in ("close_env", "take_action", "get_obs"):
            for error in (RuntimeError("engineering fault"), UnStableError("wrong phase")):
                for reason in ("expert_error", "unstable"):
                    with self.subTest(method=method, error=type(error).__name__, reason=reason):
                        def fail():
                            raise error
                        env = ObservedEnvironment(SimpleNamespace(**{method: fail}))
                        with self.assertRaises(type(error)):
                            getattr(env, method)()
                        with self.assertRaises(RuntimeError):
                            validate_episode(dict(type="seed_skipped", reason=reason), env, ObservedClient(None))
        for fails in (False, True):
            with self.subTest(policy_fails=fails):
                def call(**kwargs):
                    if fails:
                        raise RuntimeError("RPC failed")
                client = ObservedClient(SimpleNamespace(call=call))
                try:
                    client.call(func_name="get_action")
                except RuntimeError:
                    self.assertIn("RPC failed", client.errors[0]["traceback"])
                with self.assertRaises(RuntimeError):
                    validate_episode(dict(type="seed_skipped", reason="expert_failed"),
                                     ObservedEnvironment(None), client)

    def test_run_task_rejections_preserve_seed_order_and_episode_slots(self):
        # Exercise the real adapter loop with a controlled official entry point.
        # A setup failure after a success must not retain that episode's counters.
        class UnStableError(Exception):
            pass
        class Env:
            step_lim = 50
            def setup_demo(self, seed):
                if seed in (100000, 100002):
                    raise TypeError("'NoneType' object is not subscriptable")
                if seed == 100003:
                    raise UnStableError("unstable eval setup")
                self.take_action_cnt = 0
                self.eval_success = False
                self.should_succeed = seed == 100001
            def set_instruction(self, instruction):
                pass
            def take_action(self):
                self.take_action_cnt += 1
                self.eval_success = self.should_succeed
        attempts = []
        def official_episode(worker, complete, seed, task, env, task_args, client, *, episode_counter, **kwargs):
            attempts.append((seed, complete, episode_counter.value))
            if seed == 100003:
                episode_counter.value += 1  # Official allocates before eval setup.
            try:
                env.setup_demo(seed)
            except (TypeError, UnStableError) as exc:
                return dict(type="seed_skipped", seed=seed,
                            reason="unstable" if isinstance(exc, UnStableError) else "expert_error")
            if seed == 100004:
                return dict(type="seed_skipped", seed=seed, reason="expert_failed")
            episode_counter.value += 1
            client.call(func_name="get_action")
            env.set_instruction(instruction="Move the object to its target.")
            while not env.eval_success and env.take_action_cnt < env.step_lim:
                env.take_action()
            return dict(type="episode_done", seed=seed, success=env.eval_success)
        official = SimpleNamespace(
            class_decorator=lambda task: Env(), safe_close_env=lambda env: None,
            load_task_args=Mock(return_value=({}, None)), resolve_eval_instruction=lambda *args: "seen",
            run_one_batch_episode=official_episode,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(runtime=root, output=root, server="unused", execute_steps=25,
                                   seed_start=100000, max_seed_attempts=6, episodes=2, model_identity={"checkpoint": "selected"})
            client = ObservedClient(SimpleNamespace(call=lambda **kwargs: None))
            with patch.dict(sys.modules, eval_policy_xpolicylab=official), \
                    patch.object(sys, "path", list(sys.path)), patch.object(evaluate.os, "chdir"), \
                    patch.object(evaluate, "STOP", SimpleNamespace(is_set=lambda: False), create=True), \
                    patch.object(evaluate, "ModelClient", return_value=nullcontext(Mock(metadata=args.model_identity))), \
                    patch.object(evaluate, "policy_client", return_value=nullcontext(client)):
                self.assertEqual(evaluate.run_task(args, "task", "demo_clean"), "demo_clean-task")
            self.assertEqual(official.load_task_args.call_args.args[0]["ckpt_setting"], "ema")
            self.assertEqual(attempts, [(100000, 0, 0), (100001, 0, 0), (100002, 1, 1),
                                        (100003, 1, 1), (100004, 1, 1), (100005, 1, 1)])
            manifest = dict(status="complete", results=["demo_clean-task.jsonl"], tasks=["task"],
                            task_configs=["demo_clean"], episodes=2, seed_start=100000, mode="smoke")
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            result = summarize(path)
            self.assertEqual(result["seed_rejections"], 4)
            self.assertEqual(result["configs"]["demo_clean"]["episodes"], 2)
            self.assertEqual(result["configs"]["demo_clean"]["success_rate"], .5)
            rows = [json.loads(line) for line in (root / manifest["results"][0]).read_text().splitlines()]
            self.assertTrue(all("initial_state" not in row for row in rows))
            for i in (0, 2, 3):
                self.assertEqual((rows[i]["steps"], rows[i]["policy_calls"]), (0, 0))
                self.assertTrue(rows[i]["seed_rejection_details"][0]["traceback"])
            self.assertEqual((rows[4]["steps"], rows[4]["policy_calls"], rows[4]["seed_rejection_details"]),
                             (0, 0, []))
            self.assertEqual([rows[i]["episode_index"] for i in (1, 5)], [0, 1])
            self.assertEqual((rows[5]["steps"], rows[5]["success_step"]), (50, None))

    def test_task_rejects_a_model_change_before_creating_the_environment(self):
        official = SimpleNamespace(load_task_args=Mock(return_value=({}, None)),
                                   resolve_eval_instruction=Mock(return_value="seen"), class_decorator=Mock())
        args = SimpleNamespace(runtime=Path("/runtime"), output=Path("/output"), server="unused",
                               model_identity={"checkpoint": "selected"})
        with patch.dict(sys.modules, eval_policy_xpolicylab=official), \
                patch.object(sys, "path", list(sys.path)), patch.object(evaluate.os, "chdir"), \
                patch.object(evaluate, "ModelClient", return_value=nullcontext(Mock(metadata={"checkpoint": "other"}))):
            with self.assertRaisesRegex(RuntimeError, "Model identity changed"):
                evaluate.run_task(args, "task", "demo_clean")
        official.class_decorator.assert_not_called()

    def test_summary_requires_expert_rejection_evidence(self):
        rejection = dict(type="seed_skipped", reason="expert_error", steps=0, policy_calls=0,
                         seed_rejection_details=[dict(method="play_once", type="TypeError",
                                                      traceback="original expert traceback")])
        malformed = [dict(seed_rejection_details=[]), dict(steps=1), dict(policy_calls=1),
                     dict(reason="unknown"), dict(reason="unstable"), dict(errors=[dict(method="close_env")]),
                     dict(seed_rejection_details=[dict(method="close_env", type="TypeError", traceback="cleanup")])]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "task.jsonl"
            for change in malformed:
                with self.subTest(change=change):
                    row = dict(rejection, **change)
                    row.update(seed=100000, task="task", task_config="demo_clean")
                    path.write_text(json.dumps(row) + "\n")
                    with self.assertRaises(ValueError):
                        read_episodes(path, dict(seed_start=100000, episodes=0), "demo_clean", "task")
            for reason in ("unstable", "expert_failed", "expert_error"):
                row = dict(type="seed_skipped", reason=reason, seed=100000, task="task", task_config="demo_clean",
                           steps=0, policy_calls=0,
                           seed_rejection_details=rejection["seed_rejection_details"] if reason == "expert_error" else [])
                path.write_text(json.dumps(row) + "\n")
                self.assertEqual(read_episodes(path, dict(seed_start=100000, episodes=0), "demo_clean", "task"), ([], 1))
                invalid = []
                for field in ("steps", "policy_calls", "seed_rejection_details"):
                    missing = dict(row)
                    del missing[field]
                    invalid.append(missing)
                invalid.extend(dict(row, **change) for change in (
                    {"steps": False}, {"steps": 0.0}, {"policy_calls": False},
                    {"policy_calls": 0.0}, {"seed_rejection_details": None}, {"seed_rejection_details": {}},
                ))
                for bad in invalid:
                    with self.subTest(reason=reason, row=bad):
                        path.write_text(json.dumps(bad) + "\n")
                        with self.assertRaisesRegex(ValueError, "explicit zero counters and a diagnostic list"):
                            read_episodes(path, dict(seed_start=100000, episodes=0), "demo_clean", "task")

    def test_success_counter_survives_close(self):
        class Env:
            take_action_cnt = 0
            step_lim = 50
            eval_success = False
            def take_action(self):
                self.take_action_cnt += 1
                self.eval_success = self.take_action_cnt == 2
            def close_env(self):
                self.take_action_cnt = 0
        env = ObservedEnvironment(Env())
        env.take_action()
        env.take_action()
        env.close_env()
        self.assertEqual((env.steps, env.success_step), (2, 2))

    def test_summary_reports_observed_scores_and_rejects_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = dict(status="complete", results=["demo_clean-task.jsonl"], tasks=["task"],
                            task_configs=["demo_clean"], episodes=2, seed_start=100000, mode="smoke")
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            rows = [dict(type="episode_done", task="task", task_config="demo_clean", episode_index=i,
                         seed=100000+i, success=i==0, steps=20 if i==0 else 50,
                         success_step=20 if i==0 else None, step_limit=50) for i in range(2)]
            result_path = root / manifest["results"][0]
            result_path.write_text("\n".join(map(json.dumps, rows)))
            scores = summarize(path)["configs"]["demo_clean"]
            self.assertEqual(scores["success_rate"], .5)
            self.assertNotIn("shorter_limits", scores)
            rows[-1]["type"] = "error"
            result_path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                summarize(path)


    def test_asset_receipt_ignores_macos_metadata_as_templates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "RoboTwin/assets"
            folder = assets / "embodiments/aloha-agilex"
            folder.mkdir(parents=True)
            (folder / "curobo_tmp.yml").write_text("path: ${ASSETS_PATH}/robot.urdf\n")
            (folder / "curobo.yml").write_text(f"path: {root}/RoboTwin/robot.urdf\n")
            metadata = assets / "__MACOSX/embodiments/aloha-agilex/._curobo_tmp.yml"
            metadata.parent.mkdir(parents=True)
            metadata.write_bytes(b"\x00\xb0resource fork")
            record_assets(root)
            receipt = json.loads((root / "assets.json").read_text())
            self.assertEqual(list(receipt["derived"]), ["embodiments/aloha-agilex/curobo.yml"])
            self.assertNotIn("files", receipt)
            metadata.write_bytes(b"changed resource fork")
            verify_assets(root)  # Installation reuse checks only generated configurations.
            (folder / "curobo.yml").write_text("wrong path")
            with self.assertRaises(RuntimeError):
                verify_assets(root)


if __name__ == "__main__":
    unittest.main()
