"""Contract checks: absolute actions, history and upstream episode semantics."""
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from benchmarks.libero import protocol
from benchmarks.libero_plus import protocol as plus_protocol
from benchmarks.libero_pro import protocol as pro_protocol
from benchmarks.libero_common.rollout import build_eval_config, evaluate_episodes
from benchmarks.libero_common.adapter import CogACTPolicy
from benchmarks.libero.summarize import summarize


class AdapterTest(unittest.TestCase):
    def test_observations_history_execution_prefix_and_reset(self):
        for steps in (16, 8):
            with self.subTest(exec_steps=steps):
                self.check_execution_prefix(steps)

    def check_execution_prefix(self, exec_steps):
        calibration = {"eef_to_controller": np.eye(3).tolist(),
                       "intrinsics": [np.eye(3).tolist()] * 2}
        client = Mock()
        client.predict.return_value = {
            "action_type_info": {"needs_step_by_step": False}, "action": {
                "ROBOT_RIGHT_TRANS": [[.3 + i / 100, -.2, 1.2] for i in range(16)],
                "ROBOT_RIGHT_ROT_MAT": [Rotation.from_rotvec([.2, -.3, 1.4]).as_matrix().tolist()] * 16,
                "ROBOT_RIGHT_GRIPPER": [[0.0], [1.0]] * 8,
            },
        }
        policy = CogACTPolicy(client, "KITCHEN SCENE3 moved", calibration, 42,
                              exec_steps=exec_steps)
        policy.reset()
        for frame in range(33):
            pixels = np.full((4, 4, 3), frame, dtype=np.uint8)
            pixels[-1] += 100
            observation = {"agentview_image": pixels, "robot0_eye_in_hand_image": pixels + 50,
                           "robot0_eef_pos": np.array([.1, .2, .8]),
                           "robot0_eef_quat": Rotation.from_rotvec([.1, 0., -.2]).as_quat(),
                           "robot0_gripper_qpos": np.array([frame, -frame], dtype=float)}
            action = policy.get_action(observation)
            # Absolute targets are independent of current pose and exceed delta bounds.
            np.testing.assert_allclose(
                action, [.3 + (frame % exec_steps) / 100, -.2, 1.2, .2, -.3, 1.4,
                         -1. if frame % 2 == 0 else 1.],
                atol=1e-6,
            )
        requests = [call.args[0] for call in client.predict.call_args_list]
        frames = list(range(0, 33, exec_steps))
        self.assertEqual(len(requests), len(frames))
        for request_index, (request, current) in enumerate(zip(requests, frames)):
            past = max(0, current - 30)
            self.assertEqual(request["seed"], 42 * 1000000000 + request_index)
            self.assertEqual(request["instruction"], "KITCHEN SCENE3 moved")
            self.assertEqual(request["state"]["ROBOT_RIGHT_TRANS"],
                             observation["robot0_eef_pos"].astype(np.float32).tolist())
            self.assertEqual(request["state"]["FRANKA_GRIPPER"], [current, -current])
            self.assertEqual(request["history_state"]["FRANKA_GRIPPER"], [past, -past])
            for encoded, expected in zip(request["images"], [past, past + 50, current, current + 50]):
                pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
                self.assertEqual(int(pixels[0, 0, 0]), expected + 100)
                self.assertEqual(int(pixels[-1, 0, 0]), expected)
        previous_seed = requests[0]["seed"]
        policy.reset()
        action = policy.get_action(observation)
        self.assertAlmostEqual(float(action[0]), .3, places=6)
        self.assertEqual(client.predict.call_count, len(frames) + 1)
        reset_request = client.predict.call_args.args[0]
        self.assertEqual(reset_request["seed"], previous_seed + 100000)
        self.assertEqual(reset_request["history_state"], reset_request["state"])

    def test_execution_prefix_rejects_invalid_lengths(self):
        for steps in (0, 17, -1, 8.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                CogACTPolicy(Mock(), "unused", {}, 42, exec_steps=steps)

    def test_cli_separates_execution_length_from_episode_budget(self):
        from benchmarks.libero.evaluate import parse_args

        default = parse_args(["smoke", "--output", "unused"])
        self.assertEqual(default.episodes, 1)
        self.assertEqual(default.exec_steps, 8)
        self.assertIsNone(default.max_steps_by_suite)  # Resolved only after the runtime is verified.
        full = parse_args(["evaluate", "--output", "unused"])
        self.assertEqual(full.episodes, 50)
        self.assertIsNone(full.max_steps_by_suite)
        selected = parse_args([
            "evaluate", "--output", "unused", "--episodes", "3", "--exec-steps", "8",
            "--suites", "libero_10", "libero_spatial", "--max-steps",
            "libero_spatial=220", "libero_10=520",
        ])
        self.assertEqual(selected.episodes, 3)
        self.assertEqual(selected.exec_steps, 8)
        self.assertEqual(selected.max_steps_by_suite, {"libero_spatial": 220, "libero_10": 520})
        for options in (["evaluate", "--episodes", "0"], ["evaluate", "--episodes", "-1"],
                        ["evaluate", "--seed", "123"],
                        ["smoke", "--episodes", "2"], ["smoke", "--exec-steps", "17"],
                        ["smoke", "--max-steps", "libero_object=280"],
                        ["smoke", "--max-steps", "libero_spatial=220", "libero_spatial=220"]):
            with self.subTest(options=options), patch("sys.stderr", io.StringIO()), \
                 self.assertRaises(SystemExit):
                parse_args(options + ["--output", "unused"])

    def test_step_budget_comes_from_benchmark_config_unless_overridden(self):
        from benchmarks.libero.evaluate import parse_args, resolve_step_limits

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "LIBERO/libero/configs/eval/default.yaml"
            path.parent.mkdir(parents=True)
            cli = ["evaluate", "--output", "unused", "--episodes", "50", "--runtime", temp]
            for value in (613, 600):  # A different fixture value catches a hardcoded fallback.
                path.write_text(f"max_steps: {value}\n")
                args = parse_args(cli)
                config = SimpleNamespace(eval=SimpleNamespace())
                resolve_step_limits(args, config)
                self.assertEqual(args.max_steps_by_suite, dict.fromkeys(protocol.SUITES, value))
                self.assertEqual(config.eval.max_steps, value)
            for value in ("true", "0", "-1"):
                path.write_text(f"max_steps: {value}\n")
                with self.assertRaises(ValueError):
                    resolve_step_limits(parse_args(cli), SimpleNamespace(eval=SimpleNamespace()))
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                resolve_step_limits(parse_args(cli), SimpleNamespace(eval=SimpleNamespace()))
            args = parse_args(cli + ["--suites", "libero_10", "--max-steps", "libero_10=520"])
            resolve_step_limits(args, SimpleNamespace(eval=SimpleNamespace()))
            self.assertEqual(args.max_steps_by_suite, {"libero_10": 520})

    def test_task_worker_keeps_seeds_budgets_and_parent_owned_results(self):
        from benchmarks.libero import evaluate

        task = SimpleNamespace(problem_folder="fixture", init_states_file="init.pt", language="Move the bowl")
        benchmark = Mock()
        benchmark.get_task.return_value = task

        def config(episodes, settings):
            return SimpleNamespace(eval=SimpleNamespace(n_eval=episodes), bddl_folder="unused",
                                   init_states_folder="unused")

        def rollout(cfg, policy, selected, states, env_seed=None):
            self.assertIs(selected, task)
            self.assertEqual(states, [10, 20])
            self.assertEqual(cfg.eval.n_eval, 2)
            self.assertIsNone(env_seed)
            self.assertEqual(policy.exec_steps, 8)
            policy.steps, policy.calls = cfg.eval.max_steps + 7, 2
            return [7, None]

        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(runtime=Path(temp), output=Path(temp) / "results", mode="evaluate",
                                   episodes=2, server="unused", exec_steps=8,
                                   sim_workers=2, suites=["libero_spatial", "libero_10"], tasks=[2],
                                   max_steps_by_suite={"libero_spatial": 800, "libero_10": 900})
            original = deepcopy(args)
            with patch.object(evaluate, "initialize_runtime", return_value={}), \
                    patch.object(evaluate, "build_eval_config", side_effect=config), \
                    patch.object(evaluate, "calibration", return_value={}), \
                    patch.object(evaluate, "sha256", return_value="init-hash"), \
                    patch.object(evaluate, "ModelClient") as connect, \
                    patch.object(evaluate, "evaluate_episodes", side_effect=rollout), \
                    patch("torch.load", return_value=[10, 20]), \
                    patch("libero.libero.benchmark.get_benchmark", return_value=lambda order: benchmark), \
                    patch("libero.lifelong.utils.control_seed") as seed:
                connect.return_value.__enter__.return_value.metadata = {"checkpoint": "selected"}
                records = [evaluate.run_task((args, task["suite"], task["task_id"]))
                           for task in evaluate.task_schedule(args)]
            self.assertEqual(args, original)
            self.assertFalse(args.output.exists())  # Workers return records, never nested manifests.
            self.assertEqual([call.args[0] for call in seed.call_args_list], [44, 74])
            self.assertEqual([r[0]["max_steps"] for r in records], [800, 900])
            self.assertEqual([r[0]["seed"] for r in records], [44, 74])
            self.assertEqual(connect.return_value.__exit__.call_count, 2)
            self.assertTrue(all(call.args == ("unused", protocol.EXPECTED_MODEL_CONFIG)
                                for call in connect.call_args_list))

            args.output.mkdir()
            manifest = dict(status="completed", mode="evaluate", formal_release_score=False,
                            suites=["libero_spatial", "libero_10"], tasks=[2], results=[],
                            config={"eval": {"n_eval": 2}}, max_steps_by_suite=args.max_steps_by_suite,
                            protocol="fixture")
            for record, metadata in reversed(records):
                evaluate.record_result(args, manifest, record, metadata)
            stored = json.loads((args.output / "manifest.json").read_text())
            self.assertEqual([r["suite"] for r in stored["results"]], ["libero_spatial", "libero_10"])
            self.assertEqual(summarize(stored)["success_rate_percent"], 50.)
            with self.assertRaisesRegex(RuntimeError, "Model server identity"):
                evaluate.record_result(args, manifest, records[0][0], {"checkpoint": "other"})
            self.assertEqual(manifest, stored)

    def test_schedule_preserves_selection_seeds_and_records_dispatch_order(self):
        from benchmarks.libero import evaluate

        args = evaluate.parse_args([
            "evaluate", "--output", "unused", "--episodes", "2", "--sim-workers", "4",
            "--suites", "libero_object", "libero_10", "libero_spatial", "--tasks", "2", "0",
            "--max-steps", "libero_object=600", "libero_10=600", "libero_spatial=600",
        ])
        original = deepcopy(args)
        selected = [(s, t) for s in args.suites for t in args.tasks]
        config = build_eval_config(args.episodes, protocol)
        with patch.object(evaluate, "runtime_metadata", return_value={}):
            manifest = evaluate.create_manifest(args, {}, config)
        self.assertEqual(manifest["seed"], 42)
        schedule = manifest["task_schedule"]
        self.assertEqual(schedule["strategy"], "cli_order")
        queued = [(t["suite"], t["task_id"]) for t in schedule["tasks"]]
        self.assertEqual(queued, selected)
        self.assertEqual([protocol.task_seed(manifest["seed"], s, t) for s, t in queued], [54, 52, 74, 72, 44, 42])
        self.assertEqual(args, original)

        args.sim_workers = 1
        self.assertEqual([(t["suite"], t["task_id"]) for t in evaluate.task_schedule(args)], selected)
        args.sim_workers = 4
        args.suites = ["libero_object", "libero_spatial"]
        self.assertEqual(evaluate.task_schedule(args), [t for t in schedule["tasks"] if t["suite"] != "libero_10"])

    def test_episode_init_order_settle_mode_success_and_horizon(self):
        # All three entrypoints use the same rollout; exercise each protocol.
        for settings, env_seed in ((protocol, None), (plus_protocol, 42), (pro_protocol, 7)):
            with self.subTest(protocol=settings.__name__):
                self.check_rollout(settings, env_seed)

    def check_rollout(self, settings, env_seed):
        # Exercise the production protocol so a zero-gripper regression is caught.
        config = build_eval_config(4, settings)
        config.eval.max_steps = 3
        task = SimpleNamespace(problem_folder="unused", bddl_file="task.bddl")
        env, policy = Mock(), Mock()
        state_indices, control_steps, settle_steps = [], [], []
        policy.get_action.return_value = [.3, -.2, 1.2, .2, -.3, 1.4, -1.]

        def reset():
            if env_seed is not None:
                env.seed.assert_called_once_with(env_seed)
            # Mimic hard_reset recreating the robot/controller each episode.
            env.env.robots = [SimpleNamespace(controller=SimpleNamespace(use_delta=True))]
            control_steps.append(0)
            settle_steps.append(0)

        def set_init_state(state):
            self.assertEqual(env.reset.call_count, len(state_indices) + 1)
            state_indices.append(int(state))
            return {"observation": 0}

        def step(action):
            if env.env.robots[0].controller.use_delta:
                np.testing.assert_array_equal(action, [0., 0., 0., 0., 0., 0., -1.])
                settle_steps[-1] += 1
                # Settle done signals are ignored, as in the upstream metric.
                return {"observation": settle_steps[-1]}, 0., True, {}
            self.assertEqual(settle_steps[-1], 10)
            np.testing.assert_allclose(action, policy.get_action.return_value)
            control_steps[-1] += 1
            success_step = [2, None, 1, 3][len(control_steps) - 1]
            return {"observation": 10 + control_steps[-1]}, 0., control_steps[-1] == success_step, {}

        env.reset.side_effect = reset
        env.set_init_state.side_effect = set_init_state
        env.step.side_effect = step
        with patch("libero.libero.envs.OffScreenRenderEnv", return_value=env) as constructor:
            success_steps = evaluate_episodes(config, policy, task, np.array([10, 20]), env_seed)

        self.assertEqual(constructor.call_args.kwargs["camera_heights"], settings.RENDER_SIZE)
        if env_seed is None:
            env.seed.assert_not_called()
        self.assertEqual(success_steps, [2, None, 1, 3])
        self.assertEqual(state_indices, [10, 20, 10, 20])
        self.assertEqual(control_steps, [2, 3, 1, 3])
        self.assertEqual(settle_steps, [10, 10, 10, 10])
        self.assertEqual(policy.reset.call_count, 4)
        self.assertEqual([call.args[0]["observation"] for call in policy.get_action.call_args_list],
                         [10, 11, 10, 11, 12, 10, 10, 11, 12])
        env.close.assert_called_once()

    def test_simulator_errors_propagate_and_close_the_env(self):
        config = build_eval_config(1, protocol)
        config.eval.max_steps = 3
        task = SimpleNamespace(problem_folder="unused", bddl_file="task.bddl")
        env = Mock()
        env.env.robots = [SimpleNamespace(controller=SimpleNamespace(use_delta=True))]
        env.step.side_effect = RuntimeError("simulator failure")
        with patch("libero.libero.envs.OffScreenRenderEnv", return_value=env):
            with self.assertRaisesRegex(RuntimeError, "simulator failure"):
                evaluate_episodes(config, Mock(), task, np.array([10]))
        env.close.assert_called_once()

    def test_incomplete_or_duplicate_results_cannot_be_scored(self):
        row = dict(suite="libero_spatial", task_id=0, episodes=1,
                   successes=1, success_rate=1.0, max_steps=800, success_steps=[1])
        manifest = {"mode": "smoke", "status": "completed", "formal_release_score": False,
                    "suites": ["libero_spatial"], "tasks": [0], "config": {"eval": {"n_eval": 1}},
                    "protocol": "native absolute", "control_mode": "absolute",
                    "max_steps_by_suite": {"libero_spatial": 800}, "results": [row]}
        self.assertNotIn("formal_release_score", summarize(manifest))
        self.assertEqual(summarize(manifest)["control_mode"], "absolute")
        for change in (dict(status="failed"), dict(results=[]), dict(results=[row, row]),
                       dict(results=[dict(row, max_steps=600)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(dict(manifest, **change))



if __name__ == "__main__":
    unittest.main()
