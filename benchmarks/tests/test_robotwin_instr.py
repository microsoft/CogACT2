"""Check the RoboTwin-Instr adapter, exact-seed failures and macro scoring with CPU fixtures."""
import copy
from contextlib import closing
from dataclasses import make_dataclass
from importlib import import_module
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.robotwin import adapter as robotwin
from benchmarks.robotwin_instr import adapter, evaluate, protocol
from benchmarks.robotwin_instr.setup import runtime
from benchmarks.robotwin_instr.summarize import summarize
from cogact.inference.provenance import sha256
from benchmarks.provenance import write_json
from benchmarks.tests.test_robotwin import observation, prediction


def native_observation():
    obs = observation()
    raw = dict(observation={}, endpose={})
    for native, name in zip(adapter.CAMERAS, ("cam_head", "cam_left_wrist", "cam_right_wrist")):
        camera = obs["vision"][name]
        raw["observation"][native] = dict(rgb=camera["color"], intrinsic_cv=camera["intrinsic_matrix"],
                                         extrinsic_cv=camera["extrinsics_matrix"])
    for arm in ("left", "right"):
        raw["endpose"][arm + "_endpose"] = obs["state"][arm + "_ee_pose"]
        raw["endpose"][arm + "_gripper"] = obs["state"][arm + "_ee_joint_state"][0]
    return raw




class RuntimeCheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = runtime.source_paths(self.root)
        self.paths["robotwin"].mkdir(parents=True)
        script = self.paths["robotwin_instr"] / "scripts/_task_bridge.py"
        script.parent.mkdir(parents=True)
        # Reproduce upstream's real cross-process, nonblocking directory lock.
        script.write_text(textwrap.dedent('''\
            import fcntl
            import os
            from pathlib import Path
            import sys
            import time
            target = Path(sys.argv[sys.argv.index("--robotwin-dir") + 1])
            runtime = target.parents[2]
            fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (runtime / "invalid").exists():
                sys.exit(7)
            time.sleep(0.1)
            with (runtime / "checks.log").open("a") as log:
                log.write("checked\\n")
            os.close(fd)
        '''))

    def test_concurrent_installation_audits_share_runtime_without_lock_errors(self):
        context = mp.get_context("fork")
        barrier = context.Barrier(4)
        def check():
            barrier.wait(timeout=10)
            runtime._check_bridge(self.paths)
        processes = [context.Process(target=check) for _ in range(4)]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=10)
            self.assertEqual([p.exitcode for p in processes], [0] * 4)
            self.assertEqual((self.root / "checks.log").read_text().splitlines(), ["checked"] * 4)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)

    def test_invalid_bridge_still_fails_and_releases_the_waiting_lock(self):
        invalid = self.root / "invalid"
        invalid.touch()
        with self.assertRaises(subprocess.CalledProcessError) as error:
            runtime._check_bridge(self.paths)
        self.assertEqual(error.exception.returncode, 7)
        invalid.unlink()
        runtime._check_bridge(self.paths)
        self.assertEqual((self.root / "checks.log").read_text(), "checked\n")


class AdapterTests(unittest.TestCase):
    def test_native_mapping_matches_audited_xpl_payload_and_actions(self):
        expected = observation()
        converted = adapter.observation(native_observation(), expected["instruction"])
        self.assertEqual(robotwin.model_input(converted, converted["vision"]["cam_head"], 42),
                         robotwin.model_input(expected, expected["vision"]["cam_head"], 42))
        action = adapter.action_vector(robotwin.model_actions(prediction(), 20)[0])
        np.testing.assert_allclose(action, np.r_[expected["state"]["left_ee_pose"], .3,
                                                 expected["state"]["right_ee_pose"], 1], atol=1e-7)

    def test_model_protocol_does_not_pin_the_historical_checkpoint(self):
        self.assertFalse(hasattr(protocol, "CHECKPOINT_PIN"))
        self.assertNotIn("checkpoint", protocol.EXPECTED_MODEL_CONFIG)
        self.assertEqual(protocol.MODEL_OPTIONS["cfg_baseline"], "visual_only")
        self.assertEqual(protocol.MODEL_OPTIONS["cfg_scale"], 1.5)
        self.assertEqual((protocol.ROBOT_CHUNK_SIZE, protocol.EXECUTE_STEPS), (30, 20))
        self.assertTrue(protocol.EXPECTED_MODEL_CONFIG["ema"])


class ExpertSetupTests(unittest.TestCase):
    def test_successful_plan_with_failed_task_check_still_enters_policy_setup(self):
        # Sequence 100022: the planner succeeded, but the expert did not stack
        # the blocks. The legacy entry still resets this seed for the model.
        env = SimpleNamespace(mode="green>red>blue", plan_success=True, step_lim=1200,
                              setup_demo=Mock(), play_once=Mock(return_value={"info": {}}),
                              close_env=Mock(), check_success=Mock(return_value=False),
                              set_instruction=Mock(), get_obs=Mock(return_value="observation"))
        record = {"mode": env.mode}
        with patch.multiple(adapter.native, episode_mode=lambda task, env: env.mode,
                            instruction_for=Mock(return_value="Stack green, red, blue.")):
            result = adapter.setup_episode(env, {}, "stack_sequence", 100022, "unseen", record)
        self.assertEqual(result, ("Stack green, red, blue.", "observation"))
        self.assertEqual([c.kwargs["seed"] for c in env.setup_demo.call_args_list], [100022, 100022])
        env.play_once.assert_called_once()
        env.close_env.assert_called_once()
        env.check_success.assert_not_called()
        self.assertTrue(record["expert_completed"])
        self.assertTrue(record["expert_plan_success"])
        self.assertNotIn("oracle_success", record)

    def test_negative_expert_plan_still_resets_same_seed_without_calling_pair_checker(self):
        info = {"info": {"{A}": "red block"}}
        env = SimpleNamespace(mode="color:red", plan_success=False, step_lim=400,
                              setup_demo=Mock(), play_once=Mock(return_value=info), close_env=Mock(),
                              check_success=Mock(side_effect=AssertionError("Must not qualify the expert")),
                              set_instruction=Mock(), get_obs=Mock(return_value="observation"))
        instruction = Mock(return_value="Lift the red block.")
        with patch.multiple(adapter.native, episode_mode=lambda task, env: env.mode,
                            instruction_for=instruction):
            record = {"mode": "color:red"}
            result = adapter.setup_episode(env, {}, "attribute_select", 100000, "unseen", record)
            self.assertEqual(result, ("Lift the red block.", "observation"))
            self.assertEqual([c.kwargs["seed"] for c in env.setup_demo.call_args_list], [100000, 100000])
            env.play_once.assert_called_once()
            env.close_env.assert_called_once()
            env.check_success.assert_not_called()
            self.assertTrue(record["expert_completed"])
            self.assertFalse(record["expert_plan_success"])
            self.assertNotIn("oracle_success", record)
            instruction.assert_called_once_with("attribute_select", info, "unseen", 100000)
            env.play_once.side_effect = RuntimeError("Expert crashed")
            with self.assertRaisesRegex(RuntimeError, "Expert crashed"):
                adapter.setup_episode(env, {}, "attribute_select", 100000, "unseen",
                                      {"mode": "color:red"})
            self.assertEqual(env.get_obs.call_count, 1)  # No policy reset on an exception.


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.raw = native_observation()
        self.env = SimpleNamespace(step_lim=5, take_action_cnt=0, eval_success=False,
                                   get_obs=lambda: self.raw, check_success=lambda: False,
                                   close_env=Mock())
        self.vectors = []
        def take_action(action, action_type):
            self.assertEqual(action_type, "ee")
            self.vectors.append(action.copy())
            self.env.take_action_cnt += 1
        self.env.take_action = take_action
        self.client = Mock()
        self.client.predict.return_value = prediction()
        self.model = adapter.Model(self.client, execute_steps=2)
        self.spec = dict(task="press_lift_stapler", task_config="demo_clean", step_limit=5)
        self.episode = dict(task=self.spec["task"], seed=110000, mode="press", block=0)
        def setup(env, config, task, seed, split, record, recorder=None):
            record.update(expert_completed=True, expert_plan_success=False,
                          instruction="Press down on the stapler.", step_limit=5)
            return record["instruction"], self.raw
        def finalize(env, record):
            record["status"] = "success" if record["success"] else "failure"
        self.upstream = SimpleNamespace(setup_episode=Mock(side_effect=setup),
                                        finalize_episode_success=Mock(side_effect=finalize))
        patcher = patch.object(evaluate, "native", self.upstream)
        patcher.start()
        self.addCleanup(patcher.stop)
        setup_patch = patch.object(adapter, "setup_episode", self.upstream.setup_episode)
        setup_patch.start()
        self.addCleanup(setup_patch.stop)

    def run_episode(self):
        return evaluate.rollout(self.env, {}, self.model, self.spec, self.episode, self.directory)

    def test_failure_retained_dense_history_execution_prefix_and_budget(self):
        record = self.run_episode()
        self.assertEqual((record["status"], record["action_calls"], record["chunks"]), ("failure", 5, 3))
        self.assertIsNone(record["success_step"])
        self.assertEqual(len(self.model.history), 6)  # initial plus each executed target
        self.assertEqual([call.args[0]["seed"] for call in self.client.predict.call_args_list],
                         [robotwin.sampling_seed(110000, chunk) for chunk in range(3)])
        self.env.close_env.assert_called_once()
        self.assertEqual([p.name for p in self.directory.iterdir()], ["seed-110000.json"])
        self.assertEqual(json.loads((self.directory / "seed-110000.json").read_text()), record)
        self.assertEqual(len(self.vectors), 5)

    def test_public_rollout_does_not_call_optional_signal_probe(self):
        self.env.eval_signals = Mock(side_effect=RuntimeError("Optional probe unavailable"))
        record = self.run_episode()
        self.assertEqual(record["status"], "failure")
        self.env.eval_signals.assert_not_called()
        self.assertNotIn("signals", record)

    def test_early_success_stops_mid_chunk_and_records_step(self):
        self.env.check_success = lambda: self.env.take_action_cnt == 3
        record = self.run_episode()
        self.assertEqual((record["status"], record["success_step"], record["chunks"]), ("success", 3, 2))
        self.upstream.finalize_episode_success.assert_called_once()

    def test_attribute_keeps_native_policy_checker_after_expert_initialization(self):
        self.spec["task"] = "attribute_select"
        self.episode.update(task="attribute_select", seed=100000, mode="color:red")
        native_check = self.env.check_success
        self.env._raw_success = Mock(return_value=False)
        record = self.run_episode()
        self.upstream.setup_episode.assert_called_once()
        env, config, task, seed, split, result, recorder = self.upstream.setup_episode.call_args.args
        self.assertIs(env, self.env)
        self.assertEqual((task, seed, split), ("attribute_select", 100000, "unseen"))
        self.assertIs(result, record)
        self.assertIsNone(recorder)
        self.assertTrue(record["expert_completed"])
        self.assertFalse(record["expert_plan_success"])
        self.assertEqual(record["instruction"], "Press down on the stapler.")  # Upstream fixture text.
        self.assertIs(self.env.check_success, native_check)
        self.env._raw_success.assert_not_called()

    def test_attribute_pair_errors_are_not_cached_or_scored(self):
        # Import the real checker with only the simulator dependencies stubbed.
        package = "benchmarks.robotwin_instr.task_suite.tasks.envs"
        render = SimpleNamespace()
        with patch.dict(sys.modules, {
            f"{package}._base_task": SimpleNamespace(Base_Task=object),
            f"{package}._GLOBAL_CONFIGS": SimpleNamespace(),
            f"{package}.utils": SimpleNamespace(),
            "sapien": SimpleNamespace(render=render), "sapien.render": render,
        }):
            attribute_select = import_module(f"{package}.attribute_select").attribute_select

        task = attribute_select()
        task._seed = 100000
        task._demo_kwargs = {"seed": task._seed}
        task._raw_success = Mock(return_value=True)
        self.spec["task"] = "attribute_select"
        self.episode.update(task="attribute_select", seed=task._seed, mode="color:red")
        self.env.check_success = task.check_success
        methods = ("setup_demo", "play_once", "_raw_success", "close_env")
        for stage in methods:
            partner = {name: Mock() for name in methods}
            partner[stage].side_effect = RuntimeError(f"error in {stage}")
            with self.subTest(stage=stage), patch.multiple(attribute_select, **partner):
                self.env.take_action_cnt = 0
                record = self.run_episode()
                self.assertEqual(record["status"], "error")
                self.assertEqual(record["error"]["message"], f"error in {stage}")
                self.assertEqual(task._pair_ok, {})
                partner["close_env"].assert_called_once()

        for verdict in (False, True):
            partner = {name: Mock() for name in methods}
            partner["_raw_success"].return_value = verdict
            with self.subTest(verdict=verdict), patch.multiple(attribute_select, _pair_ok={}, **partner):
                for seed in (100000, 100001):
                    task._seed = seed
                    self.assertIs(task.check_success(), verdict)
                self.assertEqual(task._pair_ok, {50000: verdict})
                partner["setup_demo"].assert_called_once_with(seed=100001)
                partner["play_once"].assert_called_once()
                partner["close_env"].assert_called_once()

    def test_expert_exception_is_not_a_policy_failure_or_seed_replacement(self):
        self.upstream.setup_episode.side_effect = RuntimeError("Expert runtime error")
        record = self.run_episode()
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["error"]["stage"], "episode_setup")
        self.assertEqual(record["seed"], 110000)
        self.client.predict.assert_not_called()
        self.upstream.setup_episode.assert_called_once()
        self.upstream.finalize_episode_success.assert_not_called()
        self.env.close_env.assert_called_once()

    def test_inference_error_and_nonadvancing_sim_do_not_publish_scores(self):
        self.client.predict.side_effect = RuntimeError("server disconnected")
        self.assertEqual(self.run_episode()["error"]["stage"], "inference")
        self.client.predict.side_effect = None
        self.env.take_action = lambda *a, **k: None
        self.assertEqual(self.run_episode()["error"]["stage"], "action_execution")

    def test_cleanup_error_invalidates_success(self):
        self.env.check_success = lambda: True
        self.env.close_env.side_effect = RuntimeError("close failed")
        record = self.run_episode()
        self.assertEqual(record["status"], "error")
        self.assertIn("environment_close_error", record)


class DefaultSelectionTests(unittest.TestCase):
    def test_bundled_suites_have_complete_blocks_and_matching_seed_prefixes(self):
        extended, tasks = evaluate.catalog()
        original, original_tasks = evaluate.catalog(suite="20-blocks")
        self.assertEqual(tasks, original_tasks)
        for specs, blocks, episodes in ((extended, 600, 2300), (original, 120, 460)):
            queue = evaluate.block_queue(specs)
            self.assertEqual(len(queue), blocks)
            self.assertEqual(sum(len(block["episodes"]) for block in queue), episodes)
        for task, large, small in zip(tasks, extended, original):
            with self.subTest(task=task):
                self.assertEqual(large["block_ids"], list(range(100)))
                self.assertEqual(small["block_ids"], list(range(20)))
                self.assertEqual(large["episodes"][:len(small["episodes"])], small["episodes"])
        for suite, limit in (("100-blocks", 100), ("20-blocks", 20)):
            with self.subTest(suite=suite), self.assertRaisesRegex(ValueError, f"between 1 and {limit}"):
                evaluate.catalog(suite=suite, blocks=limit + 1)

    def test_default_and_explicit_block_orders_reach_dispatch_and_summary(self):
        seed_record = make_dataclass("Seed", ["task", "seed", "mode"])
        tasks = ["press_lift_stapler", "arm_select"]
        modes = ["first", "second"]
        modules = {
            "seed_contracts": SimpleNamespace(
                IF_SEED_CONTRACTS={task: SimpleNamespace(block_size=2, modes=modes) for task in tasks},
                describe_seed=lambda task, seed: seed_record(task, seed, modes[seed % 2]),
                validate_active_seeds=Mock()),
            "seed_manifest": SimpleNamespace(
                load_manifest=lambda path: json.loads(path.read_text()),
                manifest_sha256=lambda manifest: manifest["task"]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suite, blocks in protocol.SUITE_BLOCKS.items():
                manifests = root / "seed-manifests" / suite
                manifests.mkdir(parents=True)
                write_json(manifests / "suite.yml", dict(
                    release=suite, blocks_per_task=blocks, instruction_type="unseen",
                    tasks=[dict(task=task, task_config="demo_clean", manifest=f"{task}.json",
                                manifest_sha256=task, action_limit=5) for task in tasks]))
                for task in tasks:
                    write_json(manifests / f"{task}.json", dict(task=task, task_config="demo_clean",
                                                               seeds=list(range(blocks * len(modes)))))

            def complete(args, queue, recorder_factory=None):
                for spec in queue:
                    dispatched.append((spec["task"], spec["block"]))
                    records = {}
                    directory = args.output / spec["task"]
                    directory.mkdir(exist_ok=True)
                    for ep in spec["episodes"]:
                        name = f"{spec['task']}/seed-{ep['seed']}.json"
                        row = dict(ep, task_config=spec["task_config"], status="success", success=True,
                                   expert_mode="initialize_only", expert_completed=True, expert_plan_success=False,
                                   step_limit=5, action_calls=1, success_step=1,
                                   instruction_type="unseen", instruction="Do it.")
                        write_json(args.output / name, row)
                        records[name] = sha256(args.output / name)
                    yield dict(model={"checkpoint": "fixture"}, records=records)

            explicit = [(tasks[1], 99), (tasks[0], 1), (tasks[1], 0)]
            keys = [f"{task}:{block}" for task, block in explicit]
            cases = [
                ("smoke", [], [(tasks[0], 0)]),
                ("evaluate", [], [(task, block) for task in tasks for block in range(100)]),
                ("evaluate", ["--suite", "20-blocks"], [(task, block) for task in tasks for block in range(20)]),
                ("evaluate", ["--blocks", "20"], [(task, block) for task in tasks for block in range(20)]),
                ("evaluate", ["--tasks", *reversed(tasks), "--blocks", "2", "--sim-workers", "4"],
                 [(task, block) for task in reversed(tasks) for block in range(2)]),
                ("evaluate", ["--block-keys", *keys], explicit),
                ("evaluate", ["--block-keys", *keys, "--sim-workers", "4"], explicit),
            ]
            for index, (mode, options, expected) in enumerate(cases):
                output = root / f"run-{index}"
                dispatched = []
                with self.subTest(mode=mode, options=options), patch.multiple(evaluate, **modules), \
                        patch.object(evaluate, "TASK_SUITE_DIR", root), \
                        patch.object(evaluate, "validate_runtime", return_value={"versions": {}}), \
                        patch.object(evaluate, "runtime_metadata", return_value={}), \
                        patch.object(evaluate, "ModelClient") as client, \
                        patch.object(evaluate, "block_results", side_effect=complete):
                    client.return_value.__enter__.return_value.metadata = {"checkpoint": "fixture"}
                    manifest = evaluate.main([mode, "--runtime", str(root), "--output", str(output), *options])
                self.assertEqual(dispatched, expected)
                self.assertEqual(manifest["block_schedule"], [f"{t}:{b}" for t, b in expected])
                for spec in manifest["tasks"]:
                    blocks = sorted(b for t, b in expected if t == spec["task"])
                    self.assertEqual(spec["block_ids"], blocks)
                    self.assertEqual([ep["seed"] for ep in spec["episodes"]],
                                     [2 * b + i for b in blocks for i in range(2)])
                score = summarize(output / "manifest.json")
                self.assertEqual(score["episodes"], 2 * len(expected))
                self.assertEqual(score["selected_task_mean"], 1)
                suite = options[options.index("--suite") + 1] if "--suite" in options else "100-blocks"
                self.assertEqual(manifest["suite"], suite)
                self.assertEqual(score["suite"], suite)
                self.assertEqual(score["full_suite"], len(expected) == len(tasks) * protocol.SUITE_BLOCKS[suite])
                if suite == "20-blocks":
                    del manifest["suite"]
                    write_json(output / "manifest.json", manifest)
                    self.assertEqual(summarize(output / "manifest.json"), score)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = dict(benchmark="robotwin-instr", status="complete", blocks=1, full_suite=False,
                             suite_tasks=["a", "b", "c", "d", "e", "f"],
                             instruction_type="unseen", expert_mode="initialize_only", results={}, tasks=[])
        # Success on a 2-mode task, failure on an 8-mode task: macro=50%, pooled=20%.
        for task, count, success in (("a", 2, True), ("b", 8, False)):
            (self.root / task).mkdir()
            spec = dict(task=task, task_config="demo_clean", blocks=1, block_ids=[0], step_limit=5,
                        modes=[str(i) for i in range(count)], episodes=[])
            for seed in range(count):
                episode = dict(task=task, seed=seed, mode=str(seed), block=0)
                spec["episodes"].append(episode)
                row = dict(episode, task_config="demo_clean", status="success" if success else "failure",
                           success=success, expert_mode="initialize_only", expert_completed=True,
                           expert_plan_success=False, step_limit=5, action_calls=5,
                           success_step=5 if success else None, instruction_type="unseen", instruction="Do it.")
                path = self.root / task / f"seed-{seed}.json"
                write_json(path, row)
                self.manifest["results"][f"{task}/seed-{seed}.json"] = sha256(path)
            self.manifest["tasks"].append(spec)

    def score(self):
        write_json(self.root / "manifest.json", self.manifest)
        return summarize(self.root / "manifest.json")

    def test_macro_not_pooled_and_partial_scope_not_official_overall(self):
        result = self.score()
        self.assertEqual(result["selected_task_mean"], .5)
        self.assertEqual(result["pooled_episode_success_rate"], .2)
        self.assertIsNone(result["overall_success_rate"])

    def test_missing_episodes_tampering_and_incomplete_run_rejected(self):
        good = copy.deepcopy(self.manifest)
        self.manifest["results"].pop("a/seed-0.json")
        with self.assertRaises(ValueError):
            self.score()
        self.manifest = copy.deepcopy(good)
        self.manifest["status"] = "error"
        with self.assertRaises(ValueError):
            self.score()
        self.manifest = good
        (self.root / "a/seed-0.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.score()

    def test_mode_errors_and_oracle_errors_rejected_even_with_matching_hash(self):
        path = self.root / "a/seed-0.json"
        row = json.loads(path.read_text())
        for bad in (dict(row, mode="wrong"), dict(row, expert_completed=False), dict(row, status="error")):
            write_json(path, bad)
            self.manifest["results"]["a/seed-0.json"] = sha256(path)
            with self.assertRaises(ValueError):
                self.score()


    def test_rejects_archived_protocol_and_retry_results(self):
        for change in ({"expert_mode": "qualification"}, {"expert_mode": None},
                       {"expert_attempt_limit": 2}, {"expert_attempt_limit": True},
                       {"oracle_failures": {"old-attempt": "hash"}}):
            original = copy.deepcopy(self.manifest)
            self.manifest.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.score()
            self.manifest = original

    def test_initialization_mode_counts_policy_results_after_negative_expert_plans(self):
        self.manifest["expert_mode"] = "initialize_only"
        for name in self.manifest["results"]:
            path = self.root / name
            row = json.loads(path.read_text())
            row.update(expert_mode="initialize_only", expert_completed=True, expert_plan_success=False)
            write_json(path, row)
            self.manifest["results"][name] = sha256(path)
        self.assertEqual(self.score()["selected_task_mean"], .5)
        path = self.root / "a/seed-0.json"
        row = json.loads(path.read_text())
        for change in ({"expert_completed": False}, {"expert_mode": "qualification"},
                       {"status": "error"}, {"expert_plan_success": None}):
            write_json(path, dict(row, **change))
            self.manifest["results"]["a/seed-0.json"] = sha256(path)
            with self.assertRaises(ValueError):
                self.score()


class ExpertFailureTests(unittest.TestCase):

    def run_blocks(self, output, sim_workers, error_stage="episode_setup"):
        args = SimpleNamespace(runtime=output, output=output, server="unused", sim_workers=sim_workers,
                               execute_steps=20)
        queue = [dict(task="arm", task_config="demo_clean", block=block,
                      episodes=[dict(task="arm", seed=3*block+i, block=block, mode=str(i)) for i in range(3)])
                 for block in range(2)]
        def fake_rollout(env, config, model, spec, episode, directory, recorder_factory=None):
            row = dict(episode, status="failure" if episode["mode"] == "1" else "success")
            if episode["mode"] == "2":
                row.update(status="error", error=dict(stage=error_stage, type="RuntimeError",
                                                      message="Runtime failed"))
            with (output / f"events-{spec['block']}.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(row, pid=os.getpid())) + "\n")
            write_json(directory / f"seed-{episode['seed']}.json", row)
            return row
        context = mp.get_context("fork")
        with patch.object(evaluate.mp, "get_context", return_value=context), \
                patch.object(evaluate.native, "load_task", return_value=(object(), {})), \
                patch.object(evaluate, "ModelClient") as client, \
                patch.object(evaluate, "rollout", side_effect=fake_rollout), \
                closing(evaluate.block_results(args, queue)) as results:
            client.return_value.__enter__.return_value.metadata = {"checkpoint": "same"}
            for result in results:
                yield result

    def test_real_errors_stop_without_retrying_or_discarding_completed_prefix(self):
        for stage in ("episode_setup", "inference"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                results = []
                with self.assertRaisesRegex(RuntimeError, "evaluation error"):
                    results.extend(self.run_blocks(output, sim_workers=1, error_stage=stage))
                self.assertEqual(len(results), 1)
                self.assertEqual(set(results[0]["records"]), {"arm/seed-0.json", "arm/seed-1.json"})
                events = (output / "events-0.jsonl").read_text().splitlines()
                self.assertEqual(len(events), 3)
                self.assertTrue((output / "arm/seed-2.json").exists())
                self.assertFalse((output / "events-1.jsonl").exists())


class SchedulingTests(unittest.TestCase):
    def test_every_block_has_a_fresh_non_daemon_process(self):
        # Fork lets the test replace GPU work; production explicitly uses spawn.
        context = mp.get_context("fork")
        def probe(work, recorder_factory=None):
            child = context.Process(target=lambda: None)
            child.start()
            child.join()
            return dict(pid=os.getpid(), daemon=mp.current_process().daemon, child_exit=child.exitcode)
        with patch.object(evaluate.mp, "get_context", return_value=context) as selected, \
                patch.object(evaluate, "run_block", side_effect=probe), \
                closing(evaluate.block_results(SimpleNamespace(sim_workers=1), [1, 2, 3])) as results:
            rows = list(results)
        selected.assert_called_once_with("spawn")
        self.assertEqual(len({r["pid"] for r in rows}), 3)
        self.assertTrue(all(not r["daemon"] and r["child_exit"] == 0 for r in rows))

    def test_crashed_sim_reports_error_instead_of_waiting_for_a_lost_block(self):
        context = mp.get_context("fork")
        with patch.object(evaluate.mp, "get_context", return_value=context), \
                patch.object(evaluate, "run_block", side_effect=lambda work, recorder_factory=None: os._exit(9)), \
                closing(evaluate.block_results(SimpleNamespace(sim_workers=1), [1])) as results:
            with self.assertRaisesRegex(RuntimeError, "without a block result"):
                list(results)

    def test_block_queue_preserves_catalog_order_and_complete_pairs(self):
        specs = []
        for task, modes, limit in (("arm", ["left", "right"], 400),
                                   ("attribute", ["color:red", "color:blue", "size:big", "size:small"], 400)):
            specs.append(dict(task=task, modes=modes, blocks=2, step_limit=limit,
                              episodes=[dict(task=task, block=block, mode=mode, seed=100 + block * len(modes) + i)
                                        for block in range(2) for i, mode in enumerate(modes)]))
        _, queue = evaluate.plan_blocks(specs)
        self.assertEqual(evaluate.block_queue(specs, sim_workers=4), queue)
        self.assertEqual([(b["task"], b["block"]) for b in queue],
                         [("arm", 0), ("arm", 1), ("attribute", 0), ("attribute", 1)])
        for spec in specs:
            self.assertEqual([ep for b in queue if b["task"] == spec["task"] for ep in b["episodes"]],
                             spec["episodes"])
        specs[0]["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            evaluate.plan_blocks(specs)

    def test_one_task_can_use_two_sim_slots_without_splitting_blocks(self):
        context = mp.get_context("fork")
        barrier = context.Barrier(2)
        def probe(work, recorder_factory=None):
            _, spec = work
            barrier.wait(timeout=5)  # Proves different blocks of one task overlap.
            return dict(task=spec["task"], block=spec["block"], seeds=spec["seeds"])
        queue = [dict(task="arm", block=b, seeds=[2*b, 2*b+1]) for b in range(4)]
        with patch.object(evaluate.mp, "get_context", return_value=context), \
                patch.object(evaluate, "run_block", side_effect=probe), \
                closing(evaluate.block_results(SimpleNamespace(sim_workers=2), queue)) as results:
            rows = list(results)
        self.assertEqual(sorted(rows, key=lambda row: row["block"]), queue)

    def test_blocks_of_one_task_keep_separate_logs_and_all_episode_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(runtime=Path(tmp), output=Path(tmp), server="unused",
                                   execute_steps=20)
            loader = Mock(return_value=(object(), {}))
            def episode_result(env, config, model, spec, episode, directory, recorder_factory=None):
                row = dict(episode, status="success")
                write_json(directory / f"seed-{episode['seed']}.json", row)
                return row
            artifacts = {}
            with patch.object(evaluate.native, "load_task", loader), \
                    patch.object(evaluate, "ModelClient") as client, \
                    patch.object(evaluate, "rollout", side_effect=episode_result):
                client.return_value.__enter__.return_value.metadata = {"checkpoint": "same"}
                for block in range(2):
                    spec = dict(task="arm", task_config="demo_clean_arm_select", block=block,
                                episodes=[dict(seed=2*block+i, block=block) for i in range(2)])
                    result = evaluate.run_block((args, spec))
                    artifacts.update(result["records"])
                self.assertEqual([call.args[4]["seed"] for call in evaluate.rollout.call_args_list], [0, 1, 2, 3])
            self.assertEqual(set(artifacts), {f"arm/seed-{i}.json" for i in range(4)})
            for name, digest in artifacts.items():
                self.assertEqual(digest, sha256(Path(tmp) / name))
            for block in range(2):
                self.assertTrue((Path(tmp) / "arm" / f"block-{block:03d}.log").is_file())
                self.assertTrue((Path(tmp) / "arm" / f"block-{block:03d}-config.json").is_file())


if __name__ == "__main__":
    unittest.main()
