"""Pro-specific data, coverage and failure checks; rollout is tested by LIBERO."""
from copy import deepcopy
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.libero_common import dispatch
from benchmarks.libero_pro import evaluate, protocol
from benchmarks.libero_pro.setup.assets import asset_hashes, verify_asset
from benchmarks.libero_pro.summarize import summarize
from benchmarks.inference.provenance import sha256


def manifest_fixture():
    rows = []
    for suite, (base, dimension) in protocol.SUITES.items():
        for task in range(10):
            steps = [1] * 25 + [None] * 25
            rows.append(dict(suite=suite, base_suite=base, dimension=dimension, task_id=task,
                             episodes=50, successes=25, success_rate=.5, success_steps=steps,
                             init_rows=list(range(50)), max_steps=protocol.MAX_STEPS[base],
                             control_steps=25 + 25 * protocol.MAX_STEPS[base]))
    return dict(status="completed", mode="evaluate", formal_release_score=False,
                suites=list(protocol.SUITES), config={"eval": {"n_eval": 50}}, protocol="Pro",
                selected_tasks=[{k: row[k] for k in ("suite", "task_id")} for row in rows],
                max_steps_by_suite={s: protocol.MAX_STEPS[b] for s, (b, _) in protocol.SUITES.items()},
                dispatch_level="task", dispatch_units=len(rows), results=rows)


class ProTest(unittest.TestCase):
    def test_whole_task_dispatch_and_worker_cap(self):
        fixtures = {(row["suite"], row["task_id"]): row for row in manifest_fixture()["results"]}
        for options, count, workers in (
            ([], 160, 1),
            (["--dimensions", "Obj", "--suites", "libero_spatial", "--tasks", "0"], 1, 1),
            (["--sim-workers", "6", "--task-keys",
              "libero_spatial_lan:4", "libero_10_object:2", "libero_10_swap:7"], 3, 3),
        ):
            with self.subTest(tasks=count), tempfile.TemporaryDirectory() as temp:
                args = evaluate.parse_args(["evaluate", "--output", str(Path(temp) / "run"), *options])

                def complete(job):
                    config, selected = job
                    self.assertEqual(config.episodes, 50)
                    self.assertEqual(set(selected), {"suite", "task_id"})
                    return fixtures[selected["suite"], selected["task_id"]], {"checkpoint": "selected"}

                with patch.object(evaluate, "initialize_runtime", return_value={}), \
                     patch.object(evaluate, "runtime_metadata", return_value={}), \
                     patch.object(evaluate, "evaluate_task", side_effect=complete) as worker, \
                     patch.object(dispatch, "get_context") as context, \
                     redirect_stdout(io.StringIO()):
                    pool = context.return_value.Pool.return_value.__enter__.return_value
                    pool.imap_unordered.side_effect = lambda function, jobs: map(function, jobs)
                    manifest = evaluate.run(args)
                    self.assertEqual(worker.call_count, count)
                    dispatched = [call.args[0][1] for call in worker.call_args_list]
                    self.assertEqual(dispatched, args.selected_tasks)
                    self.assertEqual(manifest["selected_tasks"], dispatched)
                    if args.task_keys:
                        self.assertEqual([f"{row['suite']}:{row['task_id']}" for row in dispatched], args.task_keys)
                    if workers > 1:
                        context.assert_called_once_with("spawn")
                        context.return_value.Pool.assert_called_once_with(workers)
                    else:
                        context.assert_not_called()
                self.assertEqual((manifest["dispatch_level"], manifest["dispatch_units"], manifest["sim_workers"]),
                                 ("task", count, workers))
                self.assertEqual(summarize(manifest)["episodes"], count * 50)
                self.assertEqual({(r["suite"], r["task_id"]) for r in manifest["results"]},
                                 {(r["suite"], r["task_id"]) for r in args.selected_tasks})
                self.assertEqual(set(manifest["suites"]), {r["suite"] for r in args.selected_tasks})

    def test_task_job_keeps_ordered_init_rows_and_model_request_seeds(self):
        from benchmarks.libero_common import geometry as geometry_module, rollout as env_rollout

        args = evaluate.parse_args(["evaluate", "--output", "unused", "--episodes", "3"])
        selected = {"suite": "libero_spatial_lan", "task_id": 0}
        row = dict(selected, language="paraphrased task", max_steps=220)
        geometry = {
            "eef_to_controller": np.eye(3).tolist(), "intrinsics": [np.eye(3).tolist()] * 2,
        }
        obs = {"agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
               "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
               "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
               "robot0_gripper_qpos": np.zeros(2)}
        consumed = []

        def rollout(config, policy, task, states, env_seed):
            self.assertEqual(env_seed, 7)
            self.assertEqual(config.eval.n_eval, 3)
            consumed.append(states.tolist())
            for _ in states[:config.eval.n_eval]:
                policy.reset()
                policy.get_action(obs)
            return [1] * config.eval.n_eval

        with patch.object(evaluate, "initialize_runtime"), \
             patch.object(evaluate, "load_task", return_value=(object(), np.arange(50), row)), \
             patch.object(geometry_module, "calibration", return_value=geometry), \
             patch.object(env_rollout, "evaluate_episodes", side_effect=rollout), \
             patch("libero.lifelong.utils.control_seed") as control_seed, \
             patch("benchmarks.inference.inference.ModelClient") as connect:
            client = connect.return_value.__enter__.return_value
            client.metadata = {"checkpoint": "selected"}
            client.predict.return_value = {
                "action_type_info": {"needs_step_by_step": False}, "action": {
                    "ROBOT_RIGHT_TRANS": np.zeros((16, 3)).tolist(),
                    "ROBOT_RIGHT_ROT_MAT": [np.eye(3).tolist()] * 16,
                    "ROBOT_RIGHT_GRIPPER": [[0.]] * 16,
                },
            }
            task_row, _ = evaluate.evaluate_task((args, selected))
            task_seeds = [c.args[0]["seed"] for c in client.predict.call_args_list]
            # Sem/Spatial is canonical suite 8: task seed = 7 + 8 * 10 + 0.
            self.assertEqual(task_seeds, [87 * 10**9 + i * 100000 for i in range(3)])
            control_seed.assert_called_once_with(7)
        self.assertEqual(consumed, [list(range(50))])
        self.assertEqual(task_row["init_rows"], [0, 1, 2])
        self.assertEqual(task_row["episodes"], 3)

    def test_cli_protocol_and_no_wrapping(self):
        full = evaluate.parse_args(["evaluate", "--output", "unused"])
        self.assertEqual((full.episodes, full.seed, full.exec_steps), (50, 7, 8))
        self.assertEqual(full.sim_workers, 1)
        self.assertEqual(len(full.suites) * len(full.dimensions) * len(full.tasks) * full.episodes, 8000)
        for flag in ("--sim-workers", "--workers"):
            self.assertEqual(evaluate.parse_args(["evaluate", "--output", "unused", flag, "2"]).sim_workers, 2)
        smoke = evaluate.parse_args(["smoke", "--output", "unused"])
        self.assertEqual((smoke.dimensions, smoke.tasks, smoke.episodes), (["Obj"], [0], 1))
        for options in (["--episodes", "51"], ["--episodes", "0"], ["--tasks", "10"],
                        ["--tasks", "0", "0"], ["--dimensions", "Env"], ["--sim-workers", "0"],
                        ["--suites", "libero_spatial", "libero_spatial"], ["--exec-steps", "17"],
                        ["--task-keys", "libero_spatial:0"], ["--task-keys", "libero_spatial_object:10"],
                        ["--task-keys", "libero_spatial_object:-1"], ["--task-keys", "libero_spatial_object:x"],
                        ["--task-keys", "libero_spatial_object:0", "libero_spatial_object:00"],
                        ["--task-keys", "libero_spatial_object:0", "--tasks", "0"],
                        ["--task-keys", "libero_spatial_object:0", "--dimensions", "Obj"],
                        ["--task-keys", "libero_spatial_object:0", "--suites", "libero_spatial"],
                        ["--dispatch-level", "episode"], ["--dispatch-level", "task"]):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate.parse_args(["evaluate", "--output", "unused"] + options)

    def test_bddl_language_is_not_filename_language(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "put_the_bowl.bddl"
            path.write_text("(define (problem example) (:language position the vessel on the dish))")
            self.assertEqual(evaluate.bddl_instruction(path), "position the vessel on the dish")
            for value in ("(define (problem example))", "(define (:language) (:language two))"):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    evaluate.bddl_instruction(path)

    def test_all_asset_cells_are_pinned(self):
        hashes = asset_hashes()
        self.assertEqual(len(hashes), 320)
        for suite in protocol.SUITES:
            for folder in ("bddl_files", "init_files"):
                self.assertEqual(sum(p.startswith(folder + "/" + suite + "/") for p in hashes), 10)

    def test_hashes_precede_deserialization_and_states_are_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            task = SimpleNamespace(problem_folder="libero_spatial_lan", bddl_file="task.bddl",
                                   init_states_file="task.pruned_init", language="filename language", name="task")
            bddl = runtime / "perturbations/bddl_files/libero_spatial_lan/task.bddl"
            init = runtime / "perturbations/init_files/libero_spatial_lan/task.pruned_init"
            bddl.parent.mkdir(parents=True)
            init.parent.mkdir(parents=True)
            bddl.write_text("(define (problem example) (:language a paraphrased task))")
            suite = SimpleNamespace(n_tasks=10, get_task=lambda _: task)
            for states in (np.zeros((50, 45)), np.zeros((49, 45)), np.full((50, 45), np.nan)):
                torch.save(states, init)
                hashes = {str(p.relative_to(runtime / "perturbations")): sha256(p) for p in (bddl, init)}
                # An unselected task may be absent; the selected files still require exact hashes.
                hashes["init_files/unselected.init"] = "0" * 64
                with patch.object(evaluate, "asset_hashes", return_value=hashes), \
                     patch("libero.libero.benchmark.get_benchmark", return_value=lambda: suite):
                    if states.shape[0] == 50 and np.isfinite(states).all():
                        _, loaded, row = evaluate.load_task(runtime, "libero_spatial_lan", 0)
                        self.assertEqual(row["language"], "a paraphrased task")
                        np.testing.assert_array_equal(loaded, states)
                    else:
                        with self.assertRaisesRegex(ValueError, "50 finite"):
                            evaluate.load_task(runtime, "libero_spatial_lan", 0)
                    init.write_bytes(b"corrupt")
                    with patch("torch.load") as load, self.assertRaisesRegex(ValueError, "asset"):
                        evaluate.load_task(runtime, "libero_spatial_lan", 0)
                    load.assert_not_called()
            with self.assertRaises(ValueError):
                verify_asset(runtime / "missing", "0" * 64)

    def test_full_four_dimension_score_and_subset_label(self):
        manifest = manifest_fixture()
        result = summarize(manifest)
        self.assertTrue(result["full_coverage"])
        self.assertEqual((result["episodes"], result["successes"]), (8000, 4000))
        self.assertEqual(result["macro_success_rate_percent"], 50.)
        self.assertEqual(set(result["dimensions"]), {"Obj", "Pos", "Sem", "Task"})
        subset = deepcopy(manifest)
        subset["results"] = subset["results"][:1]
        subset["selected_tasks"] = subset["selected_tasks"][:1]
        subset["dispatch_units"] = 1
        self.assertFalse(summarize(subset)["full_coverage"])

    def test_bad_coverage_or_protocol_cannot_be_scored(self):
        manifest = manifest_fixture()
        for change in (dict(status="failed"), dict(mode="catalog"), dict(dispatch_level="episode"),
                       dict(dispatch_units=8000), dict(results=manifest["results"][:-1]),
                       dict(results=manifest["results"] + [manifest["results"][0]])):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                summarize(dict(manifest, **change))
        for change in (dict(dimension="Sem"), dict(init_rows=[0] * 50), dict(success_steps=[1] * 50),
                       dict(success_steps=[221] * 25 + [None] * 25), dict(max_steps=800)):
            bad = deepcopy(manifest)
            bad["results"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(bad)

    def test_worker_exception_persists_failed_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            args = evaluate.parse_args(["smoke", "--output", str(Path(temp) / "failed")])
            with patch.object(evaluate, "initialize_runtime", return_value={}), \
                 patch.object(evaluate, "runtime_metadata", return_value={}), \
                 patch.object(evaluate, "evaluate_task", side_effect=RuntimeError("sim failure")):
                with self.assertRaisesRegex(RuntimeError, "sim failure"):
                    evaluate.run(args)
            result = json.loads((args.output / "manifest.json").read_text())
            self.assertEqual(result["status"], "failed")
            with self.assertRaises(ValueError):
                summarize(result)

    def test_task_failure_preserves_completed_records_without_scoring(self):
        first, second = manifest_fixture()["results"][:2]
        model = {"checkpoint": "selected"}
        for outcome, error in (
            (RuntimeError("sim failure"), "sim failure"),
            ((second, {"checkpoint": "other"}), "Model identity changed"),
        ):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as temp:
                args = evaluate.parse_args([
                    "evaluate", "--output", str(Path(temp) / "failed"), "--sim-workers", "1",
                    "--dimensions", "Obj", "--suites", "libero_spatial", "--tasks", "0", "1",
                ])
                with patch.object(evaluate, "initialize_runtime", return_value={}), \
                     patch.object(evaluate, "runtime_metadata", return_value={}), \
                     patch.object(evaluate, "evaluate_task", side_effect=[(first, model), outcome]):
                    with self.assertRaisesRegex(RuntimeError, error):
                        evaluate.run(args)
                result = json.loads((args.output / "manifest.json").read_text())
                self.assertEqual((result["status"], result["dispatch_units"]), ("failed", 2))
                self.assertEqual(result["model"], model)
                self.assertEqual(result["results"], [first])
                lines = (args.output / "episodes.jsonl").read_text().splitlines()
                self.assertEqual([json.loads(line) for line in lines], [first])
                with self.assertRaises(ValueError):
                    summarize(result)


if __name__ == "__main__":
    unittest.main()
