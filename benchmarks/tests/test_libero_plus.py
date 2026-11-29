"""Plus coverage, seed identity and score-analysis contracts."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.libero_plus import protocol
from benchmarks.libero_plus.protocol import task_seed
from benchmarks.libero_plus.evaluate import (
    SUITE_COUNTS, evaluate_task, model_instruction, select_tasks,
)
from benchmarks.libero_plus.summarize import summarize
from benchmarks.libero_common.adapter import decode_observation


def completed_run():
    # Current-format fixture with unequal suite/category sizes.
    limits = {"libero_spatial": 800, "libero_10": 900}
    rows = []
    for suite, task_id, category, step in (
        ("libero_spatial", 0, "Sensor Noise", 220),
        ("libero_spatial", 1500, "Sensor Noise", 221),
        ("libero_spatial", 2390, "Camera Viewpoints", None),
        ("libero_10", 2500, "Sensor Noise", 601),
    ):
        limit = limits[suite]
        rows.append(dict(suite=suite, task_id=task_id, category=category, episodes=1,
                         successes=int(step is not None), success_rate=float(step is not None),
                         max_steps=limit, success_steps=[step], first_success_step=step,
                         control_steps=limit if step is None else step,
                         episode_steps=[limit if step is None else step]))
    return dict(status="completed", mode="evaluate",
                instruction_mode=protocol.INSTRUCTION_MODE, score_aggregation=protocol.SCORE_AGGREGATION,
                full_coverage=False, official_task_count=10030,
                suites=["libero_spatial", "libero_10"],
                selected_tasks=[{k: row[k] for k in ("suite", "task_id", "category")} for row in rows],
                config={"eval": {"n_eval": 1}}, protocol="test", control_mode="absolute",
                max_steps_by_suite=limits, results=rows)


class PlusTest(unittest.TestCase):
    def test_instruction_fix_preserves_language_perturbations(self):
        for name in (
            "open_the_middle_drawer_of_the_cabinet_view_0_0_100_0_0_initstate_1",
            "open_the_middle_drawer_of_the_cabinet_view_0_0_100_0_0_initstate_0_noise_1",
            "KITCHEN_SCENE3_open_the_middle_drawer_of_the_cabinet_moved_table_1",
            "LIVING_ROOM_SCENE2_open_the_middle_drawer_of_the_cabinet_light_3",
            "STUDY_SCENE1_open_the_middle_drawer_of_the_cabinet_add_10",
            "open_the_middle_drawer_of_the_cabinet_tb_2",
            "open_the_middle_drawer_of_the_cabinet_level3_sample4",
        ):
            with self.subTest(name=name):
                self.assertEqual(model_instruction(name, name.replace("_", " ")),
                                 "open the middle drawer of the cabinet")
        rewritten = "Please open the drawer; leave the others closed."
        self.assertEqual(model_instruction("open_drawer_language_7_view_0_initstate_0", rewritten),
                         rewritten)

    def test_evaluator_uses_official_states_and_cleaned_instruction(self):
        raw = "open the drawer view 0 0 100 0 0 initstate 1"
        entry = dict(suite="libero_goal", task_id=0, task_name=raw.replace(" ", "_"),
                     language=raw, model_instruction="open the drawer")
        task = SimpleNamespace(name=entry["task_name"], language=raw)
        benchmark = Mock()
        benchmark.get_task.return_value = task
        benchmark.get_task_init_states.return_value = np.array([[4., 5.]])
        policy = Mock(steps=7, calls=1)
        config = SimpleNamespace(eval=SimpleNamespace(max_steps=600), bddl_folder="unused")
        args = SimpleNamespace(mode="evaluate", seed=42, server="http://unused", runtime="unused")
        module = "benchmarks.libero_plus.evaluate."
        with patch(module + "load_suite", return_value=benchmark), \
             patch(module + "build_config", return_value=config), \
             patch(module + "calibration", return_value={}), \
             patch(module + "ModelClient") as connect, \
             patch(module + "CogACTPolicy", return_value=policy) as constructor, \
             patch(module + "evaluate_episodes", return_value=[7]) as rollout, \
             patch("libero.lifelong.utils.control_seed"):
            row, _ = evaluate_task((args, entry))
        benchmark.get_task_init_states.assert_called_once_with(entry["task_id"])
        self.assertIs(rollout.call_args.args[3], benchmark.get_task_init_states.return_value)
        self.assertEqual(row["init_state_index"], 0)
        self.assertTrue({"init_state_sha256", "init_state_shape", "init_state_dtype"}.isdisjoint(row))
        self.assertEqual(constructor.call_args.args[1], row["model_instruction"])
        self.assertEqual(row["model_instruction"], "open the drawer")
        self.assertEqual(row["language"], raw)
        self.assertEqual(row["first_success_step"], 7)
        self.assertEqual(row["max_steps"], 600)
        self.assertEqual(constructor.call_args.kwargs["exec_steps"], 8)
        self.assertIs(constructor.call_args.args[0], connect.return_value.__enter__.return_value)
        connect.return_value.__exit__.assert_called_once()

    def test_seeds_cover_every_task_without_cross_suite_collisions(self):
        seeds = [task_seed(42, suite, task_id) for suite, count in SUITE_COUNTS.items()
                 for task_id in range(count)]
        self.assertEqual(len(set(seeds)), 10030)
        # Filtering / reordering suites cannot renumber model seeds.
        self.assertEqual(task_seed(42, "libero_object", 0), 2444)
        self.assertEqual(task_seed(42, "libero_10", 2518), 10071)
        for suite, task in (("libero_spatial", -1), ("libero_object", 2518)):
            with self.assertRaises(ValueError):
                task_seed(42, suite, task)

    def test_observed_score_pools_unequal_groups(self):
        manifest = completed_run()
        original = deepcopy(manifest)
        score = summarize(manifest)
        self.assertEqual(manifest, original)
        # Three successes in four episodes, despite unequal suite/category sizes.
        self.assertEqual(score["success_rate_percent"], 75.)
        self.assertEqual(score["sample_weighted_success_rate_percent"], 75.)
        self.assertEqual(score["score_aggregation"], "sample_weighted")
        self.assertFalse(any("macro" in key for key in score))
        self.assertFalse(score["full_coverage"])
        self.assertEqual(score["instruction_mode"], "instruction_fixed")
        fixed = deepcopy(manifest)
        fixed["instruction_mode"] = protocol.INSTRUCTION_MODE
        fixed["score_aggregation"] = protocol.SCORE_AGGREGATION
        self.assertEqual(summarize(fixed)["instruction_mode"], "instruction_fixed")
        self.assertEqual(summarize(fixed)["success_rate_percent"], 75.)


    def test_score_aggregation_must_match_supported_protocol(self):
        manifest = completed_run()
        manifest["score_aggregation"] = "suite_category_macro"
        with self.assertRaisesRegex(ValueError, "differs from the Plus protocol"):
            summarize(manifest)
        # Changing a label cannot silently relabel the existing weighted formula.
        with patch.object(protocol, "SCORE_AGGREGATION", "suite_category_macro"):
            with self.assertRaisesRegex(ValueError, "Unsupported score aggregation"):
                summarize(manifest)

    def test_category_and_episode_metadata_must_match(self):
        # Shared coverage/horizon checks live in the LIBERO tests.
        for field, value in (("category", "Language Instructions"),
                             ("episode_steps", [219]), ("first_success_step", 219)):
            manifest = completed_run()
            manifest["results"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(manifest)

    def test_filter_keeps_official_task_ids(self):
        rows = completed_run()["selected_tasks"]
        args = SimpleNamespace(mode="evaluate", suites=["libero_spatial"],
                               tasks=None, categories=["Sensor Noise"])
        self.assertEqual([r["task_id"] for r in select_tasks(rows, args)], [0, 1500])
        args.tasks = [1500, 2390, 0]
        self.assertEqual([r["task_id"] for r in select_tasks(rows, args)], [1500, 0])
        args.tasks = [2402]
        with self.assertRaises(ValueError):
            select_tasks(rows, args)

    def test_resize_before_flip_matches_old_plus_pixels(self):
        from PIL import Image

        pixels = np.random.RandomState(4).randint(0, 256, (256, 256, 3), dtype=np.uint8)
        wrist = pixels.astype(np.float32) + 0.25
        wrist[0, 0] = [-1, 12.5, 300]
        raw = {"agentview_image": pixels, "robot0_eye_in_hand_image": wrist,
               "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
               "robot0_gripper_qpos": np.zeros(2)}
        observation = decode_observation(raw, {"eef_to_controller": np.eye(3)}, 512)
        expected_wrist = pixels.copy()
        expected_wrist[0, 0] = [0, 12, 255]
        for image, expected_pixels in zip(observation.images, (pixels, expected_wrist)):
            resized = Image.fromarray(expected_pixels).resize((512, 512), Image.Resampling.LANCZOS)
            np.testing.assert_array_equal(image, np.flip(np.asarray(resized), axis=0))


if __name__ == "__main__":
    unittest.main()
