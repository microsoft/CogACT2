"""Evaluate the untouched LIBERO-plus tasks with an external CogACT adapter."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import re
import sys
import time

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from benchmarks.libero_plus import protocol
from benchmarks.libero_common.adapter import CogACTPolicy
from benchmarks.libero_common.dispatch import collect_task_results
from benchmarks.libero_common.geometry import calibration
from benchmarks.libero_common.results import task_result
from benchmarks.libero_common.rollout import build_eval_config, evaluate_episodes
from cogact.inference.client import ModelClient
from cogact.inference.provenance import runtime_metadata, sha256
from benchmarks.provenance import upstream_identity, write_json

SUITE_COUNTS = protocol.SUITE_COUNTS
CATEGORIES = protocol.CATEGORIES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    return parse_options(parser, argv)


def parse_options(parser, argv):
    """Parse and validate Plus options for the mode supplied by the command."""
    parser.add_argument("--runtime", type=Path, default=REPO_ROOT / "outputs/libero-plus-release/runtime")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:5600")
    parser.add_argument("--suites", nargs="+", choices=SUITE_COUNTS)
    parser.add_argument("--tasks", nargs="+", type=int, help="Zero-based official API task IDs within each selected suite")
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-workers", "--workers", dest="sim_workers", type=int,
                        default=protocol.DEFAULT_SIM_WORKERS,
                        help="Independent sims sharing one model server; whole tasks (default: %(default)s)")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**31 or args.sim_workers < 1:
        parser.error("seed must be in [0, 2**31); sim-workers must be positive")
    for values in (args.tasks, args.suites, args.categories):
        if values is not None and len(set(values)) != len(values):
            parser.error("Duplicate selection")
    if args.tasks is not None and any(t < 0 for t in args.tasks):
        parser.error("Task IDs must be nonnegative")
    args.suites = args.suites or (["libero_spatial"] if args.mode == "smoke" else list(SUITE_COUNTS))
    args.runtime = args.runtime.resolve()
    return args


def initialize_runtime(runtime):
    pin = json.loads((BENCHMARK_DIR / "setup" / "versions.json").read_text())
    identity = upstream_identity(runtime / "LIBERO-plus", pin, include_dirty=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(runtime / "libero-config")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # Wand's loader accepts MAGICK_HOME for installations without system packages.
    os.environ.setdefault("MAGICK_HOME", str(runtime / "env-sim"))
    if not (runtime / "libero-config/config.yaml").is_file():
        raise RuntimeError("Missing Plus config; run setup/install.sh first")
    import libero.libero as libero
    import yaml

    expected = runtime / "LIBERO-plus/libero/libero"
    if Path(libero.__file__).resolve().parent != expected:
        raise RuntimeError("Imported libero is not the selected Plus runtime; use its isolated env")
    paths = yaml.safe_load((runtime / "libero-config/config.yaml").read_text())
    for key, path in {"benchmark_root": expected, "bddl_files": expected / "bddl_files",
                      "init_states": expected / "init_files", "assets": expected / "assets"}.items():
        if Path(paths[key]).resolve() != path or not path.is_dir():
            raise RuntimeError("Unexpected benchmark data path: " + key)
    from libero.libero.envs import env_wrapper
    if Path(env_wrapper.glass_blur.__code__.co_filename).resolve() != expected / "envs/env_wrapper.py":
        raise RuntimeError("glass_blur is not the official Plus implementation")
    return identity


def model_instruction(task_name, task_language):
    """Remove task-name bookkeeping from model input, preserving language perturbations."""
    if "_language_" in task_name:
        return task_language  # This is an intentional BDDL language perturbation.

    # Non-language task.language can contain filename bookkeeping. Composite
    # view suffixes also include initstate/noise; strip the whole suffix first.
    if "_view_" in task_name:
        task_name = task_name.split("_view_", 1)[0]
    elif "_light_" in task_name:
        task_name = task_name.split("_light_", 1)[0]
    else:
        task_name = re.sub(r"_(?:table_\d+|tb_\d+|add_\d+|level\d+_sample\d+)$", "", task_name)
    task_name = re.sub(r"^(?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", task_name)
    task_name = re.sub(r"_moved$", "", task_name)
    return " ".join(task_name.split("_"))


@lru_cache(maxsize=4)
def load_suite(name):
    from libero.libero.benchmark import get_benchmark

    # The upstream constructor prints thousands of task IDs. Keep our progress
    # readable without changing the constructor or its task ordering.
    with redirect_stdout(io.StringIO()):
        return get_benchmark(name)(0)


def task_catalog():
    """Join by official task name: classification IDs are 1-based, API IDs 0-based."""
    from libero.libero import benchmark

    classification = Path(benchmark.__file__).parent / "task_classification.json"
    raw = json.loads(classification.read_text())
    rows = []
    for suite, expected_count in SUITE_COUNTS.items():
        tasks = load_suite(suite)
        entries = {entry["name"]: entry for entry in raw[suite]}
        if len(entries) != expected_count or len(raw[suite]) != expected_count or tasks.n_tasks != expected_count:
            raise ValueError("Unexpected or duplicate official task catalog")
        if set(entries) != {task.name for task in tasks.tasks}:
            raise ValueError("Classification names do not match upstream tasks")
        for task_id, task in enumerate(tasks.tasks):
            entry = entries[task.name]
            if entry["category"] not in CATEGORIES or entry["id"] != task_id + 1:
                raise ValueError("Unexpected classification category or index")
            rows.append({"suite": suite, "task_id": task_id, "task_name": task.name,
                         "language": task.language,
                         "model_instruction": model_instruction(task.name, task.language),
                         "category": entry["category"],
                         "difficulty_level": entry["difficulty_level"]})
    return rows, sha256(classification)


def select_tasks(catalog, args):
    """Filter official IDs first, then apply smoke limits per suite."""
    selected = []
    for suite in args.suites:
        if args.tasks is not None and any(t >= SUITE_COUNTS[suite] for t in args.tasks):
            raise ValueError("Task ID out of range for " + suite)
        rows = [row for row in catalog if row["suite"] == suite]
        if args.tasks is not None:
            by_id = {row["task_id"]: row for row in rows}
            rows = [by_id[task_id] for task_id in args.tasks]
        if args.categories:
            rows = [row for row in rows if row["category"] in args.categories]
        if args.mode == "smoke" and args.tasks is None:
            rows = rows[:1]
        if not rows:
            raise ValueError("No tasks selected for " + suite)
        selected.extend(rows)
    return selected


def build_config(runtime):
    """Use the selected Plus checkout's default policy-step budget for all suites."""
    import yaml

    config = build_eval_config(protocol.EPISODES, protocol)
    path = runtime / "LIBERO-plus/libero/configs/eval/default.yaml"
    limit = yaml.safe_load(path.read_text())["max_steps"]
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"Invalid benchmark max_steps in {path}")
    config.eval.max_steps = limit
    return config


def prepare_task(args, entry):
    """Load the official task, initial state and camera/controller geometry."""
    suite, task_id = entry["suite"], entry["task_id"]
    benchmark = load_suite(suite)
    task = benchmark.get_task(task_id)
    config = build_config(args.runtime)
    geometry = calibration(task, config.bddl_folder, protocol.RENDER_SIZE, protocol.CONTROL_MODE)
    # Use the official API: language/layout/view variants resolve different files
    # and layout states may need reshaping inside the benchmark.
    init_states = benchmark.get_task_init_states(task_id)
    seed = protocol.task_seed(args.seed, suite, task_id)
    row = {
        **entry,
        "seed": seed,
        "env_seed": args.seed,
        "max_steps": config.eval.max_steps,
        "calibration": geometry,
        "init_state_index": 0,
    }
    return task, config, init_states, row


def evaluate_task(job):
    args, entry = job
    from libero.lifelong.utils import control_seed

    task, config, init_states, row = prepare_task(args, entry)
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        policy = CogACTPolicy(client, row["model_instruction"], row["calibration"], row["seed"],
                             transport_size=protocol.TRANSPORT_SIZE, exec_steps=protocol.EXEC_STEPS)
        # Geometry is read in a separate environment. Reset RNGs afterwards;
        # each task uses env.seed(base_seed), regardless of worker reuse/order.
        control_seed(args.seed)
        started = time.monotonic()
        steps = evaluate_episodes(config, policy, task, init_states, env_seed=args.seed)
        first_success = steps[0]
        row.update(task_result(steps, policy), first_success_step=first_success,
                   episode_steps=[config.eval.max_steps if first_success is None else first_success],
                   elapsed_seconds=time.monotonic() - started)
        return row, client.metadata


def create_manifest(args, pin, catalog, selected, classification_hash):
    """Record the effective protocol and selected coverage before any rollout."""
    from wand.version import MAGICK_VERSION

    config = build_config(args.runtime)
    return {
        **runtime_metadata(BENCHMARK_DIR, "numpy", "scipy", "Pillow", "mujoco",
                           "robosuite", "robomimic", "numba", "scikit-image", "Wand", "opencv-python"),
        "status": "running", "mode": args.mode,
        "benchmark": pin, "seed": args.seed,
        "sim_workers": min(args.sim_workers, len(selected)), "suites": list(args.suites),
        "selected_tasks": [{k: row[k] for k in ("suite", "task_id", "category")} for row in selected],
        "task_catalog_sha256": sha256(args.output / "tasks.json"),
        "classification_sha256": classification_hash, "official_task_count": len(catalog),
        "full_coverage": len(selected) == len(catalog),
        "category_counts": dict(Counter(row["category"] for row in selected)),
        "config": config,
        "score_aggregation": protocol.SCORE_AGGREGATION,
        "control_mode": protocol.CONTROL_MODE,
        "instruction_mode": protocol.INSTRUCTION_MODE,
        "action_execution": {
            "predicted_steps": protocol.model_settings.ROBOT_CHUNK_SIZE,
            "exec_steps": protocol.EXEC_STEPS,
            "stride": 1,
        },
        "max_steps_by_suite": dict.fromkeys(args.suites, config.eval.max_steps),
        "max_steps_source": "benchmark_default",
        "image_magick": MAGICK_VERSION,
        "render_size": protocol.RENDER_SIZE, "transport_size": protocol.TRANSPORT_SIZE,
        "protocol": "one episode per perturbed task; official init_states[0] and noise; instruction_fixed in external adapter; 10 open-gripper delta settle steps, absolute policy actions",
        "seeds": {"environment": "env.seed(base_seed) once per task before reset",
                  "global": "control_seed(base_seed) after calibration before creating rollout env",
                  "model_task": "base_seed + cumulative canonical suite counts + zero-based task_id",
                  "model_request": "task_seed * 1000000000 + episode_index * 100000 + request_index"},
        "success_step_definition": "first successful policy env.step, 1-based, excluding settling; null on timeout",
        "results": [],
    }


def report_progress(completed, total, row):
    print(f"Completed {completed}/{total}: {row['suite']}/{row['task_id']} "
          f"success_step={row.get('first_success_step')}", flush=True)


def prepare_run(args):
    """Record the selected tasks and their protocol before evaluation."""
    pin = initialize_runtime(args.runtime)
    catalog, classification_hash = task_catalog()
    selected = select_tasks(catalog, args)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "tasks.json", selected)
    manifest = create_manifest(args, pin, catalog, selected, classification_hash)
    write_json(args.output / "manifest.json", manifest)
    return selected, manifest


def run(args):
    if args.mode not in ("smoke", "evaluate"):
        raise ValueError(f"Unsupported evaluation mode: {args.mode}")
    selected, manifest = prepare_run(args)
    path = args.output / "manifest.json"
    try:
        collect_task_results(args, selected, manifest, evaluate_task, report_progress)
        manifest["results"].sort(key=lambda row: (list(SUITE_COUNTS).index(row["suite"]), row["task_id"]))
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = "%s: %s" % (type(exc).__name__, exc)
        write_json(path, manifest)
        raise
    write_json(path, manifest)
    return manifest


if __name__ == "__main__":
    run(parse_args())
