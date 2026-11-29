"""Evaluate CogACT with native absolute control in the unchanged LIBERO environment."""
import argparse
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from benchmarks.libero import protocol
from benchmarks.libero_common.adapter import CogACTPolicy
from benchmarks.libero_common.geometry import calibration
from benchmarks.libero_common.rollout import build_eval_config, evaluate_episodes
from benchmarks.libero.protocol import (
    CONTROL_MODE, SETTLE_CONTROL_MODE,
)
from cogact.inference.client import ModelClient
from cogact.inference.provenance import runtime_metadata, sha256
from benchmarks.provenance import upstream_identity, write_json
from benchmarks.libero_common.results import suite_step_limit, task_result

SUITES = protocol.SUITES
RENDER_SIZE = protocol.RENDER_SIZE


def parse_args(argv=None):
    """Validate the requested coverage before importing simulation dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    parser.add_argument(
        "--runtime", type=Path,
        default=REPO_ROOT / "outputs/libero-release/runtime",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:5600")
    parser.add_argument("--suites", nargs="+", choices=SUITES)
    parser.add_argument("--tasks", nargs="+", type=int)
    parser.add_argument("--episodes", type=int,
                        help=f"Episodes per task (evaluate defaults to {protocol.EPISODES}, smoke uses 1)")
    parser.add_argument("--exec-steps", type=int, default=protocol.EXEC_STEPS,
                        help="Execute this many of the 16 predicted actions before replanning (default: %(default)s)")
    parser.add_argument("--max-steps", nargs="+", type=suite_step_limit, metavar="SUITE=STEPS",
                        help="Override the selected benchmark's default policy-step budget; specify every selected suite")
    parser.add_argument("--sim-workers", "--workers", dest="sim_workers", type=int,
                        default=protocol.DEFAULT_SIM_WORKERS,
                        help="Independent sims sharing one model server; whole tasks (default: %(default)s)")
    args = parser.parse_args(argv)

    if args.sim_workers < 1:
        parser.error("sim-workers must be positive")
    if not 1 <= args.exec_steps <= protocol.model_settings.ROBOT_CHUNK_SIZE:
        parser.error("exec-steps must be in 1..16")
    if args.episodes is None:
        args.episodes = protocol.EPISODES if args.mode == "evaluate" else 1
    elif args.episodes <= 0:
        parser.error("--episodes must be positive")
    elif args.mode == "smoke" and args.episodes != 1:
        parser.error("smoke uses one episode; use evaluate for more")

    args.suites = args.suites or (SUITES if args.mode == "evaluate" else SUITES[:1])
    if len(set(args.suites)) != len(args.suites):
        parser.error("duplicate suites")
    args.max_steps_by_suite = None  # Resolve the benchmark default from the selected runtime.
    if args.max_steps is not None:
        limits = dict(args.max_steps)
        if len(limits) != len(args.max_steps) or set(limits) != set(args.suites):
            parser.error("max-steps must specify each selected suite exactly once")
        args.max_steps_by_suite = limits
    if args.tasks is None:
        args.tasks = list(range(10)) if args.mode == "evaluate" else [0]
    if len(set(args.tasks)) != len(args.tasks) or any(t < 0 or t > 9 for t in args.tasks):
        parser.error("tasks must be distinct IDs in 0..9")
    args.runtime = args.runtime.resolve()
    return args


def initialize_runtime(runtime):
    """Select the configured upstream checkout without modifying it."""
    import yaml

    pin = json.loads((BENCHMARK_DIR / "setup" / "versions.json").read_text())
    identity = upstream_identity(runtime / "LIBERO", pin, include_dirty=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(runtime / "libero-config")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if not (runtime / "libero-config/config.yaml").is_file():
        raise RuntimeError("Missing LIBERO path config; run setup/install.sh first")

    import libero.libero as libero

    imported_path = Path(libero.__file__).resolve().parent
    if imported_path != runtime / "LIBERO/libero/libero":
        raise RuntimeError("Imported LIBERO does not match the selected runtime")
    paths = yaml.safe_load((runtime / "libero-config/config.yaml").read_text())
    for key, path in {"benchmark_root": imported_path, "bddl_files": imported_path / "bddl_files",
                      "init_states": imported_path / "init_files", "assets": imported_path / "assets"}.items():
        if Path(paths[key]).resolve() != path or not path.is_dir():
            raise RuntimeError("Unexpected benchmark data path: " + key)
    return identity


def resolve_step_limits(args, config):
    """Use the selected benchmark's configuration unless the CLI overrides it."""
    if args.max_steps_by_suite is None:
        import yaml

        path = args.runtime / "LIBERO/libero/configs/eval/default.yaml"
        limit = yaml.safe_load(path.read_text())["max_steps"]
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"Invalid benchmark max_steps in {path}")
        config.eval.max_steps = limit
        args.max_steps_by_suite = dict.fromkeys(args.suites, limit)


def task_schedule(args):
    """Submit whole tasks in the selected suite and task order."""
    return [{"suite": suite, "task_id": task_id}
            for suite in args.suites for task_id in args.tasks]


def prepare_task(config, suite, task_id, task):
    """Read geometry and initial-state identity for the selected task."""
    geometry = calibration(task, config.bddl_folder, RENDER_SIZE, CONTROL_MODE)
    seed = protocol.task_seed(protocol.SEED, suite, task_id)
    init_path = Path(config.init_states_folder) / task.problem_folder / task.init_states_file
    record = {
        "suite": suite,
        "task_id": task_id,
        "language": task.language,
        "calibration": geometry,
        "seed": seed,
        "max_steps": config.eval.max_steps,
        "init_states_sha256": sha256(init_path),
    }
    return record, init_path


def evaluate_task(args, config, suite, task_id, task):
    """Return one task's result and model identity; the caller owns persistence."""
    from libero.lifelong.utils import control_seed
    import torch

    record, init_path = prepare_task(config, suite, task_id, task)
    control_seed(record["seed"])
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        policy = CogACTPolicy(client, task.language, record["calibration"], record["seed"],
                             transport_size=protocol.TRANSPORT_SIZE, exec_steps=args.exec_steps)
        started = time.monotonic()
        success_steps = evaluate_episodes(config, policy, task, torch.load(init_path))
    record.update(task_result(success_steps, policy), elapsed_seconds=time.monotonic() - started)
    return record, client.metadata


def run_task(job):
    """Run one whole task in a sim worker; never create a nested evaluation run."""
    args, suite, task_id = job
    initialize_runtime(args.runtime)
    config = build_eval_config(args.episodes, protocol)
    config.eval.max_steps = args.max_steps_by_suite[suite]
    from libero.libero.benchmark import get_benchmark

    task = get_benchmark(suite)(0).get_task(task_id)
    record, metadata = evaluate_task(args, config, suite, task_id, task)
    return record, metadata


def create_manifest(args, benchmark_pin, config):
    sim_workers = min(args.sim_workers, len(args.suites) * len(args.tasks))
    return {
        "mode": args.mode,
        "benchmark": benchmark_pin,
        **runtime_metadata(BENCHMARK_DIR, "numpy", "scipy", "Pillow", "mujoco",
                           "robosuite", "robomimic", "numba"),
        "config": config,
        "max_steps_by_suite": {suite: args.max_steps_by_suite[suite] for suite in args.suites},
        "max_steps_source": "benchmark_default" if args.max_steps is None else "override",
        "action_execution": {
            "predicted_steps": protocol.model_settings.ROBOT_CHUNK_SIZE,
            "exec_steps": args.exec_steps,
            "stride": 1,
        },
        "suites": list(args.suites),
        "tasks": list(args.tasks),
        "seed": protocol.SEED,
        "sim_workers": sim_workers,
        "task_schedule": {
            "strategy": "cli_order",
            "tasks": task_schedule(args),
        },
        "instruction": "unmodified task.language",
        "image_transport": "lossless PNG, vertical flip",
        "protocol": (
            "external loop with upstream tasks/init states/environment/success; "
            f"{config.eval.settle_steps} settle actions {config.eval.settle_action} "
            f"in {SETTLE_CONTROL_MODE} mode, native {CONTROL_MODE} model actions, suite-specific max steps"
        ),
        "control_mode": CONTROL_MODE,
        "settle_control_mode": SETTLE_CONTROL_MODE,
        "init_state_selection": "episode_index % num_init_states (zero based)",
        "success_step_definition": "first successful policy step, 1-based, excluding settle; null if timed out",
        "results": [],
    }


def record_result(args, manifest, record, metadata):
    """Only the parent accepts and persists completed task results."""
    if "model" in manifest and manifest["model"] != metadata:
        raise RuntimeError("Model server identity changed during evaluation")
    manifest["model"] = metadata
    manifest["results"].append(record)
    manifest["results"].sort(key=lambda row: (SUITES.index(row["suite"]), row["task_id"]))
    write_json(args.output / "manifest.json", manifest)


def run(args):
    """Persist each completed task and keep failed runs distinct from model failures."""
    benchmark_pin = initialize_runtime(args.runtime)
    config = build_eval_config(args.episodes, protocol)
    resolve_step_limits(args, config)
    from libero.libero.benchmark import get_benchmark

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = create_manifest(args, benchmark_pin, config)
    manifest_path = args.output / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        if manifest["sim_workers"] > 1:
            jobs = [(args, task["suite"], task["task_id"])
                    for task in manifest["task_schedule"]["tasks"]]
            # Spawn avoids inheriting MuJoCo/EGL state. On errors, Pool terminates
            # remaining sims; only a fully completed task enters the aggregate.
            with multiprocessing.get_context("spawn").Pool(manifest["sim_workers"]) as pool:
                for record, metadata in pool.imap_unordered(run_task, jobs):
                    record_result(args, manifest, record, metadata)
        else:
            for suite in args.suites:
                # Keep the shared manifest config stable as we switch suites.
                suite_config = deepcopy(config)
                suite_config.eval.max_steps = manifest["max_steps_by_suite"][suite]
                benchmark = get_benchmark(suite)(0)
                for task_id in args.tasks:
                    record, metadata = evaluate_task(
                        args, suite_config, suite, task_id, benchmark.get_task(task_id)
                    )
                    record_result(args, manifest, record, metadata)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = "%s: %s" % (type(exc).__name__, exc)
        write_json(manifest_path, manifest)
        raise
    write_json(manifest_path, manifest)
    return manifest


def main():
    args = parse_args()
    manifest = run(args)
    print(json.dumps({"status": manifest["status"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
