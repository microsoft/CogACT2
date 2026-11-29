"""Evaluate the four published LIBERO-Pro dimensions with the shared release policy."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from benchmarks.libero_common.dispatch import collect_task_results
from benchmarks.libero_common.results import task_result
from benchmarks.libero_pro import protocol
from benchmarks.libero_pro.setup.assets import asset_hashes, verify_asset
from benchmarks.libero_pro.summarize import summarize
from cogact.inference.provenance import runtime_metadata, sha256
from benchmarks.provenance import upstream_identity, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    return parse_options(parser, argv)


def parse_options(parser, argv):
    """Parse and validate Pro options for the mode supplied by the command."""
    parser.add_argument("--runtime", type=Path, default=REPO_ROOT / "outputs/libero-pro-release/runtime")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:5600")
    parser.add_argument("--suites", nargs="+", choices=protocol.BASE_SUITES)
    parser.add_argument("--dimensions", nargs="+", choices=protocol.DIMENSIONS)
    parser.add_argument("--tasks", nargs="+", type=int)
    parser.add_argument("--task-keys", nargs="+",
                        help="Exact canonical suite:task_id keys in submission order")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int, default=protocol.SEED)
    parser.add_argument("--exec-steps", type=int, default=protocol.EXEC_STEPS)
    parser.add_argument("--sim-workers", "--workers", dest="sim_workers", type=int,
                        default=protocol.DEFAULT_SIM_WORKERS,
                        help="Concurrent task simulators sharing one model server (default: %(default)s)")
    args = parser.parse_args(argv)
    full = args.mode != "smoke"
    selected = None
    if args.task_keys is not None:
        if any(value is not None for value in (args.suites, args.dimensions, args.tasks)):
            parser.error("Use task-keys or suites/dimensions/tasks, not both")
        try:
            selected = [protocol.parse_task_key(key) for key in args.task_keys]
        except ValueError as exc:
            parser.error(str(exc))
        if len(set(selected)) != len(selected):
            parser.error("Duplicate task selection")
        args.suites = [base for base in protocol.BASE_SUITES
                       if any(protocol.SUITES[suite][0] == base for suite, _ in selected)]
        args.dimensions = [dim for dim in protocol.DIMENSIONS
                           if any(protocol.SUITES[suite][1] == dim for suite, _ in selected)]
        args.tasks = list(dict.fromkeys(task for _, task in selected))
    args.suites = args.suites or list(protocol.BASE_SUITES if full else protocol.BASE_SUITES[:1])
    args.dimensions = args.dimensions or list(protocol.DIMENSIONS if full else ("Obj",))
    args.tasks = list(range(10) if full else (0,)) if args.tasks is None else args.tasks
    args.episodes = (protocol.EPISODES if full else 1) if args.episodes is None else args.episodes
    for selection in (args.suites, args.dimensions, args.tasks):
        if len(selection) != len(set(selection)):
            parser.error("Duplicate selection")
    if any(not 0 <= task <= 9 for task in args.tasks):
        parser.error("Task IDs must be in 0..9")
    if not 1 <= args.episodes <= protocol.EPISODES:
        parser.error("episodes must be in 1..50; initial states must not wrap")
    if not full and args.episodes != 1:
        parser.error("smoke uses one episode; use evaluate for more")
    if not 0 <= args.seed < 2**31 or args.sim_workers < 1:
        parser.error("seed must be in [0, 2**31); sim-workers must be positive")
    if not 1 <= args.exec_steps <= protocol.model_settings.ROBOT_CHUNK_SIZE:
        parser.error("exec-steps must be in 1..16")
    args.selected_tasks = [{"suite": suite, "task_id": task} for suite, task in (
        selected if selected is not None else
        [(protocol.suite_name(base, dim), task)
         for dim in args.dimensions for base in args.suites for task in args.tasks]
    )]
    args.runtime = args.runtime.resolve()
    return args


def initialize_runtime(runtime):
    import yaml

    pin = json.loads((BENCHMARK_DIR / "setup" / "versions.json").read_text())
    identity = upstream_identity(runtime / "LIBERO-PRO", pin, include_dirty=True)
    config = runtime / "libero-config/config.yaml"
    if not config.is_file():
        raise RuntimeError("Missing Pro path configuration; run setup/install.sh")
    paths = yaml.safe_load(config.read_text())
    for key, expected in {
        "benchmark_root": runtime / "LIBERO-PRO/libero/libero",
        "bddl_files": runtime / "perturbations/bddl_files",
        "init_states": runtime / "perturbations/init_files",
        "assets": runtime / "LIBERO-PRO/libero/libero/assets",
    }.items():
        if Path(paths[key]).resolve() != expected or not expected.is_dir():
            raise RuntimeError("Unexpected Pro path: " + key)
    os.environ["LIBERO_CONFIG_PATH"] = str(config.parent)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import libero.libero as libero

    if Path(libero.__file__).resolve().parent != runtime / "LIBERO-PRO/libero/libero":
        raise RuntimeError("Imported libero is not the selected Pro runtime")
    return identity


def bddl_instruction(path):
    """Use official BDDL tokens: semantic perturbations are absent from filenames."""
    from bddl.parsing import scan_tokens

    groups = [group[1:] for group in scan_tokens(filename=str(path))[1:] if group[0] == ":language"]
    if len(groups) != 1 or not groups[0]:
        raise ValueError("Expected one nonempty BDDL instruction: " + str(path))
    return " ".join(groups[0])


def load_task(runtime, suite, task_id):
    """Verify bytes before deserializing; retain official task and init-row order."""
    import numpy as np
    import torch
    from libero.libero.benchmark import get_benchmark

    tasks = get_benchmark(suite)()
    if tasks.n_tasks != 10:
        raise ValueError("Expected 10 tasks in " + suite)
    task = tasks.get_task(task_id)
    hashes = asset_hashes()
    bddl = "bddl_files/" + task.problem_folder + "/" + task.bddl_file
    init = "init_files/" + task.problem_folder + "/" + task.init_states_file
    for relative in (bddl, init):
        verify_asset(runtime / "perturbations" / relative, hashes[relative])
    # These pinned public files contain numpy arrays, not Torch weight dictionaries.
    states = np.asarray(torch.load(runtime / "perturbations" / init, weights_only=False))
    if states.ndim != 2 or states.shape[0] != protocol.EPISODES or not np.isfinite(states).all():
        raise ValueError("Expected 50 finite initial states: " + init)
    base, dimension = protocol.SUITES[suite]
    row = {
        "suite": suite, "base_suite": base, "dimension": dimension, "task_id": task_id,
        "task_name": task.name, "task_language": task.language,
        "language": bddl_instruction(runtime / "perturbations" / bddl),
        "bddl_sha256": hashes[bddl], "init_states_sha256": hashes[init],
        "max_steps": protocol.MAX_STEPS[base],
    }
    return task, states, row


def prepare_task(args, selected):
    """Load verified task inputs and geometry before constructing a policy."""
    initialize_runtime(args.runtime)
    from benchmarks.libero_common.geometry import calibration
    from benchmarks.libero_common.rollout import build_eval_config

    task, states, row = load_task(args.runtime, selected["suite"], selected["task_id"])
    config = build_eval_config(args.episodes, protocol)
    config.eval.max_steps = row["max_steps"]
    row["calibration"] = calibration(task, config.bddl_folder, protocol.RENDER_SIZE, protocol.CONTROL_MODE)
    seed = protocol.task_seed(args.seed, row["suite"], row["task_id"])
    row.update(seed=seed, env_seed=args.seed, init_rows=list(range(args.episodes)))
    return task, config, states, row


def evaluate_task(job):
    """Run all selected init rows of one task in order on one rollout environment."""
    args, selected = job
    task, config, states, row = prepare_task(args, selected)
    from libero.lifelong.utils import control_seed
    from benchmarks.libero_common.adapter import CogACTPolicy
    from benchmarks.libero_common.rollout import evaluate_episodes
    from cogact.inference.client import ModelClient

    # Calibration uses a disposable env. Reset global RNG before the rollout env;
    # env.seed is called once per task, then rows 0..N-1 run on that same env.
    control_seed(args.seed)
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        policy = CogACTPolicy(client, row["language"], row["calibration"], row["seed"],
                             exec_steps=args.exec_steps, transport_size=protocol.TRANSPORT_SIZE)
        started = time.monotonic()
        steps = evaluate_episodes(config, policy, task, states, env_seed=args.seed)
        row.update(task_result(steps, policy), elapsed_seconds=time.monotonic() - started)
        return row, client.metadata


def report_progress(completed, total, row):
    print(f"Completed {completed}/{total}: {row['suite']}/{row['task_id']}", flush=True)


def task_order(row):
    return list(protocol.SUITES).index(row["suite"]), row["task_id"]


def prepare_run(args):
    """Record the selected task schedule and protocol before loading its inputs."""
    pin = initialize_runtime(args.runtime)
    selected = args.selected_tasks
    suites = list(dict.fromkeys(row["suite"] for row in selected))
    lifecycle = "one environment per task; sequential resets from init row 0"
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        **runtime_metadata(BENCHMARK_DIR, "numpy", "scipy", "Pillow", "mujoco", "robosuite", "robomimic"),
        "status": "running", "mode": args.mode,
        "benchmark": pin, "assets_sha256": sha256(BENCHMARK_DIR / "setup" / "assets.json"),
        "config": {"eval": {"n_eval": args.episodes, "settle_steps": protocol.SETTLE_STEPS,
                            "settle_action": list(protocol.SETTLE_ACTION)}},
        "suites": suites, "base_suites": list(args.suites), "dimensions": list(args.dimensions),
        "selected_tasks": selected, "seed": args.seed, "sim_workers": min(args.sim_workers, len(selected)),
        "dispatch_level": "task", "dispatch_units": len(selected),
        "environment_lifecycle": lifecycle,
        "max_steps_by_suite": {suite: protocol.MAX_STEPS[protocol.SUITES[suite][0]] for suite in suites},
        "action_execution": {"predicted_steps": protocol.model_settings.ROBOT_CHUNK_SIZE,
                             "exec_steps": args.exec_steps, "stride": 1},
        "control_mode": protocol.CONTROL_MODE, "settle_control_mode": protocol.SETTLE_CONTROL_MODE,
        "render_size": protocol.RENDER_SIZE, "image_transport": "lossless PNG, vertical flip, no resize",
        "instruction": "unmodified BDDL :language tokens joined with spaces",
        "protocol": "Obj/Pos/Sem/Task; init rows 0..N-1; 10 open-gripper delta settle steps; native absolute; 220/280/300/520 policy steps",
        "seeds": {"environment": "env.seed(base_seed) once per task before reset",
                  "global": "control_seed(base_seed) after calibration before rollout env creation",
                  "model_task": "base_seed + canonical Pro suite index * 10 + task_id",
                  "model_request": "task_seed * 1000000000 + episode_index * 100000 + request_index"},
        "task_schedule": "Selection order as recorded in selected_tasks",
        "success_step_definition": "first successful policy step, 1-based, excluding settle; null on timeout",
        "results": [],
    }
    write_json(args.output / "manifest.json", manifest)
    return selected, manifest


def run(args):
    if args.mode not in ("smoke", "evaluate"):
        raise ValueError(f"Unsupported evaluation mode: {args.mode}")
    selected, manifest = prepare_run(args)
    path = args.output / "manifest.json"
    started = time.monotonic()
    try:
        collect_task_results(args, selected, manifest, evaluate_task, report_progress)
        manifest["results"].sort(key=task_order)
        manifest["status"] = "completed"
        summarize(manifest)  # Reject missing/duplicate jobs before accepting the run.
    except BaseException as exc:
        manifest.update(status="failed", error="%s: %s" % (type(exc).__name__, exc))
        manifest["evaluation_seconds"] = time.monotonic() - started
        write_json(path, manifest)
        raise
    manifest["evaluation_seconds"] = time.monotonic() - started
    write_json(path, manifest)
    return manifest


if __name__ == "__main__":
    run(parse_args())
