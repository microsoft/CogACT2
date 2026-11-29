"""Evaluate CogACT with the pinned RoboTwin-Instr seeds and task success checks."""
import argparse
from collections import deque
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import asdict
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys
import time
import traceback

BENCHMARK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCHMARK_DIR.parents[1]))
from benchmarks.robotwin_instr import protocol
from benchmarks.robotwin_instr.setup.runtime import TASK_SUITE_DIR, source_paths, validate_runtime
from benchmarks.robotwin_instr.task_suite import episode as native
from benchmarks.robotwin_instr.task_suite.if_benchmark import seed_contracts, seed_manifest
from benchmarks.robotwin_instr.task_suite.tasks.envs._if_eval import IF_EVAL_STEP_LIMITS
from cogact.inference.client import ModelClient
from cogact.inference.provenance import runtime_metadata, sha256
from benchmarks.provenance import write_json


def catalog(runtime=None, tasks=None, blocks=None, *, suite=protocol.DEFAULT_SUITE):
    """Read the bundled seed manifests. Existing callers may still pass a runtime."""
    import yaml
    suite_blocks = protocol.SUITE_BLOCKS[suite]
    directory = TASK_SUITE_DIR / "seed-manifests" / suite
    metadata = yaml.safe_load((directory / "suite.yml").read_text())
    if metadata["release"] != suite or metadata["blocks_per_task"] != suite_blocks:
        raise ValueError(f"Seed manifest does not describe the selected suite {suite}")
    entries = {entry["task"]: entry for entry in metadata["tasks"]}
    if len(entries) != len(metadata["tasks"]):
        raise ValueError("Duplicate tasks in the maintained RoboTwin-Instr suite")
    all_tasks = list(entries)
    tasks = all_tasks if tasks is None else tasks
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(all_tasks):
        raise ValueError("Select distinct tasks from the maintained RoboTwin-Instr suite")
    if blocks is None:
        blocks = suite_blocks
    if not 1 <= blocks <= suite_blocks:
        raise ValueError(f"blocks must be between 1 and {suite_blocks} for {suite}")
    if metadata["instruction_type"] != protocol.INSTRUCTION_TYPE:
        raise ValueError("Unexpected official instruction split")
    specs = []
    for task in tasks:
        entry = entries[task]
        manifest_path = directory / entry["manifest"]
        manifest = seed_manifest.load_manifest(manifest_path)
        digest = seed_manifest.manifest_sha256(manifest)
        if (digest != entry["manifest_sha256"]
                or manifest["task"] != task or manifest["task_config"] != entry["task_config"]):
            raise ValueError("Official seed manifest identity mismatch")
        contract = seed_contracts.IF_SEED_CONTRACTS[task]
        size = contract.block_size
        seeds = manifest["seeds"][:blocks * size]
        seed_contracts.validate_active_seeds(task, seeds)
        if len(seeds) != blocks * size:
            raise ValueError("Manifest does not cover the requested blocks")
        specs.append(dict(task=task, task_config=manifest["task_config"],
                          modes=list(contract.modes), blocks=blocks,
                          block_ids=list(range(blocks)),
                          step_limit=entry.get("action_limit", IF_EVAL_STEP_LIMITS.get(task)),
                          manifest_sha256=digest,
                          manifest_file_sha256=sha256(manifest_path),
                          episodes=[dict(asdict(seed_contracts.describe_seed(task, seed)), block=i // size)
                                    for i, seed in enumerate(seeds)]))
    return specs, all_tasks


def manifest_blocks(spec):
    """Yield complete blocks in the manifest's original block and seed order."""
    size = len(spec["modes"])
    block_ids = spec.get("block_ids", list(range(spec["blocks"])))
    if (not block_ids or block_ids != sorted(set(block_ids))
            or any(type(block) is not int or not 0 <= block < spec["blocks"] for block in block_ids)
            or size == 0 or len(spec["episodes"]) != len(block_ids) * size):
        raise ValueError("Cannot dispatch incomplete instruction blocks")
    for index, block in enumerate(block_ids):
        episodes = spec["episodes"][index * size:(index + 1) * size]
        if (any(ep["block"] != block for ep in episodes)
                or {ep["mode"] for ep in episodes} != set(spec["modes"])):
            raise ValueError("Block identity/mode coverage differs from the manifest")
        yield block, episodes


def block_key(block):
    return f"{block['task']}:{block['block']}"


def plan_blocks(specs, sim_workers=None, keys=None):
    """Return per-task coverage in manifest order and whole blocks in submission order.

    Older Python callers pass sim_workers here. block_results applies the concurrency limit.
    """
    requested = set(keys) if keys is not None else None
    selected = []
    queue = []
    for spec in specs:
        blocks = [(block, episodes) for block, episodes in manifest_blocks(spec)
                  if requested is None or f"{spec['task']}:{block}" in requested]
        if not blocks:
            continue
        if requested is not None:
            spec = dict(spec, block_ids=[block for block, _ in blocks],
                        episodes=[ep for _, episodes in blocks for ep in episodes])
        selected.append(spec)
        queue.extend(dict(spec, block=block, episodes=episodes) for block, episodes in blocks)
    if keys is not None:
        by_key = {block_key(block): block for block in queue}
        if not keys or len(keys) != len(requested) or by_key.keys() != requested:
            raise ValueError("Select distinct task:block keys from the pinned manifest")
        queue = [by_key[key] for key in keys]
    return selected, queue


def block_queue(specs, sim_workers=None):
    return plan_blocks(specs, sim_workers)[1]


def select_blocks(specs, keys):
    """Return per-task manifest coverage for an explicit block selection."""
    return plan_blocks(specs, keys=keys or ())[0]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:5600")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tasks", nargs="+")
    selection.add_argument("--block-keys", nargs="+",
                           help="Exact task:block ordinals in submission order, e.g. arm_select:3")
    parser.add_argument("--suite", choices=protocol.SUITE_BLOCKS, default=protocol.DEFAULT_SUITE,
                        help="Bundled seed suite (default: %(default)s)")
    parser.add_argument("--blocks", type=int, help="Use the first N blocks of each selected task")
    parser.add_argument("--execute-steps", type=int, default=protocol.EXECUTE_STEPS)
    parser.add_argument("--sim-workers", "--workers", dest="sim_workers", type=int,
                        default=protocol.DEFAULT_SIM_WORKERS)
    args = parser.parse_args(argv)
    args.runtime = args.runtime.resolve()
    args.output = args.output.resolve()
    if args.blocks is None:
        args.blocks = 1 if args.mode == "smoke" else protocol.SUITE_BLOCKS[args.suite]
    args.tasks = args.tasks or (["press_lift_stapler"] if args.mode == "smoke" and not args.block_keys else None)
    if args.sim_workers < 1 or not 1 <= args.execute_steps <= protocol.ROBOT_CHUNK_SIZE:
        parser.error("sim-workers must be positive; execute-steps must be in [1, 30]")
    return args


def rollout(env, config, model, spec, episode, directory, recorder_factory=None):
    """Run the native protocol; an optional recorder observes episode data.

    The factory receives (directory, episode). Its expert(info), initial(obs),
    action(vector), observation(obs), complete(env) and close() methods own optional artifacts.
    A recorder must not modify observations, actions, the environment or RNGs.
    Recorder errors fail an instrumented run; environment cleanup still runs.
    """
    from benchmarks.robotwin_instr.adapter import observation, action_vector, setup_episode

    seed = episode["seed"]
    record = dict(episode, task_config=spec["task_config"], status="error", success=False,
                  instruction_type=protocol.INSTRUCTION_TYPE, instruction=None,
                  expert_mode=protocol.EXPERT_MODE, expert_completed=False,
                  action_calls=0, success_step=None, chunks=0)
    started = time.monotonic()
    recorder = None
    stage = "episode_setup"
    try:
        if recorder_factory is not None:
            recorder = recorder_factory(directory, episode)
        instruction, obs = setup_episode(env, config, spec["task"],
                                         seed, protocol.INSTRUCTION_TYPE, record, recorder)
        if env.step_lim != spec["step_limit"]:
            raise RuntimeError("Environment action budget differs from the bundled task catalog")
        model.prepare_case({"seed": seed})
        model.reset()
        model.update_obs(observation(obs, instruction))
        if recorder is not None:
            recorder.initial(obs)
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            stage = "inference"
            actions = model.get_action()["actions"]
            record["chunks"] += 1
            for action in actions:
                if env.take_action_cnt >= env.step_lim or env.eval_success:
                    break
                stage = "action_execution"
                before = env.take_action_cnt
                vector = action_vector(action)
                env.take_action(vector, action_type=protocol.ACTION_TYPE)
                record["action_calls"] = env.take_action_cnt
                if env.take_action_cnt != before + 1:
                    raise RuntimeError("Native EE action must advance the target counter once")
                if recorder is not None:
                    recorder.action(vector)
                obs = env.get_obs()
                # Dense history: update after every target, not only at replanning.
                model.update_obs(observation(obs, instruction))
                if recorder is not None:
                    recorder.observation(obs)
                if env.eval_success or env.check_success():
                    record["success"] = True
                    break
            if record["success"]:
                break
        stage = "episode_finalization"
        native.finalize_episode_success(env, record)
        record["success_step"] = record["action_calls"] if record["success"] else None
        if recorder is not None:
            stage = "episode_recording"
            recorder.complete(env)
    except (Exception, SystemExit) as exc:
        record["error"] = dict(stage=stage, type=type(exc).__name__, message=str(exc),
                               traceback=traceback.format_exc())
        record["status"] = "error"
    finally:
        for resource, close in (("recorder", recorder.close if recorder is not None else None),
                                ("environment", env.close_env)):
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    record["status"] = "error"
                    record[resource + "_close_error"] = str(exc)
        record["elapsed_seconds"] = time.monotonic() - started
        write_json(directory / f"seed-{seed}.json", record)
    return record


def run_block(work, recorder_factory=None):
    # A fresh process isolates blocks; the same env/class cache lives throughout
    # this block, including caches used by native policy success checks.
    args, spec = work
    from benchmarks.robotwin_instr.adapter import Model

    directory = args.output / spec["task"]
    directory.mkdir(parents=True, exist_ok=True)
    # Several blocks of one task can run concurrently. Episode seeds are unique;
    # block-specific logs/configs avoid overwriting another sim's artifacts.
    prefix = f"block-{spec['block']:03d}"
    records = {}
    with (directory / f"{prefix}.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
            env, config = native.load_task(source_paths(args.runtime)["robotwin"], spec["task"], spec["task_config"])
            write_json(directory / f"{prefix}-config.json", config)
            model = Model(client, args.execute_steps)
            for episode in spec["episodes"]:
                record = rollout(env, config, model, spec, episode, directory, recorder_factory)
                print(json.dumps(record, allow_nan=False), flush=True)
                if record["status"] == "error":
                    # Preserve completed policy results when a later episode errors.
                    return dict(model=client.metadata, records=records,
                                failure=record)
                name = f"{spec['task']}/seed-{record['seed']}.json"
                records[name] = sha256(args.output / name)
    return dict(model=client.metadata, records=records)


def block_process(work, connection, recorder_factory=None):
    try:
        connection.send(dict(result=run_block(work, recorder_factory)))
    except BaseException:
        connection.send(dict(error=traceback.format_exc()))
    finally:
        connection.close()


def block_results(args, queue, recorder_factory=None):
    """Fresh non-daemon sims: native RoboTwin may create its own planner children.

    A pipe also reports EOF if a native sim crashes, instead of leaving a lost
    block waiting in a process pool. The caller closes this generator on errors.
    """
    context = mp.get_context("spawn")
    pending = deque(queue)
    active = {}
    try:
        while active or pending:
            while pending and len(active) < args.sim_workers:
                spec = pending.popleft()
                reader, writer = context.Pipe(duplex=False)
                process = context.Process(target=block_process, args=((args, spec), writer, recorder_factory))
                process.start()
                writer.close()
                active[reader] = (process, spec)
            for connection in wait(active) if active else []:
                process, spec = active[connection]
                try:
                    message = connection.recv()
                except EOFError as exc:
                    raise RuntimeError("Simulator exited without a block result") from exc
                process.join()
                connection.close()
                del active[connection]
                if process.exitcode or "error" in message:
                    raise RuntimeError(message.get("error", f"Simulator exit code {process.exitcode}"))
                result = message["result"]
                failure = result.get("failure")
                yield result
                if failure is not None:
                    raise RuntimeError(f"{spec['task']} seed {failure['seed']}: "
                                       f"evaluation error; see {args.output / spec['task']}")
    finally:
        for connection, (process, _) in active.items():
            connection.close()
            if process.is_alive():
                process.terminate()
            process.join()


def run(args, recorder_factory=None):
    """Evaluate selected blocks with an optional picklable episode recorder factory."""
    # Readiness includes source/bridge initialization; perform it once at startup.
    installation = validate_runtime(args.runtime)
    versions = installation["versions"]
    suite = getattr(args, "suite", protocol.DEFAULT_SUITE)
    specs, all_tasks = catalog(args.runtime, args.tasks, args.blocks, suite=suite)
    specs, queue = plan_blocks(specs, keys=args.block_keys)
    scheduling = dict(dispatch_level=protocol.DISPATCH_LEVEL, dispatch_blocks=len(queue),
                      block_schedule=[block_key(block) for block in queue],
                      sim_workers=min(args.sim_workers, len(queue)),
                      expert_mode=protocol.EXPERT_MODE)
    args.output.mkdir(parents=True, exist_ok=False)
    # Check the model before allocating any simulator; all task clients must agree.
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        model_identity = client.metadata
    manifest = dict(benchmark="robotwin-instr", status="running", mode=args.mode,
                    versions=versions, installation=installation, tasks=specs, suite=suite, suite_tasks=all_tasks,
                    full_suite=len(queue) == len(all_tasks) * protocol.SUITE_BLOCKS[suite],
                    blocks=args.blocks, model=model_identity, execute_steps=args.execute_steps,
                    **scheduling,
                    instruction_type=protocol.INSTRUCTION_TYPE, results={},
                    **runtime_metadata(BENCHMARK_DIR, "numpy", "scipy", "sapien", "mplib"))
    write_json(args.output / "manifest.json", manifest)
    try:
        # Each block gets a fresh process so changing sim count does not change
        # which earlier blocks share caches.
        # Block-local expert/rollout equivalence still needs real-sim validation.
        with closing(block_results(args, queue, recorder_factory)) as results:
            for result in results:
                if result["model"] != model_identity:
                    raise RuntimeError("Model identity changed between block clients")
                manifest["results"].update(result["records"])
                write_json(args.output / "manifest.json", manifest)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "error"
        manifest["error"] = traceback.format_exc()
        raise
    finally:
        write_json(args.output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
