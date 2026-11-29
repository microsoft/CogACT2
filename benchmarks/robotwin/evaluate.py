"""Run the unchanged official XPL episode evaluator with an external policy."""
import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import threading
import traceback

BENCHMARK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCHMARK_DIR.parents[1]))
from benchmarks.robotwin import protocol
from benchmarks.robotwin.adapter import Model
from benchmarks.robotwin.summarize import validate_seed_rejection
from cogact.inference.client import ModelClient
from cogact.inference.provenance import runtime_metadata
from benchmarks.provenance import write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--server", required=True)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--task-configs", nargs="+", choices=protocol.TASK_CONFIGS)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--sim-workers", "--workers", dest="sim_workers", type=int,
                        default=protocol.DEFAULT_SIM_WORKERS)
    parser.add_argument("--seed-start", type=int, default=protocol.SEED_START)
    parser.add_argument("--execute-steps", type=int, default=protocol.EXECUTE_STEPS)
    parser.add_argument("--max-seed-attempts", type=int, default=5000)
    args = parser.parse_args(argv)
    args.runtime = args.runtime.resolve()
    args.output = args.output.resolve()
    if args.episodes is None:
        args.episodes = 1 if args.mode == "smoke" else protocol.EPISODES
    args.task_configs = args.task_configs or (
        ["demo_clean"] if args.mode == "smoke" else list(protocol.TASK_CONFIGS)
    )
    if not 1 <= args.episodes <= protocol.EPISODES:
        parser.error(f"episodes must be in [1, {protocol.EPISODES}]")
    if args.sim_workers < 1 or args.max_seed_attempts < args.episodes:
        parser.error("sim-workers must be positive; max-seed-attempts must cover the requested episodes")
    if not 1 <= args.execute_steps <= protocol.ROBOT_CHUNK_SIZE:
        parser.error(f"execute-steps must be in [1, {protocol.ROBOT_CHUNK_SIZE}]")
    if not 0 <= args.seed_start < args.seed_start + args.max_seed_attempts <= 2**32:
        parser.error("The attempted seed range must fit in uint32")
    for values in (args.tasks, args.task_configs):
        if values is not None and len(values) != len(set(values)):
            parser.error("Duplicate task or task-config selection")

    import yaml
    catalog = args.runtime / "RoboTwin/env_cfg/eval/all_tasks.yml"
    all_tasks = yaml.safe_load(catalog.read_text())["tasks"]
    args.tasks = args.tasks or (all_tasks[:1] if args.mode == "smoke" else all_tasks)
    if not set(args.tasks) <= set(all_tasks):
        parser.error("Unknown tasks: " + ", ".join(sorted(set(args.tasks) - set(all_tasks))))
    return args


def initialize_worker(stop_event):
    global STOP
    STOP = stop_event


class ObservedEnvironment:
    """Delegate without altering upstream objects; retain counters and exceptions.

    The official evaluator catches rollout exceptions. This observer lets the
    caller reject engineering errors instead of publishing them as valid failures.
    Success is always read from upstream eval_success, never recomputed here.
    """
    def __init__(self, env):
        self.env = env
        self.reset_attempt()

    def reset_attempt(self):
        """Clear local observations before setup, which may itself reject a seed."""
        self.errors = []
        self.steps = 0
        self.success_step = None
        self.step_limit = None
        self.instruction = None

    def __getattr__(self, name):
        attr = getattr(self.env, name)
        if not callable(attr):
            return attr

        def observed(*args, **kwargs):
            try:
                result = attr(*args, **kwargs)
            except Exception as exc:
                self.errors.append({"method": name, "type": type(exc).__name__,
                                    "message": str(exc), "traceback": traceback.format_exc()})
                raise
            if name == "setup_demo":
                self.steps = 0
                self.success_step = None
                self.step_limit = self.env.step_lim
            if name == "set_instruction":
                self.instruction = kwargs["instruction"]
            if name == "take_action":
                self.steps = self.env.take_action_cnt
                if self.env.eval_success and self.success_step is None:
                    self.success_step = self.steps
            return result
        return observed


class ObservedClient:
    _robotwin_protocol = "ws"

    def __init__(self, client):
        self.client = client
        self.errors = []
        self.calls = 0

    def call(self, *args, **kwargs):
        self.calls += 1
        try:
            return self.client.call(*args, **kwargs)
        except Exception as exc:
            self.errors.append({"method": kwargs.get("func_name", "call"),
                                "type": type(exc).__name__, "message": str(exc),
                                "traceback": traceback.format_exc()})
            raise


@contextmanager
def policy_client(model, case_id):
    """Use the public XPL server/client APIs, one session per simulation."""
    from client_server.ws import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=30)
        client = WsModelClient(
            url=server.url, evaluation_id="cogact-release", trial_id=case_id,
            action_case_id=case_id, request_timeout_s=660,
        )
        try:
            yield ObservedClient(client)
        finally:
            client.close()
    finally:
        # Stop the server even if constructing or closing the client failed.
        try:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result(timeout=45)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            loop.close()


def validate_episode(result, env, client):
    errors = list(env.errors) + list(client.errors)
    if result["type"] == "seed_skipped":
        # Expert candidates are not model episodes. Keep the original exception
        # evidence, and use the same admission checks when aggregating the log.
        result.update(steps=env.steps, policy_calls=client.calls, seed_rejection_details=errors)
        try:
            validate_seed_rejection(result)
        except ValueError as exc:
            raise RuntimeError(f"Invalid seed rejection: {result}") from exc
        return
    if result["type"] != "episode_done" or errors:
        raise RuntimeError(f"Invalid episode: {result}; errors={errors}")
    if result["success"] != (env.success_step is not None):
        raise RuntimeError("Official result differs from observed success counter")
    if not result["success"] and env.steps != env.step_limit:
        raise RuntimeError("Rollout stopped before its horizon without success (possible swallowed error)")
    if not env.instruction or env.instruction == result.get("task"):
        raise RuntimeError("Official instruction generation fell back to the task name")


def run_task(args, task, config, model_class=Model):
    """Admit seeds in order and let the official evaluator own each rollout."""
    root = args.runtime / "RoboTwin"
    os.chdir(root)  # Official asset/config paths are relative to the benchmark.
    sys.path[:0] = [str(args.runtime / "XPolicyLab"), str(root / "scripts"), str(root)]
    import eval_policy_xpolicylab as official

    case_id = f"{config}-{task}"
    path = args.output / (case_id + ".jsonl")
    user = dict(task_name=task, task_config=config, policy_name="cogact", ckpt_setting="ema")
    task_args, _ = official.load_task_args(user)
    task_args["eval_mode"] = True
    task_args["eval_video_log"] = False  # Logging only; no simulator dynamics override.
    instruction_type = official.resolve_eval_instruction(user, task_args)
    counter = mp.get_context("spawn").Value("i", 0)
    completed = 0
    with ExitStack() as resources:
        transport = resources.enter_context(ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG))
        if transport.metadata != args.model_identity:
            raise RuntimeError("Model identity changed between evaluation startup and task client")
        env = ObservedEnvironment(official.class_decorator(task))
        resources.callback(official.safe_close_env, env)
        stream = resources.enter_context(path.open("x", buffering=1))
        model = model_class(transport, args.execute_steps)
        client = resources.enter_context(policy_client(model, case_id))
        for attempt in range(args.max_seed_attempts):
            if STOP.is_set():
                return
            env.reset_attempt()
            client.errors.clear()
            client.calls = 0
            seed = args.seed_start + attempt
            result = dict(task=task, task_config=config, seed=seed)
            try:
                result.update(official.run_one_batch_episode(
                    0, completed, seed, task, env, copy.deepcopy(task_args), client,
                    action_type=protocol.ACTION_TYPE, frequency=protocol.FREQUENCY, expert_check=True,
                    video_size=None, instruction_type=instruction_type,
                    # Upstream also uses this value to generate instruction candidates.
                    test_num=protocol.INSTRUCTION_CANDIDATES, episode_counter=counter,
                ))
                validate_episode(result, env, client)
            except Exception:
                result.update(
                    type="error", errors=env.errors + client.errors,
                    traceback=traceback.format_exc(),
                )
                stream.write(json.dumps(result) + "\n")
                raise
            if result["type"] == "episode_done":
                result.update(
                    episode_index=completed, steps=env.steps, success_step=env.success_step,
                    step_limit=env.step_limit, instruction=env.instruction,
                    **model.episode_fields(),
                )
                completed += 1
            # Rejected seeds do not consume admission slots (including eval-setup rejection).
            counter.value = completed
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            print(f"{case_id}: {completed}/{args.episodes}, seed={seed}, {result['type']}", flush=True)
            if completed == args.episodes:
                return case_id
        raise RuntimeError(
            f"{case_id}: exhausted {args.max_seed_attempts} seeds with only {completed} episodes"
        )


def run_tasks(args, model_class=Model):
    # Keep task-level dispatch for an equivalent comparison with the original
    # evaluation's seed selection. See protocol.py for the scheduling rationale.
    context = mp.get_context("spawn")
    stop = context.Event()
    with ProcessPoolExecutor(
        max_workers=args.sim_workers, mp_context=context,
        initializer=initialize_worker, initargs=(stop,),
    ) as pool:
        futures = [
            pool.submit(run_task, args, task, config, model_class)
            for config in args.task_configs for task in args.tasks
        ]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            # Drain active episodes; queued tasks stop before admitting more seeds.
            stop.set()
            for future in futures:
                future.cancel()
            raise


def run(args, model_class=Model):
    from benchmarks.robotwin.setup.runtime import validate_runtime

    installation = validate_runtime(args.runtime)
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        metadata = client.metadata
    args.model_identity = metadata
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "benchmark": "robotwin_xpl", "mode": args.mode,
        "tasks": args.tasks, "task_configs": args.task_configs, "episodes": args.episodes,
        "upstream": {name: installation["versions"][name] for name in ("robotwin", "xpolicylab")},
        "seed_start": args.seed_start, "max_seed_attempts": args.max_seed_attempts,
        "execute_steps": args.execute_steps, "prediction_steps": protocol.ROBOT_CHUNK_SIZE,
        "instruction_candidates": protocol.INSTRUCTION_CANDIDATES, "expert_check": True,
        "sim_workers": args.sim_workers, "step_unit": "target_action_calls", "action_type": protocol.ACTION_TYPE,
        "installation": installation,
        "model": metadata,
        "simulator": runtime_metadata(BENCHMARK_DIR, "numpy", "scipy", "Pillow", "sapien",
                                      "mplib", "nvidia-curobo", "warp-lang", "pytorch3d", "xpolicylab"),
        "results": [f"{config}-{task}.jsonl" for config in args.task_configs for task in args.tasks],
    }
    write_json(args.output / "manifest.json", manifest)
    try:
        run_tasks(args, model_class)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "incomplete"
        manifest["error"] = traceback.format_exc()
        raise
    finally:
        write_json(args.output / "manifest.json", manifest)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
