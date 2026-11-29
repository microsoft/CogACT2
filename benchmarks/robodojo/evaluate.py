"""Evaluate CogACT with RoboDojo's native single-environment rollout."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cogact.inference.client import ModelClient
from cogact.inference.provenance import runtime_metadata
from benchmarks.provenance import upstream_identity, write_json
from benchmarks.robodojo import protocol
from benchmarks.robodojo.summarize import budgets, read_cell, result_path

HERE = Path(__file__).resolve().parent


def check_layouts(assets, task, seed, count, *, smoke):
    layout_dir = assets / "Eval_Layout/RoboDojo/arx_x5" / str(seed)
    prefix = f"{task}_"
    layouts = [path for path in layout_dir.glob(f"{prefix}*.json")
               if path.stem.removeprefix(prefix).isdecimal() and path.is_file()]
    if len(layouts) < count:
        raise FileNotFoundError(f"Expected {count} layouts for {task} in {layout_dir}, found {len(layouts)}")
    if not smoke:
        return

    # The native SeedManager replays layouts in numeric suffix order.
    layouts.sort(key=lambda path: int(path.stem.removeprefix(prefix)))
    for layout_path in layouts[:count]:
        layout = json.loads(layout_path.read_text())
        room = layout.get("Room")
        if room is not None:
            room_dir = assets / "Room"
            if room.get("random"):
                candidates = room_dir.glob("*/*.usd")
            else:
                room_dir /= room.get("default", "base0")
                candidates = room_dir.glob("*.usd")
            if not any(path.is_file() for path in candidates):
                raise FileNotFoundError(f"{layout_path.name} requires a room USD in {room_dir}")
        background = layout.get("Background")
        if background is not None:
            hdr = assets / "Background" / background.get("category_name", "brown_photostudio_02_16k.hdr")
            if not hdr.is_file():
                raise FileNotFoundError(f"{layout_path.name} requires {hdr}")


def runtime_sources(runtime, plan, *, smoke=False):
    import yaml

    root = runtime / "RoboDojo"
    xpl = root / "XPolicyLab"
    assets = root / "Assets"
    for path in (root / "src/eval_client/main.py", xpl / "policy/CogACT2/deploy.py",
                 assets / "Robots/x5/curobo.yml",
                 *(assets / d for d in ("Robots", "Object", "Material", "Eval_Layout"))):
        if not path.exists():
            raise FileNotFoundError(path)
    if yaml.safe_load((xpl / "policy/CogACT2/deploy.yml").read_text()).get("eval_batch"):
        raise ValueError("Expected the native single-environment CogACT2 deployment")
    inventory = json.loads(subprocess.check_output([
        sys.executable, str(root / "scripts/internal/task_inventory.py"), "--format", "json"]))
    runnable = {row["name"] for row in inventory["tasks"] if row["runnable"]}
    quotas = yaml.safe_load((root / "task/RoboDojo/config/_task.yml").read_text())
    for (task, seed), count in plan.items():
        native = quotas["tasks"].get(task, {}).get("eval_nums", quotas["common"]["eval_nums"])
        if task not in runnable or native != protocol.NATIVE_EPISODES[task]:
            raise ValueError(f"Runtime inventory or episode budget differs for {task}")
        check_layouts(assets, task, seed, count, smoke=smoke)
    return root


def render_device(uuid):
    summary = subprocess.check_output(["vulkaninfo", "--summary"], text=True, timeout=30)
    for index, info in re.findall(r"^GPU(\d+):(.*?)(?=^GPU\d+:|\Z)", summary, re.M | re.S):
        device = re.search(r"deviceUUID\s*=\s*([a-fA-F0-9-]+)", info)
        if device and "gpu-" + device[1].lower() == uuid.lower():
            return int(index)
    raise RuntimeError(f"Vulkan does not expose CUDA device {uuid}")


async def run_cell(root, output, task, seed, count, render_gpu, model):
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    proc = None
    try:
        port = urlsplit(server.url).port
        # Use the original source for absolute paths and run-specific cwd for videos/results.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root, root / "XPolicyLab"))),
                   ROBODOJO_RENDER_GPU=str(render_gpu), EVAL_NUM=str(count), ROBODOJO_RUN_ID="release", EVAL_ENV_TYPE="sim",
                   PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        # The native parser reads --device as an abbreviation of --device_id before
        # IsaacLab registers --device. Its default already selects visible cuda:0.
        command = [sys.executable, "-u", str(HERE / "launch_sim.py"), str(root / "src/eval_client/main.py"),
                   "--task_name", task, "--env_cfg_type", "arx_x5", "--num_envs", "1",
                   "--enable_cameras", "--headless", "--device_id", "0",
                   "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
                   "--policy_name", "CogACT2", "--protocol", "ws", "--host", "127.0.0.1",
                   "--port", str(port), "--seed", str(seed), "--additional_info", "rdj_v0"]
        log = output / "logs" / f"{task}-{seed}.log"
        proc = await asyncio.create_subprocess_exec(*command, cwd=output, env=env,
                                                    stdout=asyncio.subprocess.PIPE, stderr=subprocess.STDOUT)
        # Native main catches arbitrary policy/physics errors and may advance the layout queue.
        # Stop on an engineering error even if a later layout could fill the requested quota.
        marker = b"[Eval] unhandled exception during reset/run_eval:"
        tail = b""
        with log.open("wb") as stream:
            while chunk := await proc.stdout.read(65536):
                stream.write(chunk)
                if marker in tail + chunk:
                    raise RuntimeError(f"Native evaluator encountered an error; see {log}")
                tail = (tail + chunk)[-len(marker):]
        if await proc.wait():
            raise RuntimeError(f"Native evaluator exited {proc.returncode}; see {log}")
        path = result_path(task, seed)
        return dict(task=task, seed=seed, path=str(path), **read_cell(output / path, count))
    finally:
        if proc is not None and proc.returncode is None:
            proc.kill()
            await proc.communicate()
        await server.stop()
        model.reset()


async def evaluate(args):
    from benchmarks.robodojo.adapter import Model

    smoke = args.mode == "smoke"
    tasks = args.tasks or (["stack_bowls"] if smoke else sorted(protocol.NATIVE_EPISODES))
    seeds = args.seeds or ([0] if smoke else list(protocol.SEEDS))
    cap = 1 if smoke and args.episodes is None else args.episodes
    plan = budgets(tasks, seeds, cap)
    if not 1 <= args.exec_steps <= protocol.ROBOT_CHUNK or args.sim_workers < 1:
        raise ValueError("Expected 1..30 exec steps and a positive simulator worker count")
    runtime, output = args.runtime.resolve(), args.output.resolve()
    root = runtime_sources(runtime, plan, smoke=smoke)
    xpl = root / "XPolicyLab"
    # Kit's simulator client and the policy server use different websockets APIs.
    # Upstream imports both XPolicyLab.utils and the top-level client_server.
    sys.path[:0] = [str(runtime / "ws-server"), str(root), str(xpl)]
    with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
        metadata = client.metadata
    gpu = os.environ["ROBODOJO_GPU"]
    render_gpu = render_device(gpu)
    manifest = dict(benchmark="RoboDojo", status="running", mode=args.mode,
                    tasks=tasks, seeds=seeds, episode_cap=cap, results=[],
                    model=metadata, robot="arx_x5", action_type="ee", control_hz=protocol.CONTROL_HZ,
                    policy_seed=protocol.POLICY_SEED, sampling=protocol.SEED_SCHEME,
                    execute_steps=args.exec_steps, sim_workers=args.sim_workers,
                    cuda_gpu=gpu, vulkan_gpu=render_gpu,
                    upstream={name: upstream_identity(path, protocol.PINS[name])
                              for name, path in (("robodojo", root), ("xpolicylab", xpl))},
                    assets_path=str((root / "Assets").resolve()), runtime=runtime_metadata(
                        HERE, "isaacsim", "isaaclab", "nvidia-curobo", "numpy", "scipy"))
    output.mkdir(parents=True, exist_ok=False)
    # A few native USD materials are referenced relative to cwd.
    (output / "Assets").symlink_to((root / "Assets").resolve(), target_is_directory=True)
    (output / "logs").mkdir()
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    slots = asyncio.Semaphore(args.sim_workers)

    async def run(task, seed, count):
        async with slots:
            with ModelClient(args.server, protocol.EXPECTED_MODEL_CONFIG) as client:
                if client.metadata != metadata:
                    raise RuntimeError("Model identity changed during evaluation")
                print(f"Running {task}, seed {seed}, {count} episodes", flush=True)
                row = await run_cell(root, output, task, seed, count, render_gpu, Model(client, args.exec_steps))
            manifest["results"].append(row)
            write_json(manifest_path, manifest)

    try:
        async with asyncio.TaskGroup() as group:
            for (task, seed), count in plan.items():
                group.create_task(run(task, seed, count))
    except BaseException:
        manifest["status"] = "failed"
        write_json(manifest_path, manifest)
        raise
    manifest["status"] = "complete"
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate"))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--server", required=True)
    parser.add_argument("--tasks", nargs="+", choices=sorted(protocol.NATIVE_EPISODES))
    parser.add_argument("--seeds", "--seed", nargs="+", type=int, choices=protocol.SEEDS)
    parser.add_argument("--episodes", type=int, help="Per task/seed cap on native episodes")
    parser.add_argument("--sim-workers", type=int, default=protocol.DEFAULT_SIM_WORKERS)
    parser.add_argument("--exec-steps", "--execute-steps", type=int, default=protocol.EXECUTE_STEPS)
    asyncio.run(evaluate(parser.parse_args()))
