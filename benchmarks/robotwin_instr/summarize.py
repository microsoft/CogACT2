"""Validate RoboTwin-Instr episode records and report the macro score over modes and tasks."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.robotwin_instr.protocol import SUITE_BLOCKS


def read_episodes(path, manifest):
    """Check artifact identity, coverage and policy outcomes independently of admission."""
    path = Path(path)
    if manifest["status"] != "complete":
        raise ValueError("Incomplete/error run: no publishable score")
    specs = manifest["tasks"]
    if not specs or len({s["task"] for s in specs}) != len(specs):
        raise ValueError("Missing or duplicate tasks")
    expected = {f"{s['task']}/seed-{ep['seed']}.json" for s in specs for ep in s["episodes"]}
    if set(manifest["results"]) != expected:
        raise ValueError("Missing or extra episode artifacts")
    records = {}
    for spec in specs:
        if "block_ids" not in spec:
            raise ValueError("Current RoboTwin-Instr results require explicit block_ids")
        block_ids = spec["block_ids"]
        if (spec["blocks"] != manifest["blocks"]
                or not block_ids or block_ids != sorted(set(block_ids))
                or any(type(block) is not int or not 0 <= block < spec["blocks"] for block in block_ids)
                or len({ep["seed"] for ep in spec["episodes"]}) != len(spec["episodes"])):
            raise ValueError("Inconsistent block count or duplicate seeds")
        rows = []
        for episode in spec["episodes"]:
            name = f"{spec['task']}/seed-{episode['seed']}.json"
            data = (path.parent / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != manifest["results"][name]:
                raise ValueError("Episode artifact changed after evaluation")
            row = json.loads(data)
            if (any(row.get(k) != v for k, v in episode.items())
                    or row["task_config"] != spec["task_config"]
                    or type(row["success"]) is not bool
                    or row["status"] != ("success" if row["success"] else "failure")
                    or any(key.endswith("error") for key in row)):
                raise ValueError("Seed, mode, task identity mismatch or execution error")
            steps = row["action_calls"]
            if (type(steps) is not int or not 1 <= steps <= spec["step_limit"]
                    or row["step_limit"] != spec["step_limit"]
                    or row["success_step"] != (steps if row["success"] else None)
                    or row["instruction_type"] != manifest["instruction_type"]
                    or not isinstance(row["instruction"], str) or not row["instruction"].strip()):
                raise ValueError("Invalid instruction, budget or success step")
            rows.append(row)
        records[spec["task"]] = rows
    return records


def score_episodes(manifest, records):
    """Aggregate validated episodes with equal modes per task and equal tasks."""
    # Run manifests without a suite identifier use the 20-block protocol.
    suite = manifest.get("suite", "20-blocks")
    if suite not in SUITE_BLOCKS or not 1 <= manifest["blocks"] <= SUITE_BLOCKS[suite]:
        raise ValueError("Invalid seed suite or block count")
    suite_blocks = SUITE_BLOCKS[suite]
    tasks = {}
    for spec in manifest["tasks"]:
        rows = records[spec["task"]]
        block_ids = spec["block_ids"]
        modes = {}
        for block in block_ids:
            group = [r for r in rows if r["block"] == block]
            if len(group) != len(spec["modes"]) or {r["mode"] for r in group} != set(spec["modes"]):
                raise ValueError("Incomplete or unbalanced instruction block")
        if len(rows) != len(block_ids) * len(spec["modes"]):
            raise ValueError("Unexpected episodes outside the planned blocks")
        for mode in spec["modes"]:
            group = [r for r in rows if r["mode"] == mode]
            modes[mode] = dict(successes=sum(r["success"] for r in group), episodes=len(group),
                               success_rate=mean(r["success"] for r in group))
        tasks[spec["task"]] = dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                                   success_rate=mean(m["success_rate"] for m in modes.values()), modes=modes,
                                   blocks=len(block_ids), all_success_blocks=sum(
                                       all(r["success"] for r in rows if r["block"] == block)
                                       for block in block_ids))
    all_tasks_complete = set(tasks) == set(manifest["suite_tasks"])
    full_suite = (all_tasks_complete and manifest["blocks"] == suite_blocks
                  and all(t["blocks"] == suite_blocks for t in tasks.values()))
    if manifest["full_suite"] != full_suite:
        raise ValueError("Full-suite declaration differs from coverage")
    successes = sum(t["successes"] for t in tasks.values())
    episodes = sum(t["episodes"] for t in tasks.values())
    return dict(benchmark="robotwin-instr", suite=suite, tasks=tasks, successes=successes, episodes=episodes,
                full_suite=full_suite, overall_success_rate=mean(t["success_rate"] for t in tasks.values())
                if full_suite else None, selected_task_mean=mean(t["success_rate"] for t in tasks.values()),
                pooled_episode_success_rate=successes / episodes,
                score_definition="Equal modes within each task; equal weight across the six tasks",
                step_unit="target_action_calls")


def summarize_manifest(path, manifest):
    """Validate the current admission protocol and score its recorded artifacts."""
    if manifest.get("expert_mode") != "initialize_only":
        raise ValueError("Current RoboTwin-Instr results require explicit initialize_only expert mode")
    limit = manifest.get("expert_attempt_limit", 1)
    if type(limit) is not int or limit != 1 or manifest.get("oracle_failures"):
        raise ValueError("Initialization-only runs must not retry expert verdicts")
    records = read_episodes(path, manifest)
    for rows in records.values():
        for row in rows:
            if (row.get("expert_mode") != "initialize_only"
                    or row.get("expert_completed") is not True
                    or type(row.get("expert_plan_success")) is not bool
                    or type(row.get("oracle_attempt", 1)) is not int
                    or row.get("oracle_attempt", 1) != 1):
                raise ValueError("Invalid initialization-only episode admission")
    return dict(score_episodes(manifest, records), expert_mode="initialize_only")


def summarize(path):
    path = Path(path)
    return summarize_manifest(path, json.loads(path.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.manifest), indent=2))
