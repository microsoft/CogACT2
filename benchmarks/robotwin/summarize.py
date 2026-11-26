"""Validate complete RoboTwin runs and report their observed scores."""
import argparse
import json
from pathlib import Path


def validate_seed_rejection(row):
    """Honor upstream admission without hiding policy, action or cleanup errors."""
    reason = row.get("reason")
    details = row.get("seed_rejection_details")
    steps, policy_calls = row.get("steps"), row.get("policy_calls")
    if (type(steps) is not int or steps != 0
            or type(policy_calls) is not int or policy_calls != 0
            or not isinstance(details, list)):
        raise ValueError("Seed rejection requires explicit zero counters and a diagnostic list")
    if reason not in ("unstable", "expert_failed", "expert_error") or row.get("errors"):
        raise ValueError("Invalid seed rejection or model episode already started")
    if reason == "expert_error" and not details:
        raise ValueError("Expert rejection is missing its diagnostics")
    for error in details:
        if (error.get("method") not in ("setup_demo", "play_once")
                or not error.get("type") or not error.get("traceback")
                or reason == "expert_failed"
                or (reason == "unstable" and error["type"] != "UnStableError")):
            raise ValueError("Seed rejection contains an error outside the official expert gate")


def read_episodes(path, manifest, config, task):
    """Validate one task's admission log before allowing its episodes into a score."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    admitted = []
    for attempt, row in enumerate(rows):
        if (row["seed"] != manifest["seed_start"] + attempt
                or (row["task_config"], row["task"]) != (config, task)):
            raise ValueError("Seed sequence or task identity mismatch")
        if row["type"] == "seed_skipped":
            validate_seed_rejection(row)
            continue
        if row["type"] != "episode_done" or type(row["success"]) is not bool:
            raise ValueError("Engineering error or invalid episode")
        steps, horizon, success_step = row["steps"], row["step_limit"], row["success_step"]
        if not (type(steps) is int and type(horizon) is int and 0 < steps <= horizon):
            raise ValueError("Invalid target action counter")
        if ((row["success"] and (type(success_step) is not int or success_step != steps))
                or (not row["success"] and (success_step is not None or steps != horizon))):
            raise ValueError("Inconsistent success step / truncation")
        if row["episode_index"] != len(admitted):
            raise ValueError("Duplicate/missing episode index")
        admitted.append(row)
    if len(admitted) != manifest["episodes"]:
        raise ValueError("Incomplete task")
    return admitted, len(rows) - len(admitted)


def read_run(path):
    """Read the complete manifest and validate each task's admission log once."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete run: no publishable score")
    groups = {}
    expected = {
        f"{config}-{task}.jsonl": (config, task)
        for config in manifest["task_configs"] for task in manifest["tasks"]
    }
    if set(manifest["results"]) != set(expected) or len(manifest["results"]) != len(expected):
        raise ValueError("Missing or duplicated task artifacts")
    total_rejected = 0
    for name, (config, task) in expected.items():
        admitted, rejected = read_episodes(path.parent / name, manifest, config, task)
        groups.setdefault(config, {})[task] = admitted
        total_rejected += rejected
    return manifest, groups, total_rejected


def score_episodes(manifest, groups, total_rejected):
    result = {"benchmark": "robotwin_xpl", "step_unit": "target_action_calls",
              "seed_rejections": total_rejected, "configs": {}}
    for config, tasks in groups.items():
        rows = [row for records in tasks.values() for row in records]
        successes = sum(row["success"] for row in rows)
        scores = {
            "successes": successes, "episodes": len(rows), "success_rate": successes / len(rows),
            "tasks": {
                name: sum(r["success"] for r in records) / len(records)
                for name, records in tasks.items()
            },
        }
        result["configs"][config] = scores
    result["mean_success_rate"] = sum(s["success_rate"] for s in result["configs"].values()) / len(groups)
    result["scope"] = {"tasks": manifest["tasks"], "episodes_per_task": manifest["episodes"], "mode": manifest["mode"]}
    return result


def summarize(path):
    return score_episodes(*read_run(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.manifest), indent=2))
