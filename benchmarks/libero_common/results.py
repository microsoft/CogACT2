"""Validate complete LIBERO-family results and summarize the observed scores."""
import argparse
import json
from pathlib import Path


def task_result(success_steps, policy):
    """Summarize a finished task, including episodes that reached their horizon."""
    episodes = len(success_steps)
    successes = sum(step is not None for step in success_steps)
    return dict(success_steps=success_steps, episodes=episodes, successes=successes,
                success_rate=successes / episodes, model_calls=policy.calls, control_steps=policy.steps)


def group_results(rows, field):
    """Group task records without changing their order or contents."""
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return groups


def validate_counts(manifest):
    """Require complete task coverage and consistent episode counts."""
    if manifest.get("status") != "completed" or manifest.get("mode") not in ("smoke", "evaluate"):
        raise ValueError("Only completed model evaluations can be scored")
    if "selected_tasks" in manifest:
        planned = manifest["selected_tasks"]
        expected = {(row["suite"], row["task_id"]) for row in planned}
        if not expected or len(expected) != len(planned):
            raise ValueError("Empty or duplicate task selection")
    else:
        expected = {(suite, task) for suite in manifest["suites"] for task in manifest["tasks"]}
    seen = set()
    for row in manifest["results"]:
        identity = row["suite"], row["task_id"]
        if identity in seen or identity not in expected:
            raise ValueError("Duplicate or unexpected task result")
        seen.add(identity)
        episodes, successes = row["episodes"], row["successes"]
        if (
            type(episodes) is not int or type(successes) is not int
            or not 0 <= successes <= episodes or episodes <= 0
        ):
            raise ValueError("Invalid episode counts")
        if (
            episodes != manifest["config"]["eval"]["n_eval"]
            or abs(successes / episodes - row["success_rate"]) > 1e-10
        ):
            raise ValueError("Count / protocol / success-rate mismatch")
    if seen != expected:
        raise ValueError("Missing task results")


def validate_results(manifest):
    """Require explicit budgets and per-episode evidence in current results."""
    validate_counts(manifest)
    limits = manifest.get("max_steps_by_suite")
    if (not isinstance(limits, dict) or set(limits) != set(manifest["suites"])
            or any(type(limit) is not int or limit <= 0 for limit in limits.values())):
        raise ValueError("Current results require explicit positive max_steps_by_suite")
    for row in manifest["results"]:
        if row.get("max_steps") != limits[row["suite"]]:
            raise ValueError("Task step limit does not match run protocol")
        if "success_steps" not in row:
            raise ValueError("Current results require per-episode success_steps")
        validate_success_steps(row, row["max_steps"])


def summarize(manifest, *, aggregation="sample_weighted"):
    validate_results(manifest)
    return summarize_counts(manifest, aggregation=aggregation)


def summarize_counts(manifest, *, aggregation="sample_weighted"):
    """Aggregate validated task counts; retain explicitly recorded protocol metadata."""
    if aggregation != "sample_weighted":
        raise ValueError(f"Unsupported score aggregation: {aggregation}")
    suites = {}
    for suite, rows in group_results(manifest["results"], "suite").items():
        successes = sum(row["successes"] for row in rows)
        episodes = sum(row["episodes"] for row in rows)
        suites[suite] = {
            "successes": successes,
            "episodes": episodes,
            "success_rate_percent": 100 * successes / episodes,
        }

    total_successes = sum(count["successes"] for count in suites.values())
    total_episodes = sum(count["episodes"] for count in suites.values())
    summary = {
        "mode": manifest["mode"],
        "suites": suites,
        "successes": total_successes,
        "episodes": total_episodes,
        "success_rate_percent": 100 * total_successes / total_episodes,
        "protocol": manifest["protocol"],
    }
    if manifest.get("max_steps_by_suite") is not None:
        summary["max_steps_by_suite"] = manifest["max_steps_by_suite"]
    if "control_mode" in manifest:
        summary["control_mode"] = manifest["control_mode"]
    if "action_execution" in manifest:
        summary["action_execution"] = manifest["action_execution"]
    return summary


def validate_success_steps(row, original_limit):
    """Check per-episode steps against counts, timeouts and the recorded budget."""
    steps = row["success_steps"]
    if (
        type(original_limit) is not int or original_limit <= 0
        or not isinstance(steps, list) or len(steps) != row["episodes"]
        or any(step is not None and (type(step) is not int or not 1 <= step <= original_limit)
               for step in steps)
    ):
        raise ValueError("Invalid per-episode success steps or original step limit")
    if sum(step is not None for step in steps) != row["successes"]:
        raise ValueError("Success steps do not match the recorded success count")
    # Every unsuccessful episode must have consumed the full original budget.
    if "control_steps" in row and sum(
        original_limit if step is None else step for step in steps
    ) != row["control_steps"]:
        raise ValueError("Success steps do not match the recorded control-step count")
    if "episode_steps" in row and row["episode_steps"] != [
        original_limit if step is None else step for step in steps
    ]:
        raise ValueError("Per-episode executed steps do not match success steps")
    if "first_success_step" in row and (row["episodes"] != 1 or row["first_success_step"] != steps[0]):
        raise ValueError("First success step does not match episode record")
    return steps


def suite_step_limit(value):
    """Parse one CLI limit, such as libero_spatial=220."""
    try:
        suite, limit = value.split("=")
        limit = int(limit)
        if not suite or limit <= 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Expected SUITE=POSITIVE_STEPS, e.g. libero_spatial=220")
    return suite, limit


def main(summarizer=summarize):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarizer(json.loads(args.manifest.read_text())), indent=2))
