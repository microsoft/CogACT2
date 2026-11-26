"""Report observed Plus suite/category scores with explicit denominators."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.libero_plus import protocol
from benchmarks.libero_common.results import (
    group_results, main, summarize as summarize_run,
)


def category_counts(rows):
    counts = {}
    for category, tasks in group_results(rows, "category").items():
        episodes = sum(row["episodes"] for row in tasks)
        successes = sum(row["successes"] for row in tasks)
        counts[category] = {"successes": successes, "episodes": episodes,
                            "success_rate_percent": 100 * successes / episodes}
    return counts


def add_categories(summary, rows):
    summary["categories"] = category_counts(rows)
    summary["suite_categories"] = {
        suite: category_counts(tasks)
        for suite, tasks in group_results(rows, "suite").items()
    }
    summary["score_aggregation"] = protocol.SCORE_AGGREGATION
    summary["sample_weighted_success_rate_percent"] = summary["success_rate_percent"]


def summarize(manifest):
    if (manifest.get("score_aggregation") != protocol.SCORE_AGGREGATION
            or manifest.get("instruction_mode") != protocol.INSTRUCTION_MODE):
        raise ValueError("Recorded format differs from the Plus protocol: require explicit aggregation and instruction_fixed")
    summary = summarize_run(manifest, aggregation=protocol.SCORE_AGGREGATION)
    return describe_results(manifest, summary)


def describe_results(manifest, summary):
    """Validate task/category labels and describe the recorded instruction protocol."""
    categories = {(row["suite"], row["task_id"]): row["category"] for row in manifest["selected_tasks"]}
    for row in manifest["results"]:
        if row.get("category") != categories[row["suite"], row["task_id"]]:
            raise ValueError("Result category does not match selected task")
    total_tasks = sum(protocol.SUITE_COUNTS.values())
    if (manifest["official_task_count"] != total_tasks
            or manifest["full_coverage"] != (len(manifest["selected_tasks"]) == total_tasks)):
        raise ValueError("Coverage label does not match official task count")
    summary["full_coverage"] = manifest["full_coverage"]
    summary["official_task_count"] = manifest["official_task_count"]
    summary["instruction_mode"] = manifest["instruction_mode"]
    add_categories(summary, manifest["results"])
    return summary


if __name__ == "__main__":
    main(summarize)
