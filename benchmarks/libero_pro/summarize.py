"""Validate complete selected coverage and report Pro cells and dimension scores."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.libero_pro import protocol
from benchmarks.libero_common import results


def summarize(manifest):
    level = manifest.get("dispatch_level")
    if level != "task":
        raise ValueError("Only task-level Pro results can be scored")
    if manifest.get("dispatch_units") != len(manifest["results"]):
        raise ValueError("Missing or extra Pro dispatch results")
    summary = results.summarize(manifest)
    for row in manifest["results"]:
        if row["suite"] not in protocol.SUITES or type(row["task_id"]) is not int or not 0 <= row["task_id"] < 10:
            raise ValueError("Unknown Pro task")
        base, dimension = protocol.SUITES[row["suite"]]
        if row["base_suite"] != base or row["dimension"] != dimension:
            raise ValueError("Pro cell labels do not match suite")
        if row["max_steps"] != protocol.MAX_STEPS[base]:
            raise ValueError("Pro horizon does not match protocol")
        if not 1 <= row["episodes"] <= protocol.EPISODES or row["init_rows"] != list(range(row["episodes"])):
            raise ValueError("Pro episodes must use ordered init rows without wrapping")
    dimensions = {}
    for dimension in protocol.DIMENSIONS:
        cells = {suite: count for suite, count in summary["suites"].items()
                 if protocol.SUITES[suite][1] == dimension}
        if cells:
            dimensions[dimension] = {
                "cells": cells,
                "macro_success_rate_percent": sum(c["success_rate_percent"] for c in cells.values()) / len(cells),
            }
    expected = {(suite, task) for suite in protocol.SUITES for task in range(10)}
    observed = {(row["suite"], row["task_id"]) for row in manifest["results"]}
    full = observed == expected and all(row["episodes"] == protocol.EPISODES for row in manifest["results"])
    summary.update(dimensions=dimensions, full_coverage=full, dispatch_level=level,
                   coverage="four dimensions / 8000 episodes" if full else "selected subset",
                   macro_success_rate_percent=sum(d["macro_success_rate_percent"] for d in dimensions.values()) / len(dimensions))
    for field in ("environment_lifecycle", "dispatch_units", "sim_workers", "evaluation_seconds"):
        if field in manifest:
            summary[field] = manifest[field]
    return summary


if __name__ == "__main__":
    results.main(summarize)
