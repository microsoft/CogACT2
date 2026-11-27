"""Verify native layout results and summarize the requested RoboDojo evaluation."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.robodojo import protocol


def result_path(task, seed):
    return Path("eval_result/RoboDojo") / task / "CogACT2/arx_x5" / f"{seed}_rdj_v0" / "release/_result.json"


def budgets(tasks, seeds, episodes):
    if (not tasks or any(t not in protocol.NATIVE_EPISODES for t in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError("Expected distinct RoboDojo task names")
    if (not seeds or any(type(s) is not int or s not in protocol.SEEDS for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct evaluation seeds in 0, 1, 2")
    if episodes is not None and (type(episodes) is not int or episodes < 1):
        raise ValueError("Episode cap must be positive")
    return {(t, s): min(protocol.NATIVE_EPISODES[t], episodes or protocol.NATIVE_EPISODES[t])
            for t in tasks for s in seeds}


def read_cell(path, count):
    native = json.loads(path.read_text())
    details = native["details"]
    if (type(native["eval_time"]) is not int or native["eval_time"] != count
            or set(details) != {str(i) for i in range(count)}):
        raise ValueError(f"Incomplete episode coverage in {path}")
    layouts = set()
    scores = []
    successes = 0
    for row in details.values():
        layout, success, score = row["layout_id"], row["success"], row["score"]
        if type(layout) is not int or layout < 0 or layout in layouts:
            raise ValueError(f"Invalid or duplicate layout ID in {path}")
        if (type(success) is not bool or type(score) not in (int, float)
                or not 0 <= score <= 1 or (success and score != 1)):
            raise ValueError(f"Invalid episode success/score in {path}")
        layouts.add(layout)
        successes += success
        scores.append(score)
    # One cell covers one task configuration and one layout seed. Success earns
    # 1.0 credit. A failed episode can still earn partial credit under the task's rules.
    # success_rate is the fraction of episodes that succeeded. score is mean credit out of 100.
    success_rate = successes / count
    score = 100 * mean(scores)
    if (not math.isclose(native["success_rate"], success_rate, abs_tol=1e-7)
            or not math.isclose(native["score"], score, abs_tol=1e-5)):
        raise ValueError(f"Native aggregates disagree with episode records in {path}")
    return dict(episodes=count, successes=successes, success_rate=success_rate, score=score)


def summarize(path):
    path = Path(path)
    run = json.loads(path.read_text())
    if run["benchmark"] != "RoboDojo" or run["status"] != "complete":
        raise ValueError("Expected a completed RoboDojo manifest")
    plan = budgets(run["tasks"], run["seeds"], run["episode_cap"])
    completed = [(r["task"], r["seed"]) for r in run["results"]]
    if len(completed) != len(plan) or set(completed) != set(plan):
        raise ValueError("Manifest task/seed coverage differs from the requested scope")
    cells = {key: read_cell(path.parent / result_path(*key), count) for key, count in plan.items()}
    total = sum(plan.values())
    successes = sum(c["successes"] for c in cells.values())
    full = plan == budgets(protocol.NATIVE_EPISODES, protocol.SEEDS, None)
    # observed_score and observed_success_rate give each completed episode equal weight,
    # including when only a subset of tasks, seeds or layouts was requested.
    summary = dict(scope="full" if full else "subset", episodes=total, successes=successes,
                   observed_success_rate=successes / total,
                   observed_score=sum(c["episodes"] * c["score"] for c in cells.values()) / total,
                   cells=[dict(task=t, seed=s, **c) for (t, s), c in cells.items()])
    if full:
        dimensions = {}
        for dim, tasks in protocol.DIMENSIONS.items():
            rows = [cells[t, s] for t in tasks for s in protocol.SEEDS]
            if dim == "Generalization":
                # Of each task's 50 episodes per seed, 25 are base and 25 are random.
                # Each half therefore contributes half of that task's score for the seed.
                rows.extend(cells[t + "_random", s] for t in tasks for s in protocol.SEEDS)
            # With equal quotas, this is equivalent to averaging seeds 0, 1 and 2
            # for each task, then averaging the tasks equally within this dimension.
            dimensions[dim] = {k: mean(c[k] for c in rows) for k in ("success_rate", "score")}
        # Each of the five dimensions contributes 20% to both overall metrics.
        summary.update(dimensions=dimensions,
                       overall={k: mean(d[k] for d in dimensions.values()) for k in ("success_rate", "score")})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(summarize(parser.parse_args().manifest), indent=2, allow_nan=False))
