"""Run whole LIBERO tasks and record results as workers finish."""
from contextlib import ExitStack
import json
from multiprocessing import get_context


def collect_task_results(args, selected, manifest, evaluate_task, report_progress):
    """Check each worker's model identity and flush its accepted result to disk."""
    jobs = [(args, task) for task in selected]
    workers = manifest["sim_workers"]
    with ExitStack() as stack:
        if workers > 1:
            # Spawn keeps MuJoCo/EGL state local to each simulator.
            pool = stack.enter_context(get_context("spawn").Pool(workers))
            results = pool.imap_unordered(evaluate_task, jobs)
        else:
            results = map(evaluate_task, jobs)
        log = stack.enter_context((args.output / "episodes.jsonl").open("x"))
        for row, model in results:
            if "model" in manifest and manifest["model"] != model:
                raise RuntimeError("Model identity changed during evaluation")
            manifest["model"] = model
            manifest["results"].append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            report_progress(len(manifest["results"]), len(jobs), row)
