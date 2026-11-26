"""FIFO batching of independent, single-sample model requests; no simulator imports."""
from concurrent.futures import Future
import math
import queue
import threading
import time


def batching_metadata(max_batch_size=1, batch_wait_ms=20):
    if type(max_batch_size) is not int or max_batch_size < 1:
        raise ValueError("max_batch_size must be a positive integer")
    if (type(batch_wait_ms) not in (int, float)
            or not math.isfinite(batch_wait_ms) or batch_wait_ms < 0):
        raise ValueError("batch_wait_ms must be finite and nonnegative")
    return {
        "batch_size": 1 if max_batch_size == 1 else None,
        "batching": {"max_batch_size": max_batch_size,
                     "batch_wait_ms": batch_wait_ms if max_batch_size > 1 else 0,
                     "padding": False,
                     "policy": "FIFO real requests" if max_batch_size > 1 else "single request"},
    }


class BatchQueue:
    """One thread owns the model; each request gets its own Future and seed.

    Wait at most batch_wait_ms after taking the first request, then run however
    many real requests arrived. More sims can fill a faster model's batches;
    waiting for a permanently full batch would deadlock small/tail workloads.
    A model failure rejects the batch, pending and future requests until restart.
    """

    def __init__(self, predict, max_batch_size=1, batch_wait_ms=20):
        settings = batching_metadata(max_batch_size, batch_wait_ms)["batching"]
        self.predict = predict
        self.maximum = settings["max_batch_size"]
        self.wait_seconds = settings["batch_wait_ms"] / 1000
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True, name="model-batch-worker")
        self.thread.start()

    def submit(self, inputs):
        if not inputs or any(not isinstance(v, list) or len(v) != 1 for v in inputs.values()):
            raise ValueError("Each decoded request field must be a single-sample list")
        future = Future()
        with self.lock:
            if self.error is not None:
                future.set_exception(self.error)
            elif self.closed:
                future.set_exception(RuntimeError("Batch queue closed"))
            else:
                self.queue.put((inputs, future))
        return future

    def predict_batch(self, batch):
        first_inputs, _ = batch[0]
        inputs = {key: [request[key][0] for request, _ in batch] for key in first_inputs}
        results = self.predict(inputs)
        if not isinstance(results, list) or len(results) != len(batch):
            raise RuntimeError("Model response count does not match batch")
        return results

    def run(self):
        carry = None
        while True:
            first = carry if carry is not None else self.queue.get()
            carry = None
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + self.wait_seconds
            closing = False
            while len(batch) < self.maximum:
                try:
                    item = self.queue.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                # Optional camera/history fields can differ. Keep FIFO order,
                # but run different schemas separately instead of inventing data.
                if item[0].keys() != first[0].keys():
                    carry = item
                    break
                batch.append(item)
            try:
                results = self.predict_batch(batch)
                for (_, future), result in zip(batch, results):
                    if not future.done():
                        future.set_result(result)
            except BaseException as exc:
                with self.lock:
                    self.error = exc
                    pending = batch + ([carry] if carry is not None else [])
                    while True:
                        try:
                            item = self.queue.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            pending.append(item)
                    for _, future in pending:
                        if not future.done():
                            future.set_exception(exc)
                return
            if closing:
                return

    def close(self):
        """Drain accepted requests, reject new submissions, then stop the thread."""
        with self.lock:
            if not self.closed:
                self.closed = True
                self.queue.put(None)
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError("Model batch thread did not stop within 30 seconds")
