"""Frame reading for the unified corpus: backends and decode/h5 overlap."""

import os
import threading

import numpy as np

from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

BACKENDS = ("decord", "vlaframe")


class VideoUnreadable(Exception):
    """This frame could not be produced. The dataset turns it into a retry."""


def _to_rgb(frame):
    """Normalise a decoded frame to HxWx3 uint8 RGB.

    Same three fixups ``load_video_frame`` does, in the same order, so a
    grayscale or RGBA leaf reads identically through every backend.
    """
    if frame.ndim == 2:
        from skimage.color import gray2rgb
        frame = gray2rgb(frame)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    return frame


class VideoFrameReader:
    """One per dataset instance; its decoders are per process, built on first use.

    ``read([(path, frame), ...])`` returns one HxWx3 uint8 array per request, in
    request order, whichever backend and however many threads are in play.
    """

    def __init__(self, *, spec_name="", backend="decord", index_path=None,
                 decode_workers=0, decode_threads=1):
        if backend not in BACKENDS:
            raise ValueError(
                f"[{spec_name}] video_backend must be one of {list(BACKENDS)}, "
                f"got {backend!r}")
        if backend == "vlaframe":
            if not index_path:
                raise ValueError(
                    f"[{spec_name}] video_backend='vlaframe' requires "
                    f"video_index_path (a .vfi built by `vlaframe index`).")
            if not os.path.exists(index_path):
                raise FileNotFoundError(
                    f"[{spec_name}] video_index_path {index_path!r} does not exist. "
                    f"Build it with `vlaframe index <leaf> <out.vfi>`; falling back "
                    f"to decord per frame would only show up as one leaf being "
                    f"mysteriously slow.")
        self.spec_name = spec_name
        self.backend = backend
        self.index_path = index_path
        self.decode_workers = int(decode_workers)
        self.decode_threads = int(decode_threads)
        self._pid = None
        self._vfi = None
        self._vfi_all = []
        self._executor = None

    # ------------------------------------------------------------------ #
    # Process-local state
    # ------------------------------------------------------------------ #
    def _ensure_local(self):
        """(Re)build decoders and the thread pool for *this* process."""
        pid = os.getpid()
        if self._pid == pid:
            return
        self._pid = pid
        self._vfi = threading.local()
        self._vfi_all = []
        if self.decode_workers >= 1:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(
                max_workers=self.decode_workers,
                thread_name_prefix=f"vid-{self.spec_name}")
        else:
            self._executor = None

    def _reader(self):
        """This thread's ``vlaframe.FrameReader``."""
        reader = getattr(self._vfi, "reader", None)
        if reader is None:
            from vlaframe import FrameReader
            reader = FrameReader(self.index_path, threads=self.decode_threads)
            self._vfi.reader = reader
            self._vfi_all.append(reader)
        return reader

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_pid"] = None
        state["_vfi"] = None
        state["_vfi_all"] = []
        state["_executor"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        for reader in self._vfi_all or []:
            try:
                reader.close()
            except Exception:
                # `IndexFile.close()` raises BufferError while a numpy view onto
                # the mmap is still alive. Nothing is leaked that process exit
                # will not reclaim, and refusing to shut down over it would be
                # worse than the leak.
                pass
        self._vfi_all = []
        self._vfi = None
        self._pid = None

    # ------------------------------------------------------------------ #
    # One request
    # ------------------------------------------------------------------ #
    def _one(self, path, frame_index):
        if self.backend == "vlaframe":
            return self._one_vlaframe(path, frame_index)
        return self._one_decord(path, frame_index)

    @staticmethod
    def _clamp(frame_index, n_frames):
        """v1's clamp, kept verbatim: a request past the end reads the last frame.

        The alternative (raise) would turn every off-by-one at a window boundary
        into a retry, changing which samples a run sees.
        """
        return max(0, min(int(frame_index), int(n_frames) - 1))

    def _one_decord(self, path, frame_index):
        import decord
        reader = decord.VideoReader(path)
        frame = reader[self._clamp(frame_index, len(reader))].asnumpy()
        del reader
        return _to_rgb(frame)

    def _one_vlaframe(self, path, frame_index):
        reader = self._reader()
        # `index.find`, not `reader.vid_of`: the latter raises KeyError on a miss
        # and never returns None, which made the guard below dead code -- a video
        # missing from the index escaped past the dataset's retry layer as a
        # KeyError instead of becoming a retry. `find` returns None, so the
        # branch is live and `on_missing_video` behaves as documented.
        vid = reader.index.find(str(path))
        if vid is None:
            raise VideoUnreadable(
                f"[{self.spec_name}] {path} is not in {self.index_path}")
        n = reader.n_frames(vid)
        return _to_rgb(reader.rgb(vid, self._clamp(frame_index, n)))

    # ------------------------------------------------------------------ #
    # start / join
    # ------------------------------------------------------------------ #
    def start(self, requests):
        """Begin reading ``[(path, frame_index), ...]``; return a handle."""
        self._ensure_local()
        if self._executor is None:
            return ("lazy", list(requests))
        return ("futures", [self._executor.submit(self._one, p, f)
                            for p, f in requests])

    def join(self, handle):
        kind, payload = handle
        if kind == "lazy":
            return [self._one(p, f) for p, f in payload]
        # `result()` re-raises inside this thread; the dataset's retry layer
        # sees the same exception type it would have seen serially.
        return [fut.result() for fut in payload]

    def read(self, requests):
        return self.join(self.start(requests))
