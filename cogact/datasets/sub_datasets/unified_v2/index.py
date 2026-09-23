"""The episode table: what exists, how long it is, and where in the file it starts."""

import json
import os

import numpy as np


class LazyFrameIndex:
    """``(episode_id, frame_id)`` for a flat sample index, computed on demand."""

    __slots__ = ("_cum",)

    def __init__(self, lengths):
        lengths = np.asarray(lengths, dtype=np.int64)
        self._cum = np.zeros(lengths.shape[0] + 1, dtype=np.int64)
        np.cumsum(lengths, out=self._cum[1:])

    def __len__(self):
        return int(self._cum[-1])

    def __getitem__(self, i):
        n = int(self._cum[-1])
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(n))]
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"frame index {i} out of range for {n} frames")
        # `right` then -1: episodes with zero usable frames are skipped, and a
        # sample landing exactly on a boundary belongs to the later episode.
        ep = int(np.searchsorted(self._cum, i, side="right")) - 1
        return ep, int(i - self._cum[ep])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class EpisodeIndex:
    """Ordered episode entries for one leaf, plus the frame-offset translation."""

    def __init__(self, dataset_folder, spec_name, clean_only):
        self.dataset_folder = dataset_folder
        self.spec_name = spec_name
        self.clean_only = bool(clean_only)

        if not os.path.isdir(os.path.join(dataset_folder, "data")):
            raise ValueError(
                f"[{spec_name}] '{dataset_folder}' has no data/ subdir. dataset_folder "
                f"must point at a single leaf (one dataset/robot), e.g. "
                f"'<root>/RoboMIND2.0/franka_part1'."
            )

        entries = self._load_entries(dataset_folder)
        if self.clean_only:
            entries = [e for e in entries if self._is_clean(e)]
        if not entries:
            raise RuntimeError(
                f"[{spec_name}] found no episodes under {dataset_folder} "
                f"(clean_only={self.clean_only})"
            )

        # `window_starts`, not `starts`: this is the window's first frame *in
        # the h5/mp4*, a different thing from the flat sample offsets above.
        self.stems, self.window_starts, self.lengths = [], [], []
        self.instruction, self.instruction_pool = [], []
        for e in entries:
            stem = e["episode_name"]
            start = int(e.get("start_frame", 0))
            self.stems.append(stem)
            self.window_starts.append(start)
            self.lengths.append(int(e["end_frame"]) - start + 1)
            # Fallback instruction: the task token of the stem
            # ``{id:08d}-{task}__{embodiment}__episode{n}``.
            try:
                task = stem.split("-", 1)[1].split("__")[0]
            except IndexError:
                task = stem
            self.instruction.append(task.replace("_", " "))
            self.instruction_pool.append(e.get("instruction") or [])

        self.window_starts = np.asarray(self.window_starts, dtype=np.int64)

    # ------------------------------------------------------------------ #
    def __len__(self):
        return len(self.lengths)

    def h5_path(self, episode_id):
        """Derived, not stored: one string per episode is enough."""
        return os.path.join(self.dataset_folder, "data", self.stems[episode_id] + ".h5")

    def file_frame(self, episode_id, frame_id):
        """Window-relative ``frame_id`` -> index into the h5 / mp4."""
        return int(frame_id) + int(self.window_starts[episode_id])

    def window_end(self, episode_id, n_file_frames):
        """Exclusive last file frame of this window, clipped to the file.

        An action chunk must stop here, not at the file's end, or it runs on
        into the next window's motion.
        """
        return min(
            int(n_file_frames),
            int(self.window_starts[episode_id]) + int(self.lengths[episode_id]),
        )

    # ------------------------------------------------------------------ #
    def _load_entries(self, dataset_folder):
        """Ordered episode entries from ``episodes_all.json``."""
        jpath = os.path.join(dataset_folder, "episodes_all.json")
        if not os.path.exists(jpath):
            raise FileNotFoundError(
                f"[{self.spec_name}] requires episodes_all.json to enumerate episodes "
                f"without globbing; not found at {jpath}"
            )
        try:
            with open(jpath, "r", encoding="utf-8") as fp:
                data = json.load(fp)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"[{self.spec_name}] {jpath} is not valid JSON ({exc}); the index is "
                f"truncated upstream, not locally."
            ) from exc
        entries = data.get("episodes", [])
        named = [e for e in entries if e.get("episode_name")]
        if entries and not named:
            raise ValueError(
                f"[{self.spec_name}] no entry in {jpath} has 'episode_name' "
                f"(keys present: {sorted(entries[0])}). This leaf has not been "
                f"reprocessed to the current unified index format yet."
            )
        return named

    @staticmethod
    def _is_clean(entry):
        """clean/randomized flag from the structured ``label`` only."""
        for tok in entry.get("label") or []:
            t = str(tok)
            if t.startswith("clean"):
                return True
            if t.startswith("randomized"):
                return False
        return False
