"""Temporal resampling of the action window: native capture rate -> ``target_fps``."""

import numpy as np


class Resampler:
    def __init__(self, *, spec_name, fps=None, target_fps=None):
        self.spec_name = spec_name
        self.target_fps = None if target_fps is None else float(target_fps)
        self.fps = None if fps is None else float(fps)
        if self.target_fps is not None:
            if self.fps is None or self.fps <= 0:
                raise ValueError(
                    f"[{spec_name}] target_fps={target_fps} requires a positive native "
                    f"fps for this leaf; got {fps!r}. fps is a per-leaf fact and lives "
                    f"in unified_v2/specs.py."
                )
            if self.target_fps <= 0:
                raise ValueError(f"[{spec_name}] target_fps must be positive")

    @property
    def enabled(self):
        return self.target_fps is not None

    @property
    def native_frames_per_step(self):
        """``fps / target_fps`` -- native frames per one target-fps step."""
        if not self.enabled:
            return 1.0
        return self.fps / self.target_fps

    def headroom(self, min_action_length):
        """Native frames an episode must retain to serve one sample."""
        if not self.enabled:
            return int(min_action_length)
        return max(1, int(np.ceil(min_action_length * self.native_frames_per_step)))

    def window(self, t0, window_end, chunk):
        """Native frame indices realising ``chunk + 1`` steps at ``target_fps``."""
        target = chunk + 1
        remain = max(int(window_end) - int(t0), 0)
        step = self.native_frames_per_step
        if not self.enabled or abs(step - 1.0) < 1e-9:
            return t0 + np.arange(min(target, remain)), False
        if step > 1.0:
            off = np.round(np.arange(target) * step).astype(np.int64)
            return t0 + off[off < remain], False
        span = int(np.ceil(chunk * step)) + 1
        return t0 + np.arange(min(span, remain)), True
