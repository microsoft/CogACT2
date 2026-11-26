# Source: cogact/inference/first_frame_memory.py at 35837164
"""Session-scoped first observations owned by the inference engine."""

import copy
import threading
import numpy as np

from ..utils.first_frame import head_index, insert_item


class FirstFrameMemory:
    def __init__(self, config):
        self.config = config
        self._sessions = {}
        self._lock = threading.RLock()

    def reset(self, session_ids=None):
        with self._lock:
            if session_ids is None:
                self._sessions.clear()
            else:
                for session_id in session_ids:
                    self._sessions.pop(session_id, None)

    @staticmethod
    def validate_session_id(session_id):
        if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 256:
            raise ValueError("first_frame requires a nonempty session_id (at most 256 characters) per episode")

    def assemble(self, session_id, images, image_types, intrinsics=None, extrinsics=None, view_calib_valid=None,
                 observation_frame_id=None, return_offset=False):
        """Snapshot the anchor and its native-frame offset atomically for a request."""
        from ..models.vl_encoder.feature_types import FeatureType as FT
        self.validate_session_id(session_id)
        relative = self.config["t"] == "relative"
        if relative and (type(observation_frame_id) is not int or observation_frame_id < 0):
            raise ValueError("first_frame.t=relative requires a nonnegative integer observation_frame_id")
        if image_types is None or len(images) != len(image_types):
            raise ValueError("first_frame requires one image_type per input image")
        if FT.IMAGE_INITIAL_HEAD in image_types:
            raise ValueError("The engine owns first_frame; send current views and optional history only")
        hi = head_index(image_types)
        for name, values in (("intrinsics", intrinsics), ("extrinsics", extrinsics), ("view_calib_valid", view_calib_valid)):
            if values is not None and len(values) != len(images):
                raise ValueError(f"{name} must match the input image count, including history")
        for values, shapes in ((intrinsics, ((3, 3),)), (extrinsics, ((3, 4), (4, 4)))):
            for value in values if values is not None else ():
                array = np.asarray(value)
                if array.shape not in shapes or not np.isfinite(array).all():
                    raise ValueError("First-frame camera metadata must contain finite camera matrices")
        if view_calib_valid is not None:
            if intrinsics is None or extrinsics is None:
                raise ValueError("view_calib_valid requires camera matrices")
            if any(not isinstance(value, (bool, np.bool_)) for value in view_calib_valid):
                raise ValueError("view_calib_valid entries must be boolean")
        layout = (tuple(image_types), intrinsics is not None, extrinsics is not None, view_calib_valid is not None)
        with self._lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self.config["max_sessions"]:
                    # Silently evicting a live session would replace its first
                    # frame with a mid-episode observation on the next request.
                    raise ValueError("first_frame session capacity reached; reset completed session_ids")
                self._sessions[session_id] = (
                    layout, images[hi].copy(),
                    copy.deepcopy(intrinsics[hi]) if intrinsics is not None else None,
                    copy.deepcopy(extrinsics[hi]) if extrinsics is not None else None,
                    bool(view_calib_valid[hi]) if view_calib_valid is not None else None,
                    observation_frame_id,
                )
            stored_layout, first, first_k, first_e, first_valid, first_frame_id = self._sessions[session_id]
            if layout != stored_layout:
                raise ValueError("Camera layout changed within a first_frame session; start a new session_id")
            offset = first_frame_id - observation_frame_id if relative else None
            if relative and offset > 0:
                raise ValueError("observation_frame_id precedes the session anchor; reset the session")
            # Snapshot before queuing/forward: reset cannot change an in-flight input.
            first, first_k, first_e = first.copy(), copy.deepcopy(first_k), copy.deepcopy(first_e)
        index = len(images)
        result = (
            insert_item(images, first, index),
            insert_item(image_types, FT.IMAGE_INITIAL_HEAD, index),
            insert_item(intrinsics, first_k, index) if intrinsics is not None else None,
            insert_item(extrinsics, first_e, index) if extrinsics is not None else None,
            insert_item(view_calib_valid, first_valid, index) if view_calib_valid is not None else None,
        )
        return result + (offset,) if return_offset else result
