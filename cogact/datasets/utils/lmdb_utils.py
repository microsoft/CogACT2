"""
LMDB utilities for loading video frames.

Supports both:
- Single-file LMDB (original mode)
- Sharded LMDB (for large datasets)

Usage:
    Each EpisodicDataset instance holds its own LMDBFrameReader via
    ``get_or_init_lmdb_env()``.  LMDBFrameReader auto-detects single-file
    vs sharded mode and lazily opens per-worker LMDB environments indexed
    by ``lmdb_dir``, so multiple datasets can coexist in the same
    DataLoader worker without conflicts.
"""

import cv2
import io
import json
import numpy as np
import os
import threading
from typing import Callable, Dict, Optional

# Thread-local storage for per-worker LMDB environments.
# Used by LMDBFrameReader._get_worker_envs() to hold a
# dict-of-dicts: {lmdb_dir: {shard_id_or_"single": lmdb.Environment}}.
_lmdb_env_local = threading.local()


def _default_shard_key_func(video_path: str) -> str:
    """Default shard key function: use first level directory."""
    return video_path.split('/')[0]


class LMDBFrameReader:
    """
    LMDB frame reader with lazy initialization.

    Supports both single-file and sharded LMDB (auto-detected).
    Each DataLoader worker gets its own LMDB environments.
    Environments are opened lazily on first access.
    """

    def __init__(self, lmdb_dir: str, shard_key_func: Callable[[str], str] = None):
        """
        Initialize the multi-shard LMDB reader.

        Args:
            lmdb_dir: Directory containing shard_index.json and shard_XXX folders
            shard_key_func: Function to extract shard key from video_path.
                           If None, will try to load from shard_index.json or use default.
        """
        self.lmdb_dir = lmdb_dir
        index_path = os.path.join(lmdb_dir, "shard_index.json")

        if os.path.exists(index_path):
            # Multi-shard mode
            with open(index_path) as f:
                index = json.load(f)
            # Support both old ("task_to_shard") and new ("shard_key_to_shard_id") format
            self.shard_key_to_shard_id = index.get("shard_key_to_shard_id") or index.get("task_to_shard")
            self.num_shards = index["num_shards"]
            self.is_sharded = True

            # Try to get shard_key_func from dataset class if specified
            if shard_key_func is not None:
                self.shard_key_func = shard_key_func
            elif "dataset_class" in index:
                self.shard_key_func = self._load_shard_key_func(index["dataset_class"])
            else:
                self.shard_key_func = _default_shard_key_func

            print(f"[LMDBFrameReader] Loaded {self.num_shards} shards from {lmdb_dir}")
        else:
            # Single-file fallback
            single_path = os.path.join(lmdb_dir, "frames.lmdb")
            if os.path.exists(single_path):
                self.single_lmdb_path = single_path
                self.is_sharded = False
                self.shard_key_func = shard_key_func or _default_shard_key_func
                print(f"[LMDBFrameReader] Using single LMDB: {single_path}")
            else:
                raise FileNotFoundError(f"No LMDB found in {lmdb_dir}")

        # Auto-detect storage mode from lmdb_meta.json (frame_jpeg vs chunked_video).
        meta_path = os.path.join(lmdb_dir, "lmdb_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.storage_mode = meta.get("storage_mode", "frame_jpeg")
            self.chunk_size = meta.get("chunk_size", None)
            if self.storage_mode == "chunked_video":
                assert self.chunk_size is not None and self.chunk_size > 0, (
                    f"lmdb_meta.json declares storage_mode='chunked_video' but "
                    f"chunk_size is missing/invalid: {self.chunk_size}"
                )
                print(
                    f"[LMDBFrameReader] storage_mode=chunked_video, "
                    f"chunk_size={self.chunk_size}"
                )
        else:
            self.storage_mode = "frame_jpeg"
            self.chunk_size = None

    def _load_shard_key_func(self, dataset_class_name: str) -> Callable[[str], str]:
        """Return the common shard-key convention used by retained datasets."""
        return _default_shard_key_func

    def _get_worker_envs(self) -> Dict:
        """Get the envs dict for current worker (thread-local).

        Uses a per-lmdb_dir dict so multiple LMDBFrameReader instances
        (e.g. from different datasets in a MultipleWeightedDataset) can
        coexist within the same DataLoader worker without clearing each
        other's environments.
        """
        if not hasattr(_lmdb_env_local, 'all_envs'):
            _lmdb_env_local.all_envs = {}
        if self.lmdb_dir not in _lmdb_env_local.all_envs:
            _lmdb_env_local.all_envs[self.lmdb_dir] = {}
        return _lmdb_env_local.all_envs[self.lmdb_dir]

    def _open_shard(self, shard_id: int):
        """Open a shard's LMDB environment."""
        import lmdb
        shard_path = os.path.join(
            self.lmdb_dir, f"shard_{shard_id:03d}", "frames.lmdb"
        )
        return lmdb.open(
            shard_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def _open_single(self):
        """Open single-file LMDB environment."""
        import lmdb
        return lmdb.open(
            self.single_lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def get(self, key: str, video_path: str = None) -> Optional[bytes]:
        """
        Get value by key, routing to correct shard.

        Args:
            key: LMDB key, format: "{video_path}:{view_name}:{frame_idx:05d}"
            video_path: Optional video_path for shard routing (extracted from key if None)

        Returns:
            JPEG bytes or None if not found
        """
        envs = self._get_worker_envs()

        if self.is_sharded:
            if video_path is None:
                video_path = key.rsplit(':', 2)[0]

            shard_key = self.shard_key_func(video_path)
            shard_id = int(self.shard_key_to_shard_id[shard_key])

            if shard_id not in envs:
                envs[shard_id] = self._open_shard(shard_id)

            with envs[shard_id].begin(write=False) as txn:
                return txn.get(key.encode('utf-8'))
        else:
            if 'single' not in envs:
                envs['single'] = self._open_single()

            with envs['single'].begin(write=False) as txn:
                return txn.get(key.encode('utf-8'))

    def get_frame(self, video_path: str, view_name: str, frame_idx: int,
                   key_func: Callable = None) -> Optional[np.ndarray]:
        """
        Get decoded frame as numpy array.

        Args:
            video_path: e.g., "362/1122353"
            view_name: e.g., "head_color"
            frame_idx: Global frame index
            key_func: Optional (video_path, view_name, frame_idx) -> str.
                      If None, uses default "{video_path}:{view_name}:{frame_idx:05d}".

        Returns:
            Frame as numpy array (H, W, 3) in RGB format, or None if not found
        """
        if self.storage_mode == "chunked_video":
            return self._get_frame_from_chunk(video_path, view_name, frame_idx, key_func)

        if key_func is not None:
            key = key_func(video_path, view_name, frame_idx)
        else:
            key = self._default_key_func(video_path, view_name, frame_idx)
        jpeg_bytes = self.get(key, video_path=video_path)

        if jpeg_bytes is None:
            return None

        img_buffer = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_buffer, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return img

    @staticmethod
    def _default_key_func(video_path: str, view_name: str, idx: int) -> str:
        """Default key format, identical to EpisodicDataset.get_lmdb_key."""
        return f"{video_path}:{view_name}:{idx:05d}"

    def _get_frame_from_chunk(self, video_path: str, view_name: str, frame_idx: int,
                              key_func: Callable = None) -> Optional[np.ndarray]:
        """
        Decode a single frame from a chunk-of-mp4-bytes stored in LMDB.

        Each value in the LMDB is a self-contained mp4 of `chunk_size` frames
        (the last chunk may be shorter). The frame at global index `frame_idx`
        lives at chunk_id = frame_idx // chunk_size, local_idx = frame_idx %
        chunk_size.
        """
        import decord

        chunk_id = frame_idx // self.chunk_size
        local_idx = frame_idx % self.chunk_size

        kf = key_func if key_func is not None else self._default_key_func
        chunk_key = kf(video_path, view_name, chunk_id)
        mp4_bytes = self.get(chunk_key, video_path=video_path)
        if mp4_bytes is None:
            return None

        vr = decord.VideoReader(io.BytesIO(mp4_bytes))
        assert local_idx < len(vr), (
            f"local_idx={local_idx} out of range for chunk of length {len(vr)} "
            f"(key={chunk_key}, frame_idx={frame_idx}, chunk_size={self.chunk_size})"
        )
        frame = vr[local_idx].asnumpy()  # decord returns RGB
        del vr
        return frame


# ============== Utility Functions ==============

def is_sharded_lmdb(lmdb_path: str) -> bool:
    """Check if the LMDB path is a sharded LMDB directory."""
    if os.path.isdir(lmdb_path):
        return os.path.exists(os.path.join(lmdb_path, "shard_index.json"))
    else:
        parent_dir = os.path.dirname(lmdb_path)
        return os.path.exists(os.path.join(parent_dir, "shard_index.json"))
