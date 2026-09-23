from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

class EpisodicDataset(object):
    def __init__(self, dataset_folder, metadata_file, **kwargs):
        self.dataset_folder = dataset_folder
        self.metadata_file = metadata_file
        self.use_lmdb = False
        self.lmdb_path = None
        self.is_sharded_lmdb = False
        overwatch.info(f"Unimplemented params for dataset: {kwargs}")

    # ============== LMDB Methods ==============

    def init_lmdb(self, lmdb_path: str = None):
        """
        Initialize LMDB for this dataset. Called by subclass if use_lmdb=True.
        Note: This only sets up config. Actual LMDB env is lazily initialized per worker.

        Supports both single-file and sharded LMDB:
        - Single file: /path/to/lmdb/frames.lmdb
        - Sharded: /path/to/lmdb/ (with shard_index.json)
        """
        import os
        from cogact.datasets.utils.lmdb_utils import is_sharded_lmdb

        if lmdb_path is None:
            # Try sharded first, then single file
            lmdb_dir = os.path.join(self.dataset_folder, "lmdb")
            if os.path.exists(os.path.join(lmdb_dir, "shard_index.json")):
                lmdb_path = lmdb_dir
            else:
                lmdb_path = self.get_lmdb_default_path(self.dataset_folder)

        if not os.path.exists(lmdb_path):
            raise FileNotFoundError(f"LMDB path not found: {lmdb_path}")

        self.use_lmdb = True
        self.lmdb_path = lmdb_path
        self.is_sharded_lmdb = is_sharded_lmdb(lmdb_path)
        self._lmdb_instance = None  # Per-instance, lazily initialized per worker

        mode_str = "sharded" if self.is_sharded_lmdb else "single-file"
        overwatch.info(f"[{self.__class__.__name__}] LMDB mode enabled ({mode_str}), path: {lmdb_path}")

    def get_or_init_lmdb_env(self):
        """
        Lazy init LMDB env for current worker process.
        Each DataLoader worker needs its own LMDB environment.

        Returns a per-instance LMDBFrameReader (supports both single-file and sharded).
        Multiple dataset instances in the same worker will each hold their own
        LMDBFrameReader, avoiding the global singleton conflict.
        """
        if self._lmdb_instance is None:
            import os
            from cogact.datasets.utils.lmdb_utils import LMDBFrameReader
            # Resolve lmdb_dir: LMDBFrameReader expects a directory
            if os.path.isdir(self.lmdb_path) and not self.lmdb_path.endswith('.lmdb'):
                lmdb_dir = self.lmdb_path
            else:
                lmdb_dir = os.path.dirname(self.lmdb_path)
            self._lmdb_instance = LMDBFrameReader(lmdb_dir)
        return self._lmdb_instance

    @staticmethod
    def get_lmdb_key(video_path: str, view_name: str, frame_idx: int) -> str:
        """
        Generate LMDB key. Subclasses should override to customize key format.
        Used by both build and load to ensure consistency.
        """
        return f"{video_path}:{view_name}:{frame_idx:05d}"

    @staticmethod
    def get_shard_key(video_path: str) -> str:
        """
        Return the key used for shard routing.
        Subclasses must implement this if using sharded LMDB (build or read).

        Example: "362/1122353" -> "362" (use first level directory)
        """
        raise NotImplementedError(
            "Subclass must implement get_shard_key() to use sharded LMDB"
        )

    @classmethod
    def get_lmdb_video_list(cls, dataset_folder: str, metadata_file: str) -> list:
        """
        Return list of videos to process for LMDB build.

        Returns:
            List of (video_path, view_name, video_file_path) tuples:
            - video_path: Unique video identifier (relative path)
            - view_name: Camera view name
            - video_file_path: Absolute path to video file (dataset_folder + relative path)
        """
        raise NotImplementedError("Subclass must implement get_lmdb_video_list()")

    @classmethod
    def get_lmdb_default_path(cls, dataset_folder: str) -> str:
        """Return default LMDB storage path."""
        import os
        return os.path.join(dataset_folder, "lmdb", "frames.lmdb")
        
    
    # Returns the number of episodes
    def __len__(self):
        raise NotImplementedError
    
    # Returns a list of lengths of each episode
    def get_lengths(self):
        raise NotImplementedError
    
    def get_episode_frame_indices(self):
        lengths = self.get_lengths()
        indices = []
        for episode_id, length in enumerate(lengths):
            for frame_id in range(length):
                indices.append((episode_id, frame_id))
        return indices
    
    # deprecated in favor of get_frame
    def get_item_frame(self, episode_id, frame_id, action_past_window_size=0, action_future_window_size=0, image_past_window_size=0, image_future_window_size=0):
        return self.get_frame(episode_id, frame_id, action_chunk_size=action_future_window_size+1 if action_future_window_size > 0 else 0)
    
    # Returns data for a specific frame in an episode
    def get_frame(self, episode_id, frame_id, action_chunk_size=0):
        raise NotImplementedError
    
    def get_item_episode(self, episode_id):
        raise NotImplementedError
    
    def load(self, dataset_folder, metadata_file):
        raise NotImplementedError
