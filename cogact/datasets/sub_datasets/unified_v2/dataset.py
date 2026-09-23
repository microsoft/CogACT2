"""Unified-format (processed_v2.0 / v3.0) episodic dataset -- one class, all leaves."""

import functools
import json
import os
import random
import zlib

import cv2
import numpy as np
from PIL import Image

from cogact.datasets.episodic_dataset import EpisodicDataset
from cogact.datasets.utils import action_state_transform
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.utils.action_norm import get_action_norm_key, load_action_norm
from cogact.datasets.utils.interpolation import pad_or_interpolate_action_chunk
from cogact.datasets.utils.video_utils import image_augmentation_with_params
from cogact.utils.camera_utils import world_3d_to_camera_3d
from cogact.overwatch import initialize_overwatch

from .cameras import CameraResolver, video_folder
from .index import EpisodeIndex, LazyFrameIndex
from .proprio import ProprioReader, arm_side, parse_meta
from .resample import Resampler
from .specs import UNIFIED_V2_SPECS
from .video import VideoFrameReader

overwatch = initialize_overwatch(__name__)

_BLACK_HW = (240, 320)


@functools.lru_cache(maxsize=2)
def _read_statistics_cached(statistics_path, mtime, size):
    """One parse of a statistics file, shared by every leaf of the mix."""
    with open(statistics_path, "r") as f:
        return json.load(f)


def _read_statistics(statistics_path):
    stat = os.stat(statistics_path)
    return _read_statistics_cached(statistics_path, stat.st_mtime_ns, stat.st_size)


# Per-leaf facts that `spec_overrides` may replace for one run. Deliberately a
# subset of `specs.SPEC_FACT_KEYS`: `cameras` / `camera_feature_types` are not
# here because changing which camera is which is a data-correctness question,
# not an experiment knob.
SPEC_OVERRIDABLE = frozenset({"action_source", "clean_only", "instruction_pick", "fps"})

# Qwen3-VL's patch_size(16) * merge_size(2). Landing on a multiple of this makes
# the processor's own `smart_resize` an identity, so the pixels are interpolated
# once here instead of twice.
_QWEN_GRID = 32


def resize_short_edge(img, short_edge, multiple=_QWEN_GRID):
    """Scale so the short edge is ``short_edge``; round the long edge to ``multiple``."""
    h, w = img.shape[:2]
    s = short_edge / min(h, w)
    if h <= w:
        dst = (short_edge, max(multiple, round(w * s / multiple) * multiple))
    else:
        dst = (max(multiple, round(h * s / multiple) * multiple), short_edge)
    if dst == (h, w):
        return img
    # INTER_AREA is the right kernel for downscaling and degenerates on upscale.
    interp = cv2.INTER_AREA if dst[0] < h else cv2.INTER_LINEAR
    return cv2.resize(img, (dst[1], dst[0]), interpolation=interp)


class FrameUnreadable(Exception):
    """This sample's payload could not be read; another frame will do.

    Deliberately distinct from a configuration error: the first is retried, the
    second must reach the user.
    """


class UnifiedV2EpisodicDataset(EpisodicDataset):
    """Meta-driven episodic dataset for the unified processed_v2.0 format."""

    def __init__(
        self,
        dataset_folder,
        metadata_file="",          # unused; kept for FrameDataset signature compat
        # --- leaf facts (from unified_v2/specs.py via the mixture entry) ---
        spec_name=None,
        fps=None,
        cameras=None,
        camera_feature_types=None,
        clean_only=False,
        action_source="state_next",
        instruction_pick="random",
        # --- action / state representation ---
        rotation_type="6d",
        translation_action_from_state_type="abs",
        rotation_action_from_state_type="abs",
        action_chunk_fill_mode="padding",
        action_chunk_size=30,
        min_action_length=1,
        target_fps=None,
        # --- pose source: "unified" (pose_unified) or "raw" (pose) ---
        pose_source="unified",
        # --- action reference frame: "robot"(world) or "camera" ---
        action_space="robot",
        # --- add the measured gripper to `current_state` (v1 has no such column) ---
        add_state_gripper=False,
        # --- views ---
        view_number=None,
        # --- images ---
        resize_short_edge=None,
        image_aug=False,
        image_augmentation_params=None,
        on_missing_video="retry",
        max_retry=8,
        # --- frame reading (speed only; defaults reproduce v1 exactly) ---
        # backend:  decord | vlaframe   (see unified_v2/video.py)
        video_backend="decord",
        video_index_path=None,
        video_index_dir=None,
        video_decode_workers=0,
        video_decode_threads=1,
        # h5:  file (lazy, v1) | bytes (one read of the whole file)
        h5_read_mode="file",
        # --- pre-decoded frames instead of mp4 (see the LMDB section below) ---
        use_lmdb=False,
        lmdb_path=None,
        # --- instruction ---
        instruction_prefix="",
        use_episode_json_instruction=True,
        # --- misc ---
        random_drop_state_rate=0.0,
        # --- experiment escape hatch for the per-leaf facts (see below) ---
        spec_overrides=None,
        # --- normalization ---
        use_action_norm=False,
        use_state_norm=False,
        norm_type="gaussian",
        norm_clip_value=100.0,
        norm_statistics_file="dataset_statistics.json",
        norm_base_name=None,
        norm_variant=None,
        **kwargs,
    ):
        super().__init__(dataset_folder, metadata_file, **kwargs)
        self.spec_name = spec_name or os.path.basename(os.path.normpath(dataset_folder))

        # `spec_overrides` is the ONLY way to change a per-leaf fact for one run.
        # The four facts reach this constructor as the mixture entry's extra_args,
        # and FrameDataset lets extra_args win by *popping* the yaml value -- so
        # `datasets_params.UnifiedV2EpisodicDataset.action_source=state_same` is
        # not an error, it is a silent no-op (verified). Applied last so it wins,
        # and logged at warning level so it shows up in the run log.
        if spec_overrides:
            unknown = set(spec_overrides) - SPEC_OVERRIDABLE
            if unknown:
                raise ValueError(
                    f"[{self.spec_name}] spec_overrides only accepts "
                    f"{sorted(SPEC_OVERRIDABLE)}, got {sorted(unknown)}. Anything "
                    f"else is already settable through datasets_params."
                )
            # `null` is "use the spec's value", so an all-null block -- which is
            # what the yaml ships -- has to be indistinguishable from not
            # passing one at all. The four keys are spelled out in the yaml
            # because hydra's struct mode will not create a child key from the
            # command line, so `spec_overrides: null` there would make the
            # documented override syntax fail.
            spec_overrides = {k: v for k, v in spec_overrides.items() if v is not None}
        if spec_overrides:
            action_source = spec_overrides.get("action_source", action_source)
            clean_only = spec_overrides.get("clean_only", clean_only)
            instruction_pick = spec_overrides.get("instruction_pick", instruction_pick)
            fps = spec_overrides.get("fps", fps)
            overwatch.warning(
                f"[{self.spec_name}] spec_overrides={dict(spec_overrides)} -- this run "
                f"does NOT use unified_v2/specs.py's values for those keys."
            )

        self.rotation_type = rotation_type
        self.translation_action_from_state_type = translation_action_from_state_type
        self.rotation_action_from_state_type = rotation_action_from_state_type
        self.action_chunk_fill_mode = action_chunk_fill_mode
        self.action_chunk_size = action_chunk_size
        self.min_action_length = min_action_length
        assert pose_source in ("unified", "raw"), pose_source
        self.pose_source = pose_source
        assert action_space in ("robot", "camera"), action_space
        self.action_space = action_space
        self.action_source = action_source
        self.resize_short_edge = int(resize_short_edge) if resize_short_edge else None
        if self.resize_short_edge is not None and self.resize_short_edge % _QWEN_GRID:
            overwatch.warning(
                f"[{self.spec_name}] resize_short_edge={self.resize_short_edge} is not a "
                f"multiple of {_QWEN_GRID}; the VL processor will round it again and the "
                f"pixels get interpolated twice.")
        self.image_aug = image_aug
        self.image_augmentation_params = image_augmentation_params or {}
        if on_missing_video not in ("retry", "black"):
            raise ValueError(
                f"[{self.spec_name}] on_missing_video must be 'retry' or 'black', "
                f"got {on_missing_video!r}")
        self.on_missing_video = on_missing_video
        self.max_retry = int(max_retry)
        self.instruction_prefix = instruction_prefix
        if len(self.instruction_prefix) > 0 and not self.instruction_prefix.endswith(" "):
            self.instruction_prefix += " "
        self.use_episode_json_instruction = use_episode_json_instruction
        if instruction_pick == "first":
            instruction_pick = 0
        if instruction_pick != "random" and not isinstance(instruction_pick, int):
            raise ValueError(
                f"[{self.spec_name}] instruction_pick must be 'random', 'first' or an "
                f"int, got {instruction_pick!r}")
        self.instruction_pick = instruction_pick
        self.random_drop_state_rate = random_drop_state_rate
        self.use_action_norm = use_action_norm
        self.use_state_norm = use_state_norm
        self.norm_type = norm_type
        self.norm_clip_value = norm_clip_value
        self.norm_statistics_file = norm_statistics_file
        # `norm_base_name` spells out the whole prefix, so a mixed run would pin
        # every leaf to one leaf's numbers -- it is single-leaf only.
        # `norm_variant` is the per-leaf form: each leaf keeps its own name and
        # appends the variant suffix, so one mixed run can send all five RoboTwin
        # leaves to their own `__src_state_next__data_all` statistics.
        assert not (norm_base_name and norm_variant), (
            f"[{self.spec_name}] norm_base_name and norm_variant are mutually "
            f"exclusive: norm_base_name already spells out the full prefix."
        )
        self.norm_base_name = norm_base_name or (
            self.spec_name.replace("/", "_").lower() + (norm_variant or "")
        )

        # ---- episode index (no globbing; episodes_all.json is authoritative) --
        self.index = EpisodeIndex(dataset_folder, self.spec_name, clean_only)
        self.clean_only = clean_only

        # ---- structure, read once from the first episode's meta/ -------------
        self.meta = parse_meta(self.index.h5_path(0))

        self.resampler = Resampler(spec_name=self.spec_name, fps=fps, target_fps=target_fps)
        self.camera = CameraResolver(
            spec_name=self.spec_name, dataset_folder=dataset_folder, meta=self.meta,
            cameras=cameras, camera_feature_types=camera_feature_types,
            view_number=view_number, action_space=action_space,
        )
        self.reader = ProprioReader(
            spec_name=self.spec_name, pose_source=pose_source,
            action_source=action_source, add_state_gripper=add_state_gripper,
            h5_read_mode=h5_read_mode,
        )
        # Built after the CameraResolver: a backend that validates its index
        # coverage needs to know which views this run actually reads.
        # `video_index_dir` is the ergonomic form -- one directory of `<leaf with
        # / replaced by _>.vfi` files, so one config line serves every leaf.
        if video_index_path is None and video_index_dir:
            video_index_path = os.path.join(
                video_index_dir, self.spec_name.replace("/", "_") + ".vfi")
        self.video = VideoFrameReader(
            spec_name=self.spec_name, backend=video_backend,
            index_path=video_index_path,
            decode_workers=video_decode_workers,
            decode_threads=video_decode_threads,
        )
        # `action_next` is validated against a whole episode once, here, rather
        # than per sample -- see ProprioReader.probe_action_channel. The action
        # types go along because whether a bit-identical action channel is
        # degenerate or merely redundant depends on them.
        probe = self.reader.probe_action_channel(
            self.index.h5_path(0), self.meta,
            translation_action_from_state_type=self.translation_action_from_state_type,
            rotation_action_from_state_type=self.rotation_action_from_state_type,
        )
        # Diagnostics: retried frames are counted rather than silently absorbed.
        self._retry_count, self._retry_reasons = 0, {}

        # Computed once: `get_frame`'s retry path and gt_traj_viz both ask for
        # it, and it is one pass over every episode.
        head = self.resampler.headroom(self.min_action_length)
        self._lengths = [max(0, n - head) for n in self.index.lengths]

        overwatch.info(
            f"[{self.spec_name}] {len(self.index)} episodes, {sum(self._lengths)} "
            f"usable frames, n_arm={self.meta['n_arm']}, views={self.camera.selected} "
            f"(slots={self.camera.view_number}), action_source={action_source}"
            + (f" ({probe['action_path']}, max|action-state|="
               f"{probe['max_abs_diff_vs_state']:.2e})" if probe else "")
            + f", add_state_gripper={add_state_gripper}, target_fps={target_fps}"
        )

        if self.use_action_norm or self.use_state_norm:
            self.init_norm(dataset_folder)

        # LMDB last: `init_lmdb` logs, and it must not run before the index
        # exists (the video ids it keys on come from the episode stems).
        if use_lmdb:
            self.init_lmdb(lmdb_path)

    # ---- LMDB (pre-decoded frames) ------------------------------------- #
    # The base class owns the machinery; a subclass only says what a frame is
    # *called*. All three parts are keyed on names rather than positions so a
    # leaf's cameras cannot be silently swapped: video id "<leaf>/<episode stem>"
    # (leaf-qualified so one LMDB can hold several leaves), view name = the
    # camera name = the video directory name, and the FILE frame index -- not the
    # window-relative one, which differs by `start_frame` on windowed leaves.

    # Number of shard buckets a leaf's episodes are spread over. Sharding by
    # leaf alone looks natural but breaks the single-leaf build: every video
    # gets one key, so `--num_shards 32` fills exactly one shard. Bucketing by
    # episode id keeps the key leaf-qualified (a corpus-wide LMDB still never
    # mixes two leaves into one key) while giving the balancer something to
    # spread.
    LMDB_SHARD_BUCKETS = 64

    def get_or_init_lmdb_env(self):
        """Per-worker reader, built with **this class's** shard-key function."""
        if self._lmdb_instance is None:
            from cogact.datasets.utils.lmdb_utils import LMDBFrameReader
            lmdb_dir = (self.lmdb_path
                        if os.path.isdir(self.lmdb_path) and not self.lmdb_path.endswith(".lmdb")
                        else os.path.dirname(self.lmdb_path))
            self._lmdb_instance = LMDBFrameReader(
                lmdb_dir, shard_key_func=type(self).get_shard_key)
        return self._lmdb_instance

    def video_id(self, episode_id):
        return f"{self.spec_name}/{self.index.stems[episode_id]}"

    @staticmethod
    def get_lmdb_key(video_path, view_name, frame_idx):
        """Same format as ``EpisodicDataset.get_lmdb_key``; spelled out here
        because the builder resolves it from this class by name."""
        return f"{video_path}:{view_name}:{frame_idx:05d}"

    @classmethod
    def get_shard_key(cls, video_path):
        """``<leaf>/b<bucket>`` -- leaf-qualified, then bucketed by episode id."""
        leaf, _, stem = video_path.rpartition("/")
        head = stem.split("-", 1)[0]
        if head.isdigit():
            bucket = int(head) % cls.LMDB_SHARD_BUCKETS
        else:
            bucket = zlib.crc32(stem.encode("utf-8")) % cls.LMDB_SHARD_BUCKETS
        return f"{leaf}/b{bucket}"

    @classmethod
    def get_shard_assignment(cls, dataset_folder, metadata_file="", num_shards=1):
        """``shard_key -> shard_id``, balanced by frame count."""
        leaf = cls._leaf_from_folder(dataset_folder)
        index = EpisodeIndex(dataset_folder, leaf, clean_only=False)
        frames = {}
        for stem, n in zip(index.stems, index.lengths):
            key = cls.get_shard_key(f"{leaf}/{stem}")
            frames[key] = frames.get(key, 0) + int(n)
        load = [0] * max(int(num_shards), 1)
        assignment = {}
        for key, n in sorted(frames.items(), key=lambda kv: -kv[1]):
            sid = min(range(len(load)), key=lambda i: load[i])
            assignment[key] = sid
            load[sid] += n
        overwatch.info(
            f"[{leaf}] shard assignment: {len(assignment)} keys over {len(load)} shards, "
            f"frames per shard min={min(load)} max={max(load)}")
        return assignment

    @classmethod
    def get_lmdb_video_list(cls, dataset_folder, metadata_file=""):
        """``(video_id, view_name, mp4_path)`` for every frame source of a leaf."""
        leaf = cls._leaf_from_folder(dataset_folder)
        views = sorted(d[len("video_"):] for d in os.listdir(dataset_folder)
                       if d.startswith("video_")
                       and os.path.isdir(os.path.join(dataset_folder, d)))
        index = EpisodeIndex(dataset_folder, leaf, clean_only=False)
        out = []
        for stem in index.stems:
            for v in views:
                mp4 = os.path.join(dataset_folder, video_folder(v), f"{stem}.mp4")
                if os.path.exists(mp4):
                    out.append((f"{leaf}/{stem}", v, mp4))
        return out

    @staticmethod
    def _leaf_from_folder(dataset_folder):
        """``.../processed_v3.0/RoboTwin2.0/aloha-agilex`` -> ``RoboTwin2.0/aloha-agilex``."""
        norm = os.path.normpath(dataset_folder)
        for name in UNIFIED_V2_SPECS:
            if norm.endswith(os.sep + name.replace("/", os.sep)) or norm.endswith(name):
                return name
        parts = norm.split(os.sep)
        return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]

    # ------------------------------------------------------------------ #
    # Dataset protocol                                                    #
    # ------------------------------------------------------------------ #
    def __len__(self):
        return len(self.index)

    def get_lengths(self):
        """Frames of each episode that may *start* a sample.

        The tail that cannot start one is still reached, as action targets of
        chunks that begin earlier.
        """
        return self._lengths

    def get_episode_frame_indices(self):
        """A *view*, not a list -- see :class:`LazyFrameIndex`."""
        return LazyFrameIndex(self.get_lengths())

    def get_meta(self, episode_id):
        """Structure of this leaf. ``episode_id`` is accepted for API symmetry
        with ``robotwin_v2`` (and used by ``gt_traj_viz``); the meta is per leaf.
        """
        return self.meta

    def close(self):
        self.reader.close()
        video = getattr(self, "video", None)
        if video is not None:
            video.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def load(self, dataset_folder):
        self.index = EpisodeIndex(dataset_folder, self.spec_name, self.clean_only)
        head = self.resampler.headroom(self.min_action_length)
        self._lengths = [max(0, n - head) for n in self.index.lengths]

    # ------------------------------------------------------------------ #
    # Instruction                                                         #
    # ------------------------------------------------------------------ #
    def _pick(self, pool):
        if self.instruction_pick == "random":
            return pool[np.random.randint(len(pool))]
        return pool[min(self.instruction_pick, len(pool) - 1)]

    def _sample_instruction(self, episode_id):
        if not self.use_episode_json_instruction:
            return self.index.instruction[episode_id]
        pool = self.index.instruction_pool[episode_id]
        if pool:
            return self._pick(pool)
        # Fallback: the per-episode json, then the task token of the stem.
        jpath = os.path.join(
            self.index.dataset_folder, "episode", f"{self.index.stems[episode_id]}.json")
        if os.path.exists(jpath):
            import json
            with open(jpath, "r", encoding="utf-8") as fp:
                pool = json.load(fp)["episodes"][0].get("instruction") or []
            if pool:
                return self._pick(pool)
        return self.index.instruction[episode_id]

    # ------------------------------------------------------------------ #
    # Images                                                              #
    # ------------------------------------------------------------------ #
    def _read_images(self, episode_id, file_frame):
        """One decoded RGB frame per selected view, in ``cameras`` order."""
        return self._join_images(self._start_images(episode_id, file_frame))

    def _start_images(self, episode_id, file_frame):
        """Issue the reads and return a handle for :meth:`_join_images`."""
        if self.use_lmdb:
            return ("lmdb", episode_id, file_frame)
        stem = self.index.stems[episode_id]
        requests = []
        for v in self.camera.cameras:
            vpath = os.path.join(
                self.index.dataset_folder, video_folder(v["name"]), f"{stem}.mp4")
            requests.append((vpath, file_frame))
        return ("video", episode_id, file_frame, self.video.start(requests))

    def _join_images(self, handle):
        """Collect the started reads, applying this leaf's failure policy."""
        if handle[0] == "lmdb":
            return self._read_images_lmdb(handle[1], handle[2])
        _, episode_id, file_frame, started = handle
        stem = self.index.stems[episode_id]
        try:
            return self.video.join(started)
        except Exception:
            pass
        # Slow path: something failed. Re-read one view at a time so the error
        # names the camera, and so a single bad view does not cost the others.
        images = []
        for v in self.camera.cameras:
            name = v["name"]
            vpath = os.path.join(
                self.index.dataset_folder, video_folder(name), f"{stem}.mp4")
            try:
                images.append(self.video.read([(vpath, file_frame)])[0])
            except Exception as exc:
                images.append(self._on_view_failure(
                    "mp4", stem, name, episode_id, file_frame, exc))
        return images

    def _read_images_lmdb(self, episode_id, file_frame):
        reader = self.get_or_init_lmdb_env()
        stem = self.index.stems[episode_id]
        images = []
        for v in self.camera.cameras:
            name = v["name"]
            try:
                frame = reader.get_frame(
                    video_path=self.video_id(episode_id), view_name=name,
                    frame_idx=file_frame, key_func=self.get_lmdb_key,
                )
                if frame is None:
                    raise KeyError(self.get_lmdb_key(
                        self.video_id(episode_id), name, file_frame))
                images.append(frame)
            except Exception as exc:
                images.append(self._on_view_failure(
                    "lmdb", stem, name, episode_id, file_frame, exc))
        return images

    def _on_view_failure(self, where, stem, name, episode_id, file_frame, exc):
        if self.on_missing_video == "retry":
            raise FrameUnreadable(
                f"{where} view {name!r} @ ep{episode_id} f{file_frame}: "
                f"{type(exc).__name__}: {exc}") from exc
        overwatch.warning(
            f"[{self.spec_name}] {where} {stem} view {name!r} frame {file_frame} "
            f"unreadable ({type(exc).__name__}: {exc}); substituting a black frame")
        return np.zeros((*_BLACK_HW, 3), dtype=np.uint8)

    def _augment(self, image_list, instruction):
        """Photometric only -- geometry is `resize_short_edge`, applied before this.

        Kept separate so the sizes handed to `build_stacks` are never a function
        of what the colour jitter did.
        """
        if not self.image_aug:
            return image_list
        return [
            np.array(image_augmentation_with_params(
                [Image.fromarray(img)], instruction=instruction,
                **self.image_augmentation_params)[0])
            for img in image_list
        ]

    # ------------------------------------------------------------------ #
    # Main entry                                                          #
    # ------------------------------------------------------------------ #
    def get_frame(self, episode_id, frame_id, action_chunk_size=0, skip_video=False,
                  action_types=None):
        """One training sample."""
        lengths = self._lengths
        for attempt in range(self.max_retry + 1):
            try:
                return self._get_frame(episode_id, frame_id, action_chunk_size,
                                       skip_video, action_types)
            except FrameUnreadable as exc:
                self._retry_count += 1
                reason = str(exc).split(":")[-1].strip()[:60]
                self._retry_reasons[reason] = self._retry_reasons.get(reason, 0) + 1
                if attempt == self.max_retry:
                    raise
                if self._retry_count % 100 == 1:
                    overwatch.warning(
                        f"[{self.spec_name}] {self._retry_count} frames retried so far; "
                        f"reasons: {dict(sorted(self._retry_reasons.items(), key=lambda x: -x[1])[:5])}")
                for _ in range(32):
                    ep = int(np.random.randint(len(lengths)))
                    if lengths[ep] > 0:
                        episode_id, frame_id = ep, int(np.random.randint(lengths[ep]))
                        break

    def _get_frame(self, episode_id, frame_id, action_chunk_size=0, skip_video=False,
                   action_types=None):
        """``action_types`` fans one sampled window out over several representations."""
        if action_types is not None and (self.use_action_norm or self.use_state_norm):
            raise ValueError(
                f"[{self.spec_name}] action_types= fans out {len(action_types)} action "
                f"representations, but normalization is on and one `action_norm` is "
                f"fitted to exactly one of them. Normalizing all of them with it "
                f"would be silently wrong; build this dataset with use_action_norm=False."
            )
        meta = self.meta
        instruction = self._sample_instruction(episode_id)

        # `file_frame` needs only the episode table, so the decode can be issued
        # before the h5 is touched. The rng consumption order -- instruction,
        # then augment, then state drop -- is unchanged, because the augment
        # still runs on this thread after the join.
        file_frame = self.index.file_frame(episode_id, frame_id)
        started = None if skip_video else self._start_images(episode_id, file_frame)

        try:
            f = self.reader.open(episode_id, self.index.h5_path(episode_id))
            n_file = self.reader.n_frames(f)
        except FrameUnreadable:
            raise
        except Exception as exc:
            raise FrameUnreadable(
                f"h5 ep{episode_id} {self.index.stems[episode_id]}: "
                f"{type(exc).__name__}: {exc}") from exc

        window_end = self.index.window_end(episode_id, n_file)
        src_idx, needs_interp = self.resampler.window(
            file_frame, window_end, action_chunk_size)
        if len(src_idx) == 0:
            raise FrameUnreadable(
                f"ep{episode_id} frame {frame_id}: empty window "
                f"(file_frame={file_frame}, window_end={window_end})")

        try:
            window = self.reader.read_window(f, meta, src_idx)
            cam = self.reader.read_camera_frame(f, meta, file_frame)
        except (ValueError, KeyError):
            raise
        except Exception as exc:
            raise FrameUnreadable(
                f"h5 read ep{episode_id} f{file_frame}: {type(exc).__name__}: {exc}") from exc

        # ---- images ----
        # `src_hw` is the frame as decoded, which is the coordinate system the
        # stored intrinsic lives in; `dst_hw` is what the model sees. Both are
        # per view -- cameras inside one leaf disagree on resolution.
        n_cam = len(self.camera.cameras)
        if skip_video:
            image_list, image_mask, image_types = [], [], []
            src_hw = dst_hw = [_BLACK_HW] * n_cam
        else:
            images = self._join_images(started)
            src_hw = [im.shape[:2] for im in images]
            if self.resize_short_edge:
                images = [resize_short_edge(im, self.resize_short_edge) for im in images]
            dst_hw = [im.shape[:2] for im in images]
            image_list = self._augment(images, instruction)
            image_types = list(self.camera.feature_types)
            image_mask = [True] * len(image_list)

        # ---- action / state ----
        target_length = action_chunk_size + 1
        fill_mode = "interpolation" if needs_interp else self.action_chunk_fill_mode
        ref_c2w = self.camera.reference_cam2world(cam, episode_id, file_frame)
        to_camera = None
        if self.action_space == "camera":
            def to_camera(t, r, _c2w=ref_c2w):
                return world_3d_to_camera_3d(t, r, _c2w)

        state = window["state"]
        # One dict per requested representation; the `None` sentinel is the
        # instance's own configured pair and keeps the single-array return below
        # bit-identical to the pre-fan-out code.
        fanout = list(action_types) if action_types is not None else [None]
        state_dic = {}
        action_dics = {spec: {} for spec in fanout}
        rot_key = action_state_transform.get_rotation_feature_key_name(self.rotation_type)
        for k in range(window["n_arm"]):
            side = arm_side(meta["end_names"], k)
            trans, rot = state["xyz"][:, k], state["rot"][:, k]
            grip = self.reader.chunk_gripper(window, k, trans.shape[0])
            if to_camera is not None:
                trans, rot = to_camera(trans, rot)
            trans, rot, grip, _ = pad_or_interpolate_action_chunk(
                trans, rot, grip, target_length, fill_mode, padding_extra_length=0,
            )
            a_trans, a_rot = self._explicit_action(window, k, grip, target_length,
                                                   fill_mode, to_camera)
            for spec in fanout:
                t_type, r_type = spec if spec is not None else (None, None)
                # `rot_key` is dropped, not reassigned: `state_to_action_1d_feature`
                # derives it from `rotation_type` alone, which the fan-out does not
                # vary, so the value computed before the loop is the only one there
                # is -- and letting the loop rebind it would make the `state_dic`
                # key below look like it depended on the last spec visited.
                act_trans, _, act_rot = self._to_action_feature(
                    trans, rot, a_trans, a_rot, t_type, r_type)
                action_dic = action_dics[spec]
                action_dic[f"ROBOT_{side}_TRANS"] = act_trans
                action_dic[f"ROBOT_{side}_ROT_{rot_key}"] = act_rot
                action_dic[f"ROBOT_{side}_GRIPPER"] = grip[:-1]

            state_dic[f"ROBOT_{side}_TRANS"] = trans[0]
            state_dic[f"ROBOT_{side}_ROT_{rot_key}"] = \
                action_state_transform.roation_matrix_to_1d_feature(rot[0], self.rotation_type)
            state_grip = self.reader.state_gripper(window, k)
            if state_grip is not None:
                state_dic[f"ROBOT_{side}_GRIPPER"] = state_grip[0]

        # The mask is a function of which channels the leaf populates, not of the
        # representation, so every fan-out member yields the same one -- asserted
        # rather than assumed, because `collect_samples` averages across samples
        # under exactly that assumption.
        features = {}
        action_mask = None
        for spec in fanout:
            feature, mask = ActionFeature.feature_dict_to_numpy(action_dics[spec])
            if action_mask is None:
                action_mask = mask
            elif not np.array_equal(mask, action_mask):
                raise RuntimeError(
                    f"[{self.spec_name}] action feature mask differs between action "
                    f"types {fanout[0]} and {spec}")
            features[spec] = feature
        action_feature = features if action_types is not None else features[None]
        state_feature, state_mask = StateFeature.feature_dict_to_numpy(state_dic)

        if self.random_drop_state_rate > 0.0 and random.random() < self.random_drop_state_rate:
            state_mask[:] = False
            state_feature[:] = 0.0

        if self.use_action_norm:
            action_feature = self.action_norm.normalize(action_feature)
            action_feature *= action_mask
        if self.use_state_norm:
            state_feature = self.state_norm.normalize(state_feature)
            state_feature *= state_mask

        # ---- camera stacks ----
        stacks = self.camera.build_stacks(cam, src_hw, dst_hw, ref_c2w)

        return {
            "task_name": self.spec_name,
            "instruction": self.instruction_prefix + instruction,
            "action_list": action_feature,
            "action_list_mask": action_mask,
            "state_list": state_feature,
            "state_list_mask": state_mask,
            "image_list": image_list,
            "image_mask": image_mask,
            "image_types": image_types,
            # `intrinsic` is pixel-unit K and FOLLOWS the resize (dst_hw), which
            # is what gt_traj_viz projects with; `intrinsic_normalized` and `fov`
            # are computed against the DECODED size (src_hw), so resize-invariant.
            #
            # `extrinsic` (T_cam_i <- world) and `cam2world` (its inverse, what
            # PRoPE consumes) are both ABSOLUTE and independent of `action_space`
            # -- they are how world/base geometry survives a camera-space run.
            # The ref-relative counterpart `ref2cam` rides in `vis_data` below,
            # since only the visualizer needs it. Note robotwin.py / robotwin_v2.py
            # still call their ref-relative matrix `extrinsic`.
            "intrinsic": stacks["intrinsic"],
            "fov": stacks["fov"],
            "extrinsic": stacks["extrinsic"],
            "intrinsic_normalized": stacks["intrinsic_normalized"],
            "cam2world": stacks["cam2world"],
            "view_camera": stacks["view_camera"],
            "view_camera_mask": stacks["view_camera_mask"],
            # Carries the decoded frames so `gt_traj_viz` can draw the sample the
            # loss came from without re-decoding. The arrays are the SAME objects
            # as `image_list`; the only cost is pickling.
            #
            # `ref2cam` = T_cam_i <- ref, where `ref` is the frame `action_list`
            # and `state_list` live in (world under action_space="robot", the
            # reference camera under "camera"). PROJECTION MUST USE THIS ONE, not
            # `extrinsic`. It sits here rather than at the top level because no
            # model path reads it, and a top-level key would cost a `torch.stack`
            # per batch and make this loader un-mixable with loaders that lack it.
            "vis_data": {
                "image": image_list,
                "image_types": image_types,
                "instruction": self.instruction_prefix + instruction,
                "spec_name": self.spec_name,
                "episode_name": self.index.stems[episode_id],
                "episode_id": int(episode_id),
                "frame_id": int(frame_id),
                "ref2cam": stacks["ref2cam"],
            },
        }

    # ------------------------------------------------------------------ #
    def _explicit_action(self, window, k, grip, target_length, fill_mode, to_camera):
        """The recorded action pose on the chunk's grid, or ``(None, None)``."""
        action = window["action"]
        if "xyz" not in action:
            return None, None
        a_trans, a_rot = action["xyz"][:, k], action["rot"][:, k]
        if to_camera is not None:
            a_trans, a_rot = to_camera(a_trans, a_rot)
        a_trans, a_rot, _, _ = pad_or_interpolate_action_chunk(
            a_trans, a_rot, grip[: a_rot.shape[0]], target_length, fill_mode,
            padding_extra_length=0,
        )
        return a_trans, a_rot

    def _to_action_feature(self, trans, rot, a_trans, a_rot,
                           translation_type=None, rotation_type=None):
        """Which rows are the action, given ``action_source``."""
        common = (translation_type or self.translation_action_from_state_type,
                  rotation_type or self.rotation_action_from_state_type,
                  self.rotation_type)
        src = self.action_source
        if src == "state_next":
            return action_state_transform.state_to_action_1d_feature(trans, rot, *common)
        if src == "state_same":
            tgt_t, tgt_r = trans[:-1], rot[:-1]
        elif src == "action_same":
            tgt_t, tgt_r = a_trans[:-1], a_rot[:-1]
        else:                                   # action_next
            tgt_t, tgt_r = a_trans[1:], a_rot[1:]
        return action_state_transform.state_to_action_1d_feature(
            trans[:-1], rot[:-1], *common, action_trans=tgt_t, action_rot=tgt_r)

    # ------------------------------------------------------------------ #
    # Normalization (optional)                                           #
    # ------------------------------------------------------------------ #
    def init_norm(self, dataset_folder):
        """Load this leaf's statistics."""
        statistics_path = (
            self.norm_statistics_file if os.path.isabs(self.norm_statistics_file)
            else os.path.join(dataset_folder, self.norm_statistics_file)
        )
        # The `ref_<camera>` segment is opt-in per loader (v1 loaders keep their
        # legacy keys); this loader always opts in, so a None here would silently
        # mint a legacy key and reopen the stale-statistics hole B19 closed.
        reference_camera = self.camera.reference_camera
        assert (reference_camera is not None) == (self.action_space == "camera"), (
            f"[{self.spec_name}] action_space={self.action_space!r} but "
            f"reference_camera={reference_camera!r}"
        )
        unnorm_key = get_action_norm_key(
            base_name=self.norm_base_name,
            rotation_type=self.rotation_type,
            translation_action_from_state_type=self.translation_action_from_state_type,
            rotation_action_from_state_type=self.rotation_action_from_state_type,
            stride=1,
            number_steps=self.action_chunk_size,
            other_suffix=self.action_chunk_fill_mode,
            action_space=self.action_space,
            reference_camera=reference_camera,
        )
        self.action_norm, short_stats = load_action_norm(
            statistics_path, self.norm_type, unnorm_key, "action",
            statistics=_read_statistics(statistics_path),
            clip_value=self.norm_clip_value)
        self.state_norm, _ = load_action_norm(
            statistics_path, self.norm_type, unnorm_key, "state",
            statistics=_read_statistics(statistics_path),
            clip_value=self.norm_clip_value)
        self.norm_config = {
            "use_action_norm": self.use_action_norm,
            "use_state_norm": self.use_state_norm,
            "norm_type": self.norm_type,
            "clip_value": self.norm_clip_value,
            # Recorded because passing `statistics=` makes `load_action_norm`
            # print "Using provided statistics" instead of naming the file, and
            # "which file did this leaf read" is the first question asked when a
            # run's normalization looks wrong. `norm_config.json` outlives the log.
            "statistics_path": statistics_path,
            "unnorm_key": unnorm_key,
            "statistics_dict": short_stats,
        }
