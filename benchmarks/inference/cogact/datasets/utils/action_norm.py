# Source: cogact/datasets/utils/action_norm.py

import json
from copy import deepcopy
import math
import os
import numpy as np
from .action_feature import ActionFeature, StateFeature


class ActionNormalization(object):
    def __init__(self):
        pass

    @property
    def norm_dim(self):
        raise NotImplementedError("norm_dim must be implemented in subclasses")

    def normalize(self, action, clip=True):
        raise NotImplementedError

    def unnormalize(self, action):
        raise NotImplementedError

    def _copy_gripper(self, action, new_action):
        if action.ndim != new_action.ndim:
            raise ValueError("Action and new_action must have the same number of dimensions")

        if action.shape[-1] != new_action.shape[-1]:
            raise ValueError("Last dimension of action and new_action must match")

        if action.shape[-1] != 7:
            return new_action

        new_action[..., -1] = action[..., -1]
        return new_action

    def __call__(self, action, clip=True, **kwargs):
        return self.normalize(action, clip=clip, **kwargs)


class IdentityNormalization(ActionNormalization):
    def normalize(self, action):
        action = np.asarray(action)
        return action

    def unnormalize(self, action):
        return action

    @property
    def norm_dim(self):
        return 1

class ActionNormalizationBOUNDS(ActionNormalization):
    def __init__(self, lower_bound, upper_bound, clip_value=50.0):
        self.lower_bound = np.asarray(lower_bound)
        self.upper_bound = np.asarray(upper_bound)
        self.clip_value = clip_value

    def normalize(self, action, clip=True):
        action = np.asarray(action)
        normed_action = (action - self.lower_bound) / np.maximum(self.upper_bound - self.lower_bound, 0.01) * 2 - 1
        if clip and self.clip_value is not None:
            normed_action = np.clip(normed_action, -self.clip_value, self.clip_value)
        normed_action = self._copy_gripper(action, normed_action)
        return normed_action

    def unnormalize(self, action, clip=True):
        action = np.asarray(action)
        if clip and self.clip_value is not None:
            action = np.clip(action, -self.clip_value, self.clip_value)
        denormed_action = (action + 1) / 2 * np.maximum(self.upper_bound - self.lower_bound, 0.01) + self.lower_bound
        denormed_action = self._copy_gripper(action, denormed_action)
        return denormed_action

    @property
    def norm_dim(self):
        return self.lower_bound.shape[-1] if self.lower_bound.ndim > 0 else 1

class ActionNormalizationSqrtBOUNDS(ActionNormalization):
    def __init__(self, lower_bound, upper_bound, clip_value=50.0):
        self.lower_bound = np.asarray(lower_bound)
        self.upper_bound = np.asarray(upper_bound)
        self.clip_value = clip_value
        self.impact_dim_names = [
            "ROBOT_LEFT_TRANS", "ROBOT_LEFT_ROT_EULER",
            "ROBOT_LEFT_JOINTS", "ROBOT_LEFT_ROT_6D",
            "ROBOT_RIGHT_TRANS", "ROBOT_RIGHT_ROT_EULER",
            "ROBOT_RIGHT_JOINTS", "ROBOT_RIGHT_ROT_6D",
            "HUMAN_LEFT_TRANS", "HUMAN_LEFT_ROT",
            "HUMAN_RIGHT_TRANS", "HUMAN_RIGHT_ROT",
            ]
        self.impact_mask = ActionFeature.get_mask(self.impact_dim_names)

    def get_weight(self, l):
        weight = np.array([math.sqrt(l) / math.sqrt(i+1) for i in range(l)], dtype=np.float32)
        multiplier = np.where(self.impact_mask, weight[:, None], 1)
        return multiplier

    def normalize(self, action, clip=True):
        action = np.asarray(action)
        l = action.shape[-2]
        normed_action = (action - self.lower_bound) / np.maximum(self.upper_bound - self.lower_bound, 0.01) * 2 - 1
        if clip and self.clip_value is not None:
            normed_action = np.clip(normed_action, -self.clip_value, self.clip_value)
        normed_action = self._copy_gripper(action, normed_action)
        multiplier = self.get_weight(l)
        normed_action = normed_action * multiplier
        return normed_action

    def unnormalize(self, action, clip=True):
        action = np.asarray(action)
        if clip and self.clip_value is not None:
            action = np.clip(action, -self.clip_value, self.clip_value)
        denormed_action = (action + 1) / 2 * np.maximum(self.upper_bound - self.lower_bound, 0.01) + self.lower_bound
        denormed_action = self._copy_gripper(action, denormed_action)
        l = action.shape[-2]
        multiplier = self.get_weight(l)
        denormed_action = denormed_action / multiplier
        return denormed_action

    @property
    def norm_dim(self):
        return self.lower_bound.shape[-1] if self.lower_bound.ndim > 0 else 1

class ActionNormalizationSqrt34BOUNDS(ActionNormalizationSqrtBOUNDS):
    def __init__(self, lower_bound, upper_bound, clip_value=50.0):
        super().__init__(lower_bound, upper_bound, clip_value)

    def get_weight(self, l):
        weight = np.array([math.pow(l, 0.75) / math.pow(i+1, 0.75) for i in range(l)], dtype=np.float32)
        multiplier = np.where(self.impact_mask, weight[:, None], 1)
        return multiplier

class ActionNormalizationGaussian(ActionNormalization):
    def __init__(self, mean, std):
        self.mean = np.asarray(mean)
        self.std = np.asarray(std)

    def normalize(self, action, clip=False):
        action = np.asarray(action)
        normed_action = (action - self.mean) / (self.std + 1e-8)
        normed_action = self._copy_gripper(action, normed_action)
        return normed_action

    def unnormalize(self, action):
        action = np.asarray(action)
        denormed_action = action * self.std + self.mean
        denormed_action = self._copy_gripper(action, denormed_action)
        return denormed_action

    @property
    def norm_dim(self):
        return self.mean.shape[-1] if self.mean.ndim > 0 else 1

class ActionNormalizationQMAX(ActionNormalization):
    def __init__(self, qmax):
        self.qmax = np.asarray(qmax)

    def normalize(self, action, clip=True):
        action = np.asarray(action)
        normed_action = action / self.qmax
        if clip:
            normed_action = np.clip(normed_action, -1, 1)
        normed_action = self._copy_gripper(action, normed_action)
        return normed_action

    def unnormalize(self, action, clip=True):
        action = np.asarray(action)
        if clip:
            action = np.clip(action, -1, 1)
        denormed_action = action * self.qmax
        denormed_action = self._copy_gripper(action, denormed_action)
        return denormed_action

    @property
    def norm_dim(self):
        return self.qmax.shape[-1] if self.qmax.ndim > 0 else 1


class StatisticsReader:
    """Read dataset_statistics.json, with optional multi-type merge.

    Single key: passthrough, behaviour identical to the original code path.
    Multiple keys: for the i-th key, append ActionFeature.TYPE_SUFFIX_MAP[i]
                   to every dict key, then merge into one flat dict.
    """

    def __init__(self, statistics_path_or_dict):
        if isinstance(statistics_path_or_dict, str):
            with open(statistics_path_or_dict, "r") as f:
                self.statistics = json.load(f)
        else:
            self.statistics = statistics_path_or_dict

    def read(self, unnorm_keys):
        """Read and optionally merge statistics for the given unnorm_keys.

        Args:
            unnorm_keys: list of unnorm_key strings.
                         len=1 -> direct passthrough.
                         len>1 -> suffix rename + merge via ActionFeature.TYPE_SUFFIX_MAP.

        Returns:
            dict in the same format as the original statistics,
            i.e. {merged_key: {"action": {"mean": merged_dict, ...}, "state": ...}}
        """
        if len(unnorm_keys) == 1:
            key = unnorm_keys[0]
            return {key: self.statistics[key]}

        merged_key = "+".join(unnorm_keys)

        # If statistics already contains the merged key (e.g. loaded from
        # norm_config.json which stores pre-merged statistics), return it
        # directly instead of trying to re-merge from individual keys.
        if merged_key in self.statistics:
            return {merged_key: self.statistics[merged_key]}

        base_stats = self.statistics[unnorm_keys[0]]

        merged = {}
        for section in base_stats:  # "action", "state", etc.
            merged[section] = {}
            for stat_name in base_stats[section]:  # "mean", "std", "q01", "q99", etc.
                merged_dict = {}
                for type_idx, ukey in enumerate(unnorm_keys):
                    type_stat = self.statistics[ukey][section][stat_name]
                    if not isinstance(type_stat, dict):
                        # list format: only allowed for type 0, passthrough
                        if type_idx == 0:
                            merged_dict = type_stat
                            break
                        else:
                            raise ValueError(
                                f"Multi-type merge requires dict-format statistics, "
                                f"but {ukey}/{section}/{stat_name} is list format")
                    suffix = ActionFeature.TYPE_SUFFIX_MAP[type_idx]  # "" / "_T1" / "_T2"
                    for k, v in type_stat.items():
                        if "GRIPPER" in k  and suffix != "":
                            continue  # skip gripper stats in multi-type merge since gripper is shared
                        merged_dict[k + suffix] = v
                merged[section][stat_name] = merged_dict

        return {merged_key: merged}


def _statistics_value_to_numpy(value, feature_class=ActionFeature):
    """Convert a statistics value from dict format or list format to a numpy 1D array.

    Supports two formats:
    - New dict format: {"ROBOT_RIGHT_TRANS": [0.1, 0.2, 0.3], ...}
      → converted via feature_class.feature_dict_to_numpy()
    - Old list format: [192 float values]
      → directly converted via np.asarray()

    Args:
        value: The statistics value (dict or list).
        feature_class: Feature class to use for dict-format conversion.
                       Defaults to ActionFeature.
    """
    if isinstance(value, dict):
        feature_dict = {k: np.asarray(v, dtype=np.float32) for k, v in value.items()}
        arr, _ = feature_class.feature_dict_to_numpy(feature_dict)
        return arr
    else:
        return np.asarray(value)


def _missing_unnorm_key_message(unnorm_key, statistics, statistics_path, max_siblings=4):
    """Explain a missing normalization key instead of raising a bare ``KeyError``.

    The bare version printed only the key, which is the least useful half of the
    problem: these keys are 90 characters of underscore-joined configuration and
    the mismatch is almost always one segment. Surfacing the same-leaf/same-space
    keys that *are* on file turns "KeyError: <wall of text>" into a diff you can
    read, and the ``ref_<camera>`` case gets a named remedy because renaming the
    key there would be actively wrong -- the numbers measure another frame.

    ``max_siblings`` is not cosmetic. A real miss (``rotation_type=euler`` against
    a 6d-only file) has 20 siblings x 95 characters, printed once per rank and
    twice per traceback: 16 KB of scroll that buries the one segment that differs.
    """
    keys = [k for k in statistics if k != "__meta__"]
    head = unnorm_key.split("_space_")[0] + "_space_" if "_space_" in unnorm_key else ""
    siblings = sorted(k for k in keys if head and k.startswith(head))
    lines = [
        f"{unnorm_key!r} is not in {statistics_path} ({len(keys)} keys)."
    ]
    if siblings:
        shown = siblings[:max_siblings]
        more = f" (+{len(siblings) - len(shown)} more)" if len(siblings) > len(shown) else ""
        lines.append(f"Same leaf and space present{more}: {shown}.")
        if any("_ref_" in k for k in siblings) or "_ref_" in unnorm_key:
            lines.append(
                "A camera_space key carries the camera its actions are expressed in "
                "(`ref_<name>`); if only that segment differs, `cameras` was reordered "
                "in unified_v2/specs.py and the statistics on file measure a different "
                "frame -- recompute them, do not rename the key."
            )
    elif head:
        lines.append(
            f"No key at all starts with {head!r}; check `norm_base_name` and "
            f"`action_space`."
        )
    return " ".join(lines)


def fill_missing_state_gripper_statistics(statistics):
    """Copy dataset statistics, defaulting absent named state grippers to identity.

    Args:
        statistics (dict): One dataset's section-to-statistics mapping. State
            mean/std may be named feature dictionaries or full feature vectors.
    Returns:
        dict: Independent copy with missing named state gripper mean/std set to
            0/1. Explicit statistics, vector statistics and action stay unchanged.
    """
    result = deepcopy(statistics)
    state = result.get("state", {})
    for stat_name, default in (("mean", 0.0), ("std", 1.0)):
        value = state.get(stat_name)
        if isinstance(value, dict):
            for name, (start, end) in StateFeature.to_dict().items():
                if name.endswith("_GRIPPER"):
                    value.setdefault(name, [default] * (end - start))
    return result


def override_gripper_statistics(statistics, feature_class_map=None):
    """Copy one dataset's statistics and force gripper mean/std to 0/1.

    Args:
        statistics (dict): Section-to-statistics mapping for one normalization key.
            Values may be feature dictionaries or flat feature vectors.
        feature_class_map (dict or None): Section-to-feature-class mapping. None
            covers action and state; declared extra feature sections may be added.
    Returns:
        dict: Independent statistics copy with gripper fields added or replaced.
            Other statistics, including bounds and GRIPPER_SHAPE, are unchanged.
    """
    result = deepcopy(statistics)
    classes = {"action": ActionFeature, "state": StateFeature}
    classes.update(feature_class_map or {})
    for key, feature_class in classes.items():
        if feature_class is None or key not in result:
            continue
        grippers = {name: span for name, span in feature_class.to_dict().items()
                    if name.endswith("_GRIPPER")}
        for stat_name, fixed_value in (("mean", 0.0), ("std", 1.0)):
            if stat_name not in result[key]:
                continue
            value = result[key][stat_name]
            if isinstance(value, dict):
                for name, (start, end) in grippers.items():
                    value[name] = [fixed_value] * (end - start)
            else:
                value = np.array(value, copy=True)
                for start, end in grippers.values():
                    value[..., start:end] = fixed_value
                result[key][stat_name] = value.tolist()
    return result


def load_action_norm(statistics_path, dataset_norm_type, unnorm_key, action_key="action", statistics=None, clip_value=50.0, is_state=None, feature_class=None, force_gripper_identity_norm=False):
    """Load a normalizer and the effective statistics used for serialization.

    Args:
        statistics_path (str or None): JSON path, required if statistics is None.
        dataset_norm_type (str): Gaussian, quantile-bound, or qmax normalization.
        unnorm_key (str): Selected dataset statistics key.
        action_key (str): Feature section, default action.
        statistics (dict or None): Preloaded keyed statistics; None reads the path.
        clip_value (float or None): Bounds clip threshold; None disables clipping.
        is_state (bool or None): Deprecated feature-class selector; None infers
            from action_key. An explicit feature_class takes precedence.
        feature_class (type or None): Layout for named statistics; None resolves
            to StateFeature for state, otherwise ActionFeature.
        force_gripper_identity_norm (bool): Default False. Force action/state and
            this declared section's gripper mean/std to 0/1, including missing
            named gripper fields. Quantile bounds are not changed.
    Returns:
        tuple: Normalizer and a single-key statistics dict containing effective
            overrides and identity defaults for missing named state gripper
            mean/std. Explicit statistics are preserved unless forced. The
            caller's statistics object is never modified.
    """
    if statistics is None:
        assert os.path.exists(statistics_path), f"Statistics file {statistics_path} does not exist."
        with open(statistics_path, "r") as f:
            statistics = json.load(f)
        print(f"Loading action normalization from {statistics_path} for {action_key} with type {dataset_norm_type} and key {unnorm_key}")
    else:
        print(f"Using provided statistics for action normalization for {action_key} with type {dataset_norm_type} and key {unnorm_key}")
    if unnorm_key not in statistics:
        raise KeyError(_missing_unnorm_key_message(unnorm_key, statistics, statistics_path))
    if action_key == "state":
        if dataset_norm_type.startswith("sqrt_"):
            dataset_norm_type = dataset_norm_type[len("sqrt_"):]
        elif dataset_norm_type.startswith("sqrt34_"):
            dataset_norm_type = dataset_norm_type[len("sqrt34_"):]
    if is_state is None:
        is_state = (action_key == "state")
    # Resolve feature_class: explicit param > is_state fallback
    if feature_class is None:
        feature_class = StateFeature if is_state else ActionFeature
    statistics = {unnorm_key: fill_missing_state_gripper_statistics(statistics[unnorm_key])}
    if force_gripper_identity_norm:
        statistics = {unnorm_key: override_gripper_statistics(
            statistics[unnorm_key], {action_key: feature_class})}
    short_statistics_json = {unnorm_key: statistics[unnorm_key]}
    if dataset_norm_type in ["q01_q99", "q001_q999", "q0001_q9999", "q01-3d_q99-3d", "q001-3d_q999-3d", "q0001-3d_q9999-3d", "original"]:
        if dataset_norm_type == "original":
            keys = ["q01", "q99"]
        else:
            keys = dataset_norm_type.split("_")
        norm_min = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[0]], feature_class)
        norm_max = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[1]], feature_class)
        action_normalization = ActionNormalizationBOUNDS(norm_min, norm_max, clip_value=clip_value)
    elif dataset_norm_type in ["sqrt_q01_q99", "sqrt_q001_q999", "sqrt_q0001_q9999", "sqrt_q01-3d_q99-3d", "sqrt_q001-3d_q999-3d", "sqrt_q0001-3d_q9999-3d"]:
        keys = dataset_norm_type.split("_")[1:]
        norm_min = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[0]], feature_class)
        norm_max = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[1]], feature_class)
        action_normalization = ActionNormalizationSqrtBOUNDS(norm_min, norm_max, clip_value=clip_value)
    elif dataset_norm_type in ["sqrt34_q01_q99", "sqrt34_q001_q999", "sqrt34_q0001_q9999", "sqrt34_q01-3d_q99-3d", "sqrt34_q001-3d_q999-3d", "sqrt34_q0001-3d_q9999-3d"]:
        keys = dataset_norm_type.split("_")[1:]
        norm_min = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[0]], feature_class)
        norm_max = _statistics_value_to_numpy(statistics[unnorm_key][action_key][keys[1]], feature_class)
        action_normalization = ActionNormalizationSqrt34BOUNDS(norm_min, norm_max, clip_value=clip_value)
    elif dataset_norm_type in ["abs_q99", "abs_q999", "abs_q9999"]:
        qmax = _statistics_value_to_numpy(statistics[unnorm_key][action_key][dataset_norm_type], feature_class)
        action_normalization = ActionNormalizationQMAX(qmax)
    elif dataset_norm_type in ["gaussian"]:
        mean = _statistics_value_to_numpy(statistics[unnorm_key][action_key]['mean'], feature_class)
        std = _statistics_value_to_numpy(statistics[unnorm_key][action_key]['std'], feature_class)
        action_normalization = ActionNormalizationGaussian(mean, std)
    else:
        raise NotImplementedError(f"Unknown dataset normalization type: {dataset_norm_type}")
    return action_normalization, short_statistics_json


class NormManager:
    """Load and apply checkpoint normalizers for each feature key."""

    def __init__(self, force_gripper_identity_norm=False):
        """Create a normalizer collection with an optional gripper override.

        Args:
            force_gripper_identity_norm (bool): Default False; force gripper
                mean/std to 0/1 whenever statistics are loaded.
        Returns:
            None.
        """
        self.force_gripper_identity_norm = force_gripper_identity_norm
        self.norms = {}

    # Mapping from config string to Feature class
    FEATURE_CLASS_LOOKUP = {
        "StateFeature": StateFeature,
        "ActionFeature": ActionFeature,
    }

    # Default feature class for well-known keys
    DEFAULT_FEATURE_CLASS_MAP = {
        "action": ActionFeature,
        "state": StateFeature,
        "ee_in_head_camera": StateFeature,
    }

    DEFAULT_PASSTHROUGH_FEATURES = {
        "action": ("PROGRESS",),
    }

    def _build_feature_class_map(self, extra_encoders):
        """Build a {key: FeatureClass} dict from extra_encoders config.

        Starts with DEFAULT_FEATURE_CLASS_MAP (action→ActionFeature, state→StateFeature),
        then adds entries from extra_encoders where stat_feature_class is specified.
        """
        feature_class_map = dict(self.DEFAULT_FEATURE_CLASS_MAP)
        if extra_encoders is None:
            return feature_class_map
        for key, cfg in extra_encoders.items():
            stat_fc_name = cfg.get("stat_feature_class", None)
            if stat_fc_name is not None:
                feature_class_map[key] = self.FEATURE_CLASS_LOOKUP[stat_fc_name]
        return feature_class_map

    def load_from_statistics(self, statistics_path_or_dict, norm_type, unnorm_key,
                             keys=None, clip_value=50.0, extra_encoders=None):
        """Load normalizers from a statistics JSON file or dict.

        Fills missing named state gripper mean/std with identity defaults, then
        applies the configured gripper override to a copy of merged statistics.

        Supports multi-type unnorm_keys joined by "+".  When unnorm_key
        contains "+", a StatisticsReader is used to merge the per-type
        statistics with suffixed keys before loading normalizers.

        Args:
            statistics_path_or_dict: Path to statistics JSON file, or the dict itself.
            norm_type: Normalization type (e.g. "gaussian", "q01_q99").
            unnorm_key: The unnorm key in the statistics dict.  May contain "+"
                        for multi-type (e.g. "key0+key1").
            keys: Optional list of keys to load. If None, loads all keys found
                  under statistics[unnorm_key].
            clip_value: Clip value for normalization.
            extra_encoders: Optional extra_encoders config dict from which
                            stat_feature_class is read to determine the Feature class
                            for each key (e.g. {"ee_in_head_camera": {"stat_feature_class": "StateFeature", ...}}).
        Returns:
            None. Populates normalizers for the selected keys.
        """
        # Use StatisticsReader to handle single-key passthrough or multi-key merge
        reader = StatisticsReader(statistics_path_or_dict)
        unnorm_keys = unnorm_key.split("+")
        statistics = reader.read(unnorm_keys)

        # After merge, the effective unnorm_key is the merged key
        effective_unnorm_key = "+".join(unnorm_keys) if len(unnorm_keys) > 1 else unnorm_keys[0]

        assert effective_unnorm_key in statistics, \
            f"NormManager: unnorm_key '{effective_unnorm_key}' not found in statistics. " \
            f"Available keys: {list(statistics.keys())}"

        feature_class_map = self._build_feature_class_map(extra_encoders)
        statistics = {effective_unnorm_key: fill_missing_state_gripper_statistics(
            statistics[effective_unnorm_key])}
        if self.force_gripper_identity_norm:
            statistics = {effective_unnorm_key: override_gripper_statistics(
                statistics[effective_unnorm_key], feature_class_map)}

        available_keys = list(statistics[effective_unnorm_key].keys())
        if keys is not None:
            for k in keys:
                assert k in available_keys, \
                    f"NormManager: requested key '{k}' not found under statistics['{effective_unnorm_key}']. " \
                    f"Available keys: {available_keys}"
            available_keys = [k for k in keys if k in available_keys]

        for key in available_keys:
            fc = feature_class_map.get(key, None)
            norm, _ = load_action_norm(
                statistics_path=None,
                dataset_norm_type=norm_type,
                unnorm_key=effective_unnorm_key,
                action_key=key,
                statistics=statistics,
                clip_value=clip_value,
                feature_class=fc,
            )
            self.norms[key] = norm

        # Handle share_norm aliases from extra_encoders config
        if extra_encoders:
            for name, cfg in extra_encoders.items():
                share_norm = cfg.get("share_norm", None)
                if share_norm and name not in self.norms:
                    assert share_norm in self.norms, \
                        f"NormManager: share_norm target '{share_norm}' not found for '{name}'. " \
                        f"Available keys: {list(self.norms.keys())}"
                    self.add_alias(name, share_norm)

    def add_alias(self, alias_key, target_key):
        """Add an alias so that normalize/unnormalize with alias_key uses target_key's norm.

        This is useful for features that share normalization (e.g. last_action shares action's norm).

        Args:
            alias_key: The alias key name.
            target_key: The existing key whose normalizer to reuse.
        """
        self.norms[alias_key] = self.norms[target_key]

    def _apply_with_passthrough(self, key, data, operation, **kwargs):
        """Apply normalization while preserving semantic passthrough features."""
        feature_names = self.DEFAULT_PASSTHROUGH_FEATURES.get(key, ())
        if not feature_names:
            return operation(data, **kwargs)

        feature_class = self.DEFAULT_FEATURE_CLASS_MAP[key]
        preserved = []
        for name in feature_names:
            assert hasattr(feature_class, name), \
                f"{feature_class.__name__} does not define passthrough feature {name!r}"
            start, end = getattr(feature_class, name)
            preserved.append((start, end, data[..., start:end].copy()))

        result = operation(data, **kwargs)
        for start, end, value in preserved:
            result[..., start:end] = value
        return result

    def normalize(self, key, data, **kwargs):
        """Normalize data while preserving passthrough features for the key."""
        return self._apply_with_passthrough(
            key, data, self.norms[key].normalize, **kwargs
        )

    def unnormalize(self, key, data, **kwargs):
        """Unnormalize data while preserving passthrough features for the key."""
        return self._apply_with_passthrough(
            key, data, self.norms[key].unnormalize, **kwargs
        )

    def has_key(self, key):
        """Check if a normalizer exists for the given key."""
        return key in self.norms

    def load_from_norm_config(self, norm_config, extra_encoders=None):
        """Restore all normalizers from a serialized norm config dict.

        Args:
            norm_config: Dict with keys: unnorm_key, norm_type, clip_value,
                        statistics_dict, and optionally keys.
            extra_encoders: Optional extra_encoders config dict (same as in load_from_statistics).
        """
        assert "unnorm_key" in norm_config, "NormManager.load_from_norm_config: 'unnorm_key' missing from norm_config"
        assert "norm_type" in norm_config, "NormManager.load_from_norm_config: 'norm_type' missing from norm_config"
        assert "clip_value" in norm_config, "NormManager.load_from_norm_config: 'clip_value' missing from norm_config"
        assert "statistics_dict" in norm_config, "NormManager.load_from_norm_config: 'statistics_dict' missing from norm_config"
        unnorm_key = norm_config["unnorm_key"]
        norm_type = norm_config["norm_type"]
        clip_value = norm_config["clip_value"]
        statistics = norm_config["statistics_dict"]
        keys = norm_config.get("keys", None)
        self.load_from_statistics(
            statistics_path_or_dict=statistics,
            norm_type=norm_type,
            unnorm_key=unnorm_key,
            keys=keys,
            clip_value=clip_value,
            extra_encoders=extra_encoders,
        )

    def __repr__(self):
        return f"NormManager(keys={list(self.norms.keys())})"
