import json
import math
import os
import numpy as np
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.utils.action_state_transform import (
    _normalize_translation_action_type,
    _normalize_rotation_action_type,
)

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




class ActionNormalizationScaleCurve(ActionNormalization):
    def __init__(self, translation_resolution=0.01, rotation_resolution=0.03, shared_scale_for_3dim=True):
        self.translation_resolution = translation_resolution
        self.rotation_resolution = rotation_resolution
        self.shared_scale_for_3dim = shared_scale_for_3dim
        self.augment_probs = [0.01, 0.04, 0.9, 0.04, 0.01]
        self.augment_index = [-2, -1, 0, 1, 2]
    
    def get_resolution_np(self, keys):
        resolution_dict = {}
        for key in keys:
            if "TRANS" in key:
                resolution_dict[key] = np.full((3,), self.translation_resolution, dtype=np.float32)
            elif "ROT" in key:
                resolution_dict[key] = np.full((3,), self.rotation_resolution, dtype=np.float32)
        resolution, resolution_mask = ActionFeature.feature_dict_to_numpy(resolution_dict)
        resolution[resolution_mask == 0] = 1.0
        return resolution
    
    def scale_augment(self, scale_gt, scale_gt_mask):
        random_values = np.random.choice(self.augment_index, size=scale_gt.shape, p=self.augment_probs)
        scale_aug = scale_gt + random_values
        scale_aug = np.clip(scale_aug, 0, 10)
        if scale_gt.ndim == scale_gt_mask.ndim:
            scale_aug[scale_gt_mask == 0] = 0
        else:
            raise ValueError("scale_gt and scale_gt_mask must have the same number of dimensions")
        return scale_aug.astype(np.int32)

    def normalize(self, action, action_mask, clip=False, scale_predifined=None):
        action_dict = ActionFeature.feature_numpy_to_dict(action, action_mask)
        scale_gt_dict = {}
        for key in action_dict:
            if "TRANS" not in key and "ROT" not in key:
                continue
            max_value = np.max(np.abs(action_dict[key]), axis=-2, keepdims=False)
            if self.shared_scale_for_3dim:
                max_value = np.max(max_value, axis=-1, keepdims=True)
                max_value = np.repeat(max_value, 3, axis=-1)
            resolution = self.translation_resolution if "TRANS" in key else self.rotation_resolution
            continous_scale = np.log2(np.maximum(max_value / resolution, 1))
            scale = np.floor(continous_scale).astype(np.int32)
            scale_gt_dict[key] = scale
        scale_gt, scale_gt_mask = ActionFeature.feature_dict_to_numpy(scale_gt_dict)
        if scale_predifined is not None:
            scale = scale_predifined
            scale = np.clip(scale, 0, 10)
            scale[scale_gt_mask == 0] = 0
        else:
            scale = scale_gt
        # numpy unsqueeze at last 2 dim
        resolution_np = self.get_resolution_np(action_dict.keys())
        curve = action / ((2 ** np.expand_dims(scale, axis=-2)) * resolution_np)
        scale = scale.astype(np.int32)
        scale_gt_mask = scale_gt_mask.astype(np.bool_)
        return scale, scale_gt_mask, curve

    def unnormalize(self, curve, scale, keys, clip=False):
        resolution_np = self.get_resolution_np(keys)
        action = curve * (2 ** scale) * resolution_np
        return action
    
    def norm_dim(self):
        return 1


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
    """Explain a missing normalization key and show a few nearby keys."""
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
    elif head:
        lines.append(
            f"No key at all starts with {head!r}; check `norm_base_name` and "
            f"`action_space`."
        )
    return " ".join(lines)


def load_action_norm(statistics_path, dataset_norm_type, unnorm_key, action_key="action", statistics=None, clip_value=50.0, is_state=None, feature_class=None):
    """Load action normalization from statistics.

    Args:
        is_state: Deprecated, use feature_class instead. If True, uses StateFeature.
        feature_class: Optional Feature class (e.g. StateFeature, ActionFeature) to use
                       for parsing dict-format statistics. If None, inferred from action_key
                       or is_state.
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
    short_statistics_json = {
        unnorm_key: statistics[unnorm_key]
    }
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

def _get_episodic_dataset(dataset):
    """Retrieve the underlying episodic dataset from a FrameDataset wrapper."""
    if not hasattr(dataset, "episodic_dataset"):
        return None
    return dataset.episodic_dataset


def supports_statistics_merge(dataset):
    """Check whether a dataset exposes get/set_global_data_statistics."""
    episodic_dataset = _get_episodic_dataset(dataset)
    return (
        episodic_dataset is not None
        and hasattr(episodic_dataset, "get_data_statistics")
        and hasattr(episodic_dataset, "set_global_data_statistics")
        and episodic_dataset.get_data_statistics() is not None
    )


def weighted_average_statistics(datasets, weights):
    """Merge per-dataset mean/std weighted by len(dataset) * weight.
    Each key must contain "mean" and "std" arrays.

    Returns a dict with the same keys, each containing merged "mean" and "std".
    """
    assert len(datasets) == len(weights), "datasets and weights must have the same length"
    assert len(datasets) > 0, "datasets should not be empty"

    raw_weights = np.asarray(
        [len(ds) * w for ds, w in zip(datasets, weights)],
        dtype=np.float64,
    )
    if raw_weights.sum() <= 0:
        raise ValueError(f"Invalid dataset raw weights: {raw_weights.tolist()}")
    norm_weights = raw_weights / raw_weights.sum()

    # Auto-detect stat keys from the first dataset
    first_stats = _get_episodic_dataset(datasets[0]).get_data_statistics()
    stat_keys = list(first_stats.keys())

    merged = {}
    for stat_key in stat_keys:
        means = []
        stds = []
        for ds in datasets:
            stats = _get_episodic_dataset(ds).get_data_statistics()
            if stat_key not in stats:
                raise KeyError(
                    f"Dataset {ds} missing stat key '{stat_key}'. "
                    f"All datasets must have the same statistics keys. "
                    f"Expected: {stat_keys}"
                )
            means.append(np.asarray(stats[stat_key]["mean"], dtype=np.float64))
            stds.append(np.asarray(stats[stat_key]["std"], dtype=np.float64))
        means = np.stack(means, axis=0)
        stds = np.stack(stds, axis=0)

        merged_mean = np.sum(norm_weights[:, None] * means, axis=0)
        second_moment = np.sum(norm_weights[:, None] * (stds ** 2 + means ** 2), axis=0)
        merged_var = np.maximum(second_moment - merged_mean ** 2, 0.0)
        merged_std = np.sqrt(merged_var)

        merged[stat_key] = {
            "mean": merged_mean.astype(np.float32),
            "std": merged_std.astype(np.float32),
        }
    return merged


def apply_global_statistics(datasets, weights):
    """Compute merged statistics and apply them to all datasets.

    Raises RuntimeError when multiple datasets are present but merging is not
    supported (e.g. norm_type is not gaussian), since training with inconsistent
    per-dataset normalization silently produces bad results.
    """
    if len(datasets) == 0:
        return
    if len(datasets) == 1:
        # Single dataset: no merge needed, skip silently.
        return
    merge_support = [supports_statistics_merge(ds) for ds in datasets]
    if not all(merge_support):
        details = []
        for i, ds in enumerate(datasets):
            epi = _get_episodic_dataset(ds)
            if epi is not None:
                details.append(
                    f"  Dataset {i}: norm_type={getattr(epi, '_norm_type', 'N/A')}, "
                    f"get_data_statistics() returned None = {epi.get_data_statistics() is None}, "
                    f"len={len(ds)}"
                )
        raise RuntimeError(
            f"[apply_global_statistics] Multi-dataset training requires mergeable normalization "
            f"(norm_type='gaussian'), but not all datasets support it.\n"
            f"supports_statistics_merge per dataset: {merge_support}\n"
            + "\n".join(details) + "\n"
            f"Fix: set train_dataset.norm.type to 'gaussian' in your config, "
            f"or ensure all datasets have gaussian statistics in their dataset_statistics.json."
        )

    merged_statistics = weighted_average_statistics(datasets, weights)
    for dataset in datasets:
        _get_episodic_dataset(dataset).set_global_data_statistics(merged_statistics)
    print("Applied merged global state/action statistics to all datasets.")


class NormManager:
    """Unified manager for all feature key normalizers.

    Manages multiple ActionNormalization instances, one per feature key.
    Supports loading from statistics JSON and serialization for inference.
    """

    def __init__(self):
        self.norms = {}  # key -> ActionNormalization instance

    DEFAULT_FEATURE_CLASS_MAP = {
        "action": ActionFeature,
        "state": StateFeature,
    }

    DEFAULT_PASSTHROUGH_FEATURES = {
        "action": ("PROGRESS",),
    }

    def load_from_statistics(self, statistics_path_or_dict, norm_type, unnorm_key,
                             keys=None, clip_value=50.0):
        """Load normalizers from a statistics JSON file or dict.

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

        # Store the merged statistics for later retrieval (get_short_statistics_dict)
        self._last_statistics = statistics
        self._last_unnorm_key = effective_unnorm_key

        available_keys = list(statistics[effective_unnorm_key].keys())
        if keys is not None:
            for k in keys:
                assert k in available_keys, \
                    f"NormManager: requested key '{k}' not found under statistics['{effective_unnorm_key}']. " \
                    f"Available keys: {available_keys}"
            available_keys = [k for k in keys if k in available_keys]

        for key in available_keys:
            fc = self.DEFAULT_FEATURE_CLASS_MAP.get(key)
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

    def add_alias(self, alias_key, target_key):
        """Add an alias so that normalize/unnormalize with alias_key uses target_key's norm.

        This is useful for features that share normalization (e.g. last_action shares action's norm).

        Args:
            alias_key: The alias key name.
            target_key: The existing key whose normalizer to reuse.
        """
        self.norms[alias_key] = self.norms[target_key]

    def get_last_short_statistics_dict(self):
        """Return the merged short_statistics_dict from the last load_from_statistics call.

        Returns:
            dict: {unnorm_key: {section: {stat_name: merged_values, ...}, ...}}
        """
        assert hasattr(self, '_last_statistics') and self._last_statistics is not None, \
            "NormManager: no statistics loaded yet. Call load_from_statistics first."
        return {self._last_unnorm_key: self._last_statistics[self._last_unnorm_key]}

    def get_last_unnorm_key(self):
        """Return the effective unnorm_key from the last load_from_statistics call."""
        assert hasattr(self, '_last_unnorm_key') and self._last_unnorm_key is not None, \
            "NormManager: no statistics loaded yet. Call load_from_statistics first."
        return self._last_unnorm_key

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

    def get_norm_config(self, unnorm_key, norm_type, clip_value, statistics_dict):
        """Serialize the NormManager state for saving (used in norm_config.json).

        Returns a dict compatible with load_from_norm_config.
        """
        return {
            "unnorm_key": unnorm_key,
            "norm_type": norm_type,
            "clip_value": clip_value,
            "statistics_dict": statistics_dict,
            "keys": list(self.norms.keys()),
        }

    def load_from_norm_config(self, norm_config):
        """Restore all normalizers from a serialized norm config dict.

        Args:
            norm_config: Dict with keys: unnorm_key, norm_type, clip_value,
                        statistics_dict, and optionally keys.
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
        )

    def __repr__(self):
        return f"NormManager(keys={list(self.norms.keys())})"


def get_action_norm_key(base_name, rotation_type,
                        translation_action_from_state_type, rotation_action_from_state_type,
                        is_robot_space=True, stride=1, number_steps=16, other_suffix="",
                        action_space=None, reference_camera=None):
    """Build the normalization lookup key for a dataset configuration.

    Args:
        base_name: Dataset base name, e.g. "libero", "bridge_480_640".
        rotation_type: Rotation representation, e.g. "6d", "quat", "euler".
        translation_action_from_state_type: Translation action type, e.g. "abs", "global_prev".
        rotation_action_from_state_type: Rotation action type, e.g. "abs", "local_prev".
        is_robot_space: (Deprecated, use action_space instead) If True, use "robot_space";
            otherwise "camera_space". Only used when action_space is None.
        stride: Stride value.
        number_steps: Number of action steps in the chunk.
        other_suffix: Additional suffix appended to the key.
        action_space: Coordinate space string, e.g. "robot" or "camera". When provided,
            takes priority over is_robot_space. The key will contain "{action_space}_space".
        reference_camera: Optional camera frame name for camera-space actions.

    Returns:
        str: The underscore-joined normalization key.
    """
    if action_space is None:
        action_space = "robot" if is_robot_space else "camera"
    translation_action_from_state_type = _normalize_translation_action_type(translation_action_from_state_type)
    rotation_action_from_state_type = _normalize_rotation_action_type(rotation_action_from_state_type)
    if reference_camera and action_space != "camera":
        raise ValueError(
            f"get_action_norm_key(action_space={action_space!r}) was given "
            f"reference_camera={reference_camera!r}. Robot-space actions are "
            f"expressed in the world frame and carry no reference camera; "
            f"accepting it here would mint keys no loader ever looks up."
        )
    name_list = [base_name]
    name_list.append(f"{action_space}_space")
    if reference_camera:
        name_list.append(f"ref_{reference_camera}")
    name_list.append(rotation_type)
    name_list.append(translation_action_from_state_type)
    name_list.append(rotation_action_from_state_type)
    name_list.append(f"stride_{stride}")
    name_list.append(f"num_steps_{number_steps}")
    if other_suffix:
        name_list.append(other_suffix)
    return "_".join(name_list)
