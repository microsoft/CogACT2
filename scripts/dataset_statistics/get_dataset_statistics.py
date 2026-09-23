"""Generate action/state normalization statistics for LIBERO or RobotWin."""

import argparse
import json
from pathlib import Path

import numpy as np

from cogact.datasets.sub_datasets.libero import LiberoEpisodicDataset
from cogact.datasets.sub_datasets.robotwin import RobotwinEpisodicDataset
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
from cogact.datasets.utils.action_norm import get_action_norm_key


STAT_NAMES = ("mean", "std", "min", "max", "q01", "q99")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-type", required=True, choices=("libero", "robotwin"))
    parser.add_argument("--dataset-folder", required=True, type=Path)
    parser.add_argument("--save-path", type=Path)
    parser.add_argument("--metadata-file")
    parser.add_argument("--sample-number", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-chunk-size", type=int, default=30)
    parser.add_argument("--rotation-type", default="6d")
    parser.add_argument("--translation-action-type", default="abs")
    parser.add_argument("--rotation-action-type", default="abs")
    parser.add_argument("--fill-mode", choices=("padding", "interpolation"))
    parser.add_argument("--action-source", choices=("action", "state"), default="state")
    parser.add_argument("--action-space", choices=("robot", "camera"), default="robot")
    parser.add_argument("--robotwin-data-format", choices=("raw", "unified"), default="unified")
    return parser.parse_args()


def build_dataset(args):
    common = dict(
        dataset_folder=str(args.dataset_folder),
        rotation_type=args.rotation_type,
        translation_action_from_state_type=args.translation_action_type,
        rotation_action_from_state_type=args.rotation_action_type,
        action_chunk_fill_mode=args.fill_mode,
        action_chunk_size=args.action_chunk_size,
        min_action_length=10,
        action_space=args.action_space,
        resize=False,
        use_action_norm=False,
        use_state_norm=False,
    )
    if args.dataset_type == "libero":
        return LiberoEpisodicDataset(
            metadata_file=args.metadata_file or "episodes_all.json",
            action_source=args.action_source,
            skip_init_norm=True,
            **common,
        )
    return RobotwinEpisodicDataset(
        metadata_file=args.metadata_file or "episodic_dataset.npy",
        data_format=args.robotwin_data_format,
        clean_only=False,
        skip_loop_episodes=True,
        **common,
    )


def collect_samples(dataset, sample_number, chunk_size, seed):
    indices = dataset.get_episode_frame_indices()
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    indices = indices[:sample_number]

    actions, states = [], []
    action_mask = state_mask = None
    for index, (episode_id, frame_id) in enumerate(indices, start=1):
        try:
            item = dataset.get_frame(
                episode_id, frame_id, action_chunk_size=chunk_size, skip_video=True
            )
        except Exception as error:
            print(f"skip episode={episode_id}, frame={frame_id}: {error}")
            continue

        current_action_mask = np.asarray(item["action_list_mask"], dtype=bool)
        valid_rows = current_action_mask.any(axis=-1)
        actions.append(np.asarray(item["action_list"])[valid_rows])
        state = np.asarray(item["state_list"])
        states.append(state.reshape(-1, state.shape[-1]))
        if action_mask is None:
            action_mask = current_action_mask.reshape(-1, current_action_mask.shape[-1])[0]
            current_state_mask = np.asarray(item["state_list_mask"], dtype=bool)
            state_mask = current_state_mask.reshape(-1, current_state_mask.shape[-1])[0]
        if index % 1000 == 0:
            print(f"processed {index}/{len(indices)} frames")

    if not actions or not states:
        raise RuntimeError("No valid samples were collected")
    return np.concatenate(actions), np.concatenate(states), action_mask, state_mask


def compute_statistics(samples, mask, feature_class, *, progress_range=False):
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError(f"Expected at least two 2-D samples, got {samples.shape}")
    values = {
        "mean": samples.mean(axis=0),
        "std": samples.std(axis=0),
        "min": samples.min(axis=0),
        "max": samples.max(axis=0),
        "q01": np.quantile(samples, 0.01, axis=0),
        "q99": np.quantile(samples, 0.99, axis=0),
    }
    if progress_range:
        progress_index = feature_class.PROGRESS[0]
        values["q01"][progress_index] = 0.0
        values["q99"][progress_index] = 1.0
    result = {}
    for name in STAT_NAMES:
        feature_dict = feature_class.feature_numpy_to_dict(
            values[name][None], mask[None]
        )
        result[name] = {
            key: np.asarray(value).squeeze(0).tolist()
            for key, value in feature_dict.items()
        }
    return result


def build_key(args):
    base_name = "robotwin" if args.dataset_type == "robotwin" else args.dataset_folder.name
    suffix = args.fill_mode
    if args.dataset_type == "libero":
        suffix = f"{suffix}_src_{args.action_source}"
    return get_action_norm_key(
        base_name=base_name,
        rotation_type=args.rotation_type,
        translation_action_from_state_type=args.translation_action_type,
        rotation_action_from_state_type=args.rotation_action_type,
        action_space=args.action_space,
        stride=1,
        number_steps=args.action_chunk_size,
        other_suffix=suffix,
    )


def main():
    args = parse_args()
    if args.sample_number <= 0 or args.action_chunk_size <= 0:
        raise ValueError("sample-number and action-chunk-size must be positive")
    if args.fill_mode is None:
        args.fill_mode = "padding" if args.dataset_type == "libero" else "interpolation"
    if not args.dataset_folder.is_dir():
        raise FileNotFoundError(args.dataset_folder)

    dataset = build_dataset(args)
    actions, states, action_mask, state_mask = collect_samples(
        dataset, args.sample_number, args.action_chunk_size, args.seed
    )
    key = build_key(args)
    output = {
        key: {
            "action": compute_statistics(actions, action_mask, ActionFeature, progress_range=True),
            "state": compute_statistics(states, state_mask, StateFeature),
        }
    }

    save_path = args.save_path
    if save_path is None:
        filename = "dataset_statistics_yaobo.json" if args.dataset_type == "robotwin" else "dataset_statistics.json"
        save_path = args.dataset_folder / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if save_path.exists():
        with save_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)
    existing.update(output)
    with save_path.open("w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2)
    print(f"saved {key} to {save_path}")


if __name__ == "__main__":
    main()
