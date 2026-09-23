"""
materialize.py

Factory class for initializing Open-X RLDS-backed datasets, given specified data mixture parameters; provides and
exports individual functions for clear control flow.
"""

from pathlib import Path
from cogact.utils.data_utils import build_collator

from cogact.datasets.multiple_weighted_dataset import MultipleDatasetWeightedDistributedBatchSampler
from cogact.datasets.multiple_weighted_dataset import MultipleWeightedDataset

import time
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def parse_dataset_name_and_weight(data_mix: str):
    dataset_name_list = []
    dataset_weight_list = []
    for dataset_name_weight in data_mix.split(","):
        if ":" in dataset_name_weight:
            name, weight = dataset_name_weight.split(":")
            weight = float(weight)
        else:
            name = dataset_name_weight
            weight = 1.0
        dataset_name_list.append(name)
        dataset_weight_list.append(weight)
    return dataset_name_list, dataset_weight_list


def get_dataset_and_collator(
    data_root_dir: Path,
    data_mix: str,
    padding_side: str = "right",
    shard_num: int = 1,
    shard_index: int = 0,
    seed: int = 42,
    batch_size: int = 32,
    processor = None,
    train_dataset_config: dict = None,
    **kwargs,
):
    assert 0 <= shard_index < shard_num, "Shard index must be in [0, shard_num)."
    collator = build_collator(processor, train_dataset_config)
    start_time = time.time()
    dataset_name_list, dataset_weight_list = parse_dataset_name_and_weight(data_mix)
    overwatch.info(f"dataset_name_list: {dataset_name_list}, dataset_weight_list: {dataset_weight_list}")
    assert len(dataset_name_list) > 0, f"No dataset specified in data_mix: {data_mix}"
    norm_config = []
    seen_unnorm_keys = set()
    merged_datasets = []
    merged_weights = []
    for name, outer_weight in zip(dataset_name_list, dataset_weight_list):
        sub_multi_dataset = MultipleWeightedDataset.load_datasets(
            data_root_dir,
            name,
            processor = processor,
            train_dataset_config = train_dataset_config,
            **kwargs,
        )
        for d, w in zip(sub_multi_dataset.datasets, sub_multi_dataset.raw_weights):
            merged_datasets.append(d)
            merged_weights.append(w * outer_weight)
            nc = getattr(d.episodic_dataset, "norm_config", None)
            if nc is not None and nc.get("unnorm_key") not in seen_unnorm_keys:
                norm_config.append(nc)
                seen_unnorm_keys.add(nc.get("unnorm_key"))
    if len(dataset_name_list) == 1:
        multi_dataset = sub_multi_dataset
    else:
        overwatch.info(f"Merging {len(dataset_name_list)} mixtures into {len(merged_datasets)} sub-datasets, weights: {merged_weights}")
        multi_dataset = MultipleWeightedDataset(merged_datasets, merged_weights)

    end_time = time.time()
    overwatch.info(f"Time taken to create multi_dataset: {end_time - start_time} seconds")

    batch_sampler = MultipleDatasetWeightedDistributedBatchSampler(
        multi_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        seed=seed,
        num_replicas=shard_num,
        rank=shard_index,
    )

    return multi_dataset, norm_config, collator, batch_sampler
