import numpy as np
import torch
import torch.distributed as dist
from typing import Optional, Type

import faulthandler
import math


from cogact.datasets.sub_datasets.mixtures import DATASETS_NAMED_MIXTURES
from cogact.datasets.frame_dataset import FrameDataset
from cogact.datasets.utils.action_norm import (
    _get_episodic_dataset,
)


from torch.utils.data import Dataset


import bisect
import os
import numpy as np
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)


class MultipleWeightedDataset(Dataset):
    def __init__(self, datasets, weights=None):
        self.datasets = datasets
        if weights is None:
            weights = [1] * len(datasets)
        self.weights = weights
        self.raw_weights = weights.copy()
        self._length = sum([len(dataset) for dataset in datasets])
        self._accumulate_lengths = [0]
        for dataset in datasets:
            self._accumulate_lengths.append(self._accumulate_lengths[-1] + len(dataset))
        self._may_be_split_epochs()
    
    def _may_be_split_epochs(self):
        total_length_in_epoch = 0
        for i in range(len(self.datasets)):
            total_length_in_epoch += len(self.datasets[i]) * self.weights[i]
        split_multiplier = 1.0
        while total_length_in_epoch > 3e7:
            split_multiplier *= 2
            total_length_in_epoch /= 2
        if split_multiplier > 1.0:
            overwatch.info(f"Splitting dataset into {split_multiplier} epochs")
            for i in range(len(self.datasets)):
                self.weights[i] /= split_multiplier

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if isinstance(index, int):
            dataset_id = bisect.bisect_right(self._accumulate_lengths, index)
            idx = index - self._accumulate_lengths[dataset_id]
            return self.datasets[dataset_id][idx]
        elif isinstance(index, tuple):
            dataset_id, idx = index
            return self.datasets[dataset_id][idx]
    
    def get_merged_statistics(self):
        """Return the merged global statistics if available, else None."""
        for ds in self.datasets:
            epi_ds = _get_episodic_dataset(ds)
            if epi_ds is not None and hasattr(epi_ds, 'global_data_statistics') and epi_ds.global_data_statistics is not None:
                return epi_ds.global_data_statistics
        return None

    @classmethod
    def load_datasets(cls, dataset_folder, data_mix,
                      **kwargs):
        if isinstance(data_mix, str):
            if data_mix not in DATASETS_NAMED_MIXTURES:
                raise ValueError(
                    f"Unknown dataset mixture {data_mix!r}; "
                    f"available: {sorted(DATASETS_NAMED_MIXTURES)}"
                )
            dataset_info_dicts = DATASETS_NAMED_MIXTURES[data_mix]
        datasets = []
        weights = []
        for dataset_info in dataset_info_dicts:
            overwatch.info(f"Loading dataset from: {dataset_info['dataset_folder']}")
            extra_args = {k: v for k, v in dataset_info.items() if k not in ["dataset_folder", "metadata_file", "dataset_class", "weight"]}
            metadata_file = dataset_info["metadata_file"]
            dataset = FrameDataset(
                dataset_folder=os.path.join(dataset_folder, dataset_info["dataset_folder"]),
                metadata_file=metadata_file,
                dataset_class_name=dataset_info["dataset_class"],
                **kwargs,
                **extra_args
                )
            datasets.append(dataset)
            weights.append(dataset_info["weight"])
        return cls(datasets, weights)
    

class MultipleDatasetWeightedDistributedBatchSampler(torch.utils.data.BatchSampler):
    def __init__(self,
                 dataset, batch_size,
                 drop_last: bool = False,
                 num_replicas: Optional[int] = None,
                 rank: Optional[int] = None,
                 shuffle: bool = True,
                 seed: int = 0,
                 dataset_group_id: Optional[Type] = None,
                 different_group_in_different_batch: bool = False,
                 ):
        self.dataset = dataset
        self.epoch = 0
        self.step = 0
        self.drop_last = drop_last
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.dataset_group_id = dataset_group_id
        self.different_group_in_different_batch = different_group_in_different_batch

        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")
        self.num_replicas = num_replicas
        self.rank = rank
        overwatch.info(f"Creating Distributed Batch Sampler with rank {rank} and num_replicas {num_replicas}")
        self.prepare_sample_size()

    def prepare_sample_size(self):
        self._dataset_lengths = [len(dataset) for dataset in self.dataset.datasets]
        self.weights = self.dataset.weights
        self._sample_size = [int(weight * length) for weight, length in zip(self.weights, self._dataset_lengths)]
        self.total_size = sum(self._sample_size)
        iter_size = self.batch_size * self.num_replicas
        if self.drop_last:
            self.num_iters = self.total_size // iter_size
        else:
            self.num_iters = (self.total_size + iter_size - 1) // iter_size
        self.num_samples = self.num_iters * iter_size
        for i, ds in enumerate(self.dataset.datasets):
            name = getattr(ds, "dataset_name", f"dataset_{i}")
            overwatch.info(
                f"Sub-dataset [{i}] {name}: raw_len={self._dataset_lengths[i]}, "
                f"weight={self.weights[i]:.4f}, sampled={self._sample_size[i]}"
            )

    def create_indices(self, dataset_id, epoch):
        indices = list(range(self._dataset_lengths[dataset_id]))
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed((self.seed + epoch) * len(self.dataset.datasets) + dataset_id)
            indices = torch.randperm(len(indices), generator=g).tolist()
        return indices

    def create_indices_range(self, dataset_id, start, end):
        dataset_length = self._dataset_lengths[dataset_id]
        start_epoch = start // dataset_length
        start_idx = start % dataset_length
        end_epoch = end // dataset_length
        end_idx = end % dataset_length
        if end_idx == 0:
            end_epoch -= 1
            end_idx = dataset_length
        assert start_epoch <= end_epoch
        indices = []
        for epoch in range(start_epoch, end_epoch + 1):
            epoch_indices = self.create_indices(dataset_id, epoch)
            if epoch == start_epoch and epoch == end_epoch:
                epoch_indices = epoch_indices[start_idx:end_idx]
            elif epoch == start_epoch:
                epoch_indices = epoch_indices[start_idx:]
            elif epoch == end_epoch:
                epoch_indices = epoch_indices[:end_idx]
            else:
                epoch_indices = epoch_indices
            indices.extend(epoch_indices)
        assert len(indices) == end - start
        return indices
    
    def resort_dataset_id_based_on_group(self, dataset_id_list):
        if not self.different_group_in_different_batch or self.dataset_group_id is None:
            return dataset_id_list
        group_to_datasets = {}
        resorted_dataset_id_list = []
        for di in dataset_id_list:
            group_id = self.dataset_group_id[di]
            if group_id not in group_to_datasets:
                group_to_datasets[group_id] = []
            group_to_datasets[group_id].append(di)
            if len(group_to_datasets[group_id]) == self.batch_size:
                resorted_dataset_id_list.extend(group_to_datasets[group_id])
                group_to_datasets[group_id] = []
        rest_length = len(dataset_id_list) - len(resorted_dataset_id_list)
        if rest_length > 0:
            resorted_dataset_id_list.extend(resorted_dataset_id_list[:rest_length])
        return resorted_dataset_id_list

    def shuffle_dataset_indices(self, indices):
        if len(indices) == 1:
            return [(0, i) for i in indices[0]]
        dataset_id = []
        for i in range(len(indices)):
            dataset_id.extend([i] * len(indices[i]))
        rng = np.random.default_rng(self.seed + self.epoch)
        dataset_id = np.array(dataset_id)
        dataset_id = rng.permutation(dataset_id)
        dataset_id = dataset_id.tolist()
        dataset_id = self.resort_dataset_id_based_on_group(dataset_id)

        dataset_index_list = []
        dataset_count = [0] * len(self.dataset.datasets)
        for i in range(len(dataset_id)):
            di = dataset_id[i]
            si = indices[di][dataset_count[di]%len(indices[di])]
            dataset_index_list.append((di, si))
            dataset_count[di] += 1
        return dataset_index_list

    def prepare_indices(self):
        indices = []
        for i in range(len(self.dataset.datasets)):
            start = self.epoch * self._sample_size[i]
            end = (self.epoch + 1) * self._sample_size[i]
            indices.append(self.create_indices_range(i, start, end))
        dataset_index_list = self.shuffle_dataset_indices(indices)
        return dataset_index_list

    def dataset_statistics(self, dataset_index_list):
        dataset_count = [0] * len(self.dataset.datasets)
        for di, si in dataset_index_list:
            dataset_count[di] += 1
        s = sum(dataset_count)
        for i in range(len(dataset_count)):
            name = getattr(self.dataset.datasets[i], "dataset_name", f"dataset_{i}")
            overwatch.info(f"Dataset [{i}] {name} count: {dataset_count[i]}, ratio: {dataset_count[i] / s:.4f}")

    def __iter__(self):
        faulthandler.enable()
        dataset_index_list = self.prepare_indices()

        if not self.drop_last:
            padding_size = self.num_samples - len(dataset_index_list)
            if padding_size <= len(dataset_index_list):
                dataset_index_list += dataset_index_list[:padding_size]
            else:
                dataset_index_list += (dataset_index_list * math.ceil(padding_size / len(dataset_index_list)))[:padding_size]
        else:
            dataset_index_list = dataset_index_list[:self.num_samples]
        assert len(dataset_index_list) == self.num_samples

        block_size = self.num_samples // self.num_replicas
        dataset_index_list = dataset_index_list[self.rank * block_size:(self.rank + 1) * block_size]
        assert len(dataset_index_list) == self.num_iters * self.batch_size

        self.dataset_statistics(dataset_index_list)
        overwatch.info(f"Batch Sampler in rank {self.rank} start from {self.step} to {self.num_iters} at epoch {self.epoch}")
        overwatch.info(f"First batch: {dataset_index_list[self.step * self.batch_size:(self.step + 1) * self.batch_size]}")
        for i in range(self.step, self.num_iters):
            yield dataset_index_list[i * self.batch_size:(i + 1) * self.batch_size]
        self.set_epoch(self.epoch + 1)
        overwatch.info(f"Epoch {self.epoch} completed")

    def __len__(self):
        return self.num_iters

    def set_epoch(self, epoch, step=0):
        assert epoch >= 0
        step = step % self.num_iters
        assert 0 <= step < self.num_iters
        self.epoch = epoch
        self.step = step
