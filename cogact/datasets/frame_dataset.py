import os
import numpy as np
from torch.utils.data import Dataset
from cogact.datasets import sub_datasets
from omegaconf import OmegaConf
from cogact.datasets import post_process
from cogact.datasets.utils.camera_validation import camera_calibration_is_valid
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

class FrameDataset(Dataset):
    def __init__(self, dataset_folder, dataset_class_name,
                 metadata_file="episodic_dataset.npy",
                 processor=None,
                 train_dataset_config=None,
                 verbose=True,
                 **extra_args
                 ):
        assert train_dataset_config is not None, "train_dataset_config must be provided"
        self.action_chunk_size = train_dataset_config["frame_dataset"]["action_chunk_size"]
        self.use_episode_frame_index = train_dataset_config["frame_dataset"]["use_episode_frame_index"]
        self.validate_camera_calibration = train_dataset_config["frame_dataset"].get(
            "validate_camera_calibration", True
        )
        self.max_invalid_calibration_retries = train_dataset_config["frame_dataset"].get(
            "max_invalid_calibration_retries", 10
        )
        assert self.max_invalid_calibration_retries >= 0, (
            "max_invalid_calibration_retries must be non-negative"
        )
        
        self.dataset_name = os.path.basename(dataset_folder)
        self.processor = processor
        
        post_processor_name = train_dataset_config["frame_dataset"]["post_processor"]
        self.post_process = getattr(post_process, post_processor_name)(
            processor=processor,
            dataset_name=self.dataset_name,
            **train_dataset_config["post_processor"]
        )

        datasets_params = train_dataset_config["datasets_params"]
        common_params = datasets_params["common"]
        specific_params = datasets_params[dataset_class_name]
        merged_params = OmegaConf.merge(OmegaConf.create(common_params), OmegaConf.create(specific_params))
        params_kwargs = OmegaConf.to_container(merged_params)

        # Allow per-dataset-class metadata_file override from datasets_params.
        # Must pop (not get) to avoid passing metadata_file twice: once as the
        # explicit keyword arg and again via **params_kwargs, which would cause
        # TypeError: got multiple values for argument 'metadata_file'.
        metadata_file_override = params_kwargs.pop("metadata_file", None)
        if metadata_file_override:
            metadata_file = metadata_file_override

        if verbose:
            overwatch.info(f"Loading {dataset_class_name} dataset from {dataset_folder}/{metadata_file} with params:")
            overwatch.info(OmegaConf.to_yaml(merged_params))

        # Allow mixture-level overrides (extra_args) to take precedence over
        # YAML datasets_params.  Remove duplicates from params_kwargs so we
        # don't pass the same keyword twice to the dataset constructor.
        for k in extra_args:
            params_kwargs.pop(k, None)

        model_fn = getattr(sub_datasets, dataset_class_name)
        overwatch.info(f"Using dataset class: {model_fn}")
        self.episodic_dataset = model_fn(
            dataset_folder,
            metadata_file=metadata_file,
            **params_kwargs,
            **extra_args
        )
        self.prepare_idx()
    
    def prepare_idx(self):
        self.episode_idx_list = self.episodic_dataset.get_episode_frame_indices()
        self._length = len(self.episode_idx_list)
        
    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        for attempt in range(self.max_invalid_calibration_retries + 1):
            sample_idx = idx if attempt == 0 else np.random.randint(len(self))
            episode_id, frame_id = self.episode_idx_list[sample_idx]
            data = self.episodic_dataset.get_frame(
                episode_id, frame_id, action_chunk_size=self.action_chunk_size)
            if self.validate_camera_calibration:
                if not camera_calibration_is_valid(
                    data.get("intrinsic"),
                    data.get("extrinsic"),
                    data.get("view_camera_mask"),
                ):
                    overwatch.warning(
                        f"Invalid camera calibration in {self.dataset_name}, "
                        f"episode={episode_id}, frame={frame_id}"
                    )
                    continue

            return self.post_process.process(data)

        raise RuntimeError(
            f"Failed to sample valid camera calibration from {self.dataset_name} after "
            f"{self.max_invalid_calibration_retries + 1} attempts"
        )
