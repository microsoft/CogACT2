from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import copy
import hydra
import sys
import faulthandler
import subprocess

import torch
import torch.distributed as dist


def init_dist_once() -> None:
    """Create the default process group honouring DIST_TIMEOUT_MINUTES.

    Initialize before imports that construct accelerate.PartialState; those
    modules reuse this process group and its configured timeout.
    """
    if dist.is_initialized():
        return
    minutes = int(os.getenv("DIST_TIMEOUT_MINUTES", "120"))
    if minutes <= 0:
        raise ValueError("DIST_TIMEOUT_MINUTES must be a positive integer")
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=minutes))


# Guard the early call only: importing this module outside torchrun must stay
# harmless, while __main__ still surfaces the usual "RANK not set" error.
if int(os.environ.get("WORLD_SIZE", -1)) != -1:
    init_dist_once()

from cogact.overwatch import initialize_overwatch
from cogact.training import VLAMetrics
from cogact.utils.torch_utils import set_global_seed, requires_grad
from cogact.datasets.materialize import get_dataset_and_collator
from cogact.training.strategies.vla_fsdp import VLAFSDPStrategy
import torch.distributed as dist

from cogact.models.vla_builder import build_vla, load_vla_checkpoint
from cogact.models.policy_head.flow_policy import FlowModel
from cogact.models.loss.keypoint_loss import KeypointLossCalculator
from omegaconf import DictConfig, OmegaConf

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)

import torch.distributed as dist

from torch.utils.data import DataLoader

import torch
import numpy as np
import random

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def setup_seed(seed, rank=0):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)

    

def get_epoch_and_step_from_checkpoint(checkpoint_path):
    if checkpoint_path is None:
        return 0, 0
    try:
        basename = os.path.basename(checkpoint_path)
        arr = basename.split('.')[0].split('-')
        epoch = int(arr[0].split('=')[1])
        step = int(arr[1].split('=')[1])
        return epoch, step
    except Exception as e:
        overwatch.warning(f"Error parsing checkpoint path {checkpoint_path}: {e}")
        return 0, 0

def find_last_checkpoint(checkpoint_dir, has_optimizer=False):
    checkpoint_dir = os.path.join(checkpoint_dir, "checkpoints")
    if not os.path.exists(os.path.join(checkpoint_dir)):
        return None
    checkpoint_list = os.listdir(os.path.join(checkpoint_dir))
    overwatch.info(f"All checkpoints: {checkpoint_list}")
    step_checkpoint_list = []
    for folder in checkpoint_list:
        if os.path.isdir(os.path.join(checkpoint_dir, folder)):
            files = os.listdir(os.path.join(checkpoint_dir, folder))
            if 'weights.pt' not in files:
                continue
            if has_optimizer and 'optimizer.pt' not in files:
                continue
            epoch, step = get_epoch_and_step_from_checkpoint(os.path.join(checkpoint_dir, folder))
            step_checkpoint_list.append((step, folder))
    step_checkpoint_list.sort(reverse=True)
    for step, folder in step_checkpoint_list:
        try:
            model_file_size = os.path.getsize(os.path.join(checkpoint_dir, folder, 'weights.pt'))
            if model_file_size == 0:
                overwatch.warning(f"Model file {os.path.join(checkpoint_dir, folder, 'weights.pt')} is empty.")
                continue
            if has_optimizer:
                optimizer_file_size = os.path.getsize(os.path.join(checkpoint_dir, folder, 'optimizer.pt'))
                if optimizer_file_size == 0:
                    overwatch.warning(f"Optimizer file {os.path.join(checkpoint_dir, folder, 'optimizer.pt')} is empty.")
                    continue
            overwatch.info(f"Found checkpoint: {os.path.join(checkpoint_dir, folder)}")
            return os.path.join(checkpoint_dir, folder)
        except Exception as e:
            overwatch.error(f"Error loading checkpoint {os.path.join(checkpoint_dir, folder)}: {e}")
    return None


@hydra.main(version_base=None, config_path="../../configs/defaults", config_name="cogact2.ft.cotrain")
def main(configs: DictConfig):
    """Build datasets/model and run distributed training or checkpoint restoration.

    Args:
        configs: Hydra DictConfig containing composed model, dataset and trainer settings.

    Returns:
        None.
    """
    if type(configs.batch_size) is not int or configs.batch_size <= 0:
        raise ValueError("Set a positive batch_size at launch (per-device batch).")
    init_dist_once()
    OmegaConf.resolve(configs)
    overwatch.info(f"rotation_type: {configs.rotation_type}")
    overwatch.info(f"Initializing distributed training... local_rank={overwatch.local_rank()}")
    torch.cuda.set_device(device_id := overwatch.local_rank())
    # 仅启用机械臂叠加渲染的数据集需要 EGL 设备。
    if OmegaConf.select(
        configs,
        "train_dataset.datasets_params.ImageActEpisodicDataset.arm_overlay.enable",
        default=False,
    ):
        if "EGL_DEVICE_ID" not in os.environ:
            # NVIDIA EGL device enumeration initializes driver state that cannot
            # be inherited safely by forked DataLoader workers (EGL_BAD_ACCESS).
            # Probe in a separate process so each worker initializes EGL itself.
            egl_devices = json.loads(subprocess.check_output(
                [sys.executable, "-c",
                 "import json; from pyrender.platforms import egl; "
                 "print(json.dumps([device.name for device in egl.query_devices()]))"],
                text=True,
            ))
            egl_device_count = len(egl_devices)
            if egl_device_count == 0:
                raise RuntimeError("No EGL devices are available for arm overlay rendering")
            if overwatch.is_rank_zero():
                overwatch.info(
                    f"Available EGL devices ({egl_device_count}): "
                    f"{egl_devices}"
                )
            os.environ["EGL_DEVICE_ID"] = str(device_id % egl_device_count)
        overwatch.info(f"EGL renderer device: {os.environ['EGL_DEVICE_ID']}")

    torch.cuda.empty_cache()  
     
    overwatch.info("CogACT Training :: Creating Folders", ctx_level=1)
    os.makedirs(configs["output_root"], exist_ok=True)
    overwatch.info(f"Output root: {configs['output_root']}")
    
    run_id = configs["task_name"] if "task_name" in configs else None
    batch_size = configs["batch_size"]
    
    checkpoint_dir = os.path.join(configs["output_root"], run_id)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    worker_init_fn = set_global_seed(configs["seed"], get_worker_init_fn=True)

    if overwatch.rank() == 0:
        with open(os.path.join(checkpoint_dir, "config.yaml"), "w") as f:
            OmegaConf.save(config=configs, f=f, resolve=True)
        overwatch.info("Config saved to {}".format(checkpoint_dir), ctx_level=1)
        overwatch.info(OmegaConf.to_yaml(configs), ctx_level=1)

    dist.barrier()
    
    overwatch.info("Loading model", ctx_level=1)
    resume_step = 0
    resume_epoch = 0
    checkpoint_load_path = None
    if configs["resume"] == True:
        if checkpoint_load_path is None:
            checkpoint_load_path = find_last_checkpoint(checkpoint_dir, has_optimizer=True)
        if checkpoint_load_path is not None:
            resume_epoch, resume_step = get_epoch_and_step_from_checkpoint(checkpoint_load_path)
            overwatch.info(f"Resume from {checkpoint_load_path}, epoch: {resume_epoch}, step: {resume_step}")
    
    freeze_vlm = configs["freeze_vlm"]
    freeze_vision = configs["freeze_vision"]

    model = build_vla(
        configs=configs,
        precision=configs["trainer"]["precision"],
    )

    if checkpoint_load_path is None:
        if configs["pretrain_model_load_path"]:
            pretrain_model_load_path = configs["pretrain_model_load_path"]
            if not os.path.isfile(pretrain_model_load_path):
                pretrain_model_load_path = os.path.join(pretrain_model_load_path, "weights.pt")
            model = load_vla_checkpoint(model, pretrain_model_load_path, load_from_pretrained_ckpt=True)
    else:
        model = load_vla_checkpoint(model, os.path.join(checkpoint_load_path, "weights.pt"))

    def requires_grad(model, flag=True):
        """
        Set requires_grad flag for all parameters in a model.
        """
        for p in model.parameters():
            p.requires_grad = flag    
    if freeze_vlm:
        model.set_vlm_requires_grad(False)
    if freeze_vision:
        requires_grad(model.vision_tower, False)
    
    if overwatch.rank() == 0:
        overwatch.info(f"Model Structure: {model}")
        action_head_model_size = 0
        total_model_size = 0
        for name, param in model.named_parameters():
            if "act_head" in name:
                action_head_model_size += param.numel()
            total_model_size += param.numel()
        overwatch.info(f"Total model size: {total_model_size}")
        overwatch.info(f"Action head model size: {action_head_model_size}")

    processor = model.processor
    vla_dataset, norm_config, collator, batch_sampler = get_dataset_and_collator(
        configs["train_dataset"]["data_root_dir"],
        configs["train_dataset"]["data_mix"],
        shard_num=dist.get_world_size(),
        shard_index=dist.get_rank(),
        seed=configs["train_dataset"]["seed"],
        processor=processor,
        batch_size=batch_size,
        train_dataset_config=configs["train_dataset"],
    )
    if isinstance(model.act_head, FlowModel) and isinstance(model.act_head.loss_calculator, KeypointLossCalculator):
        model.act_head.loss_calculator.set_norm_config(norm_config)
    if overwatch.rank() == 0:
        with open(os.path.join(checkpoint_dir, "norm_config.json"), "w") as f:
            json.dump(norm_config, f, indent=2)
        overwatch.info(f"Norm config saved to {os.path.join(checkpoint_dir, 'norm_config.json')}", ctx_level=1)

        # Save ActionFeature/StateFeature dimension mappings
        from cogact.datasets.utils.action_feature import ActionFeature, StateFeature
        action_feature_config = {
            "ActionFeature": ActionFeature.to_dict(),
            "StateFeature": StateFeature.to_dict(),
        }
        with open(os.path.join(checkpoint_dir, "action_feature.json"), "w") as f:
            json.dump(action_feature_config, f, indent=2)
        overwatch.info(f"Action feature config saved to {os.path.join(checkpoint_dir, 'action_feature.json')}", ctx_level=1)
    strategy_name = configs["trainer"].get("strategy", "vla_fsdp")
    if strategy_name == "vla_fsdp":
        strategy_class = VLAFSDPStrategy
    else:
        raise ValueError(f"Unknown training strategy: {strategy_name}")
    scheme_kwargs = OmegaConf.to_container(configs["trainer"]["scheme"], resolve=True)
    gc_targets = scheme_kwargs.pop("grad_checkpointing_targets", None)
    training_strategy = strategy_class(
        vla=model,
        device_id=overwatch.local_rank(),
        stage=None,
        worker_init_fn=worker_init_fn,
        **scheme_kwargs
    )

    auto_wrap_policy = model.get_fsdp_wrap_policy()
    checkpointing_policy = model.get_grad_checkpointing_policy(targets=gc_targets)
    overwatch.info(
        f"Gradient checkpointing targets: {gc_targets}, "
        f"checkpoint module set = {checkpointing_policy}"
    )
    
    training_strategy.run_setup(
        run_dir=checkpoint_dir,
        n_train_examples=len(vla_dataset),
        auto_wrap_policy_modules=auto_wrap_policy,
        checkpointing_policy_modules=checkpointing_policy,
    )
    
    if configs["resume"] == True and checkpoint_load_path is not None:
        training_strategy.load_optimizer_and_scheduler(checkpoint_load_path, resume_step=resume_step)
        training_strategy.load_ema(checkpoint_load_path)
    
    trackers = list(configs["trainer"]["logger"])
    overwatch.info(f"Creating Metrics with Active Trackers => `{trackers}`")
    metrics = VLAMetrics(
        trackers,
        hparams=OmegaConf.to_container(configs, resolve=True),
        run_id=run_id,
        run_dir=checkpoint_dir,
        wandb_project=configs["wandb_project"],
        wandb_entity=configs["wandb_entity"],
        resume_step=resume_step,
        resume_epoch=resume_epoch,
    )
    
    overwatch.info("Creating Dataloader", ctx_level=1)

    num_workers = configs["num_workers"]
    prefetch_factor = configs.get("prefetch_factor", 2)
    # prefetch_factor must be > 0 when num_workers > 0, otherwise set to None
    if num_workers == 0 or prefetch_factor is None or prefetch_factor <= 0:
        prefetch_factor = None
    overwatch.info(f"num_workers: {num_workers}, prefetch_factor: {prefetch_factor}")
    batch_sampler.set_epoch(resume_epoch, resume_step * training_strategy.grad_accumulation_steps)

    setup_seed(configs["seed"], rank=torch.distributed.get_rank())
    
    dataloader = DataLoader(
        vla_dataset,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        worker_init_fn=worker_init_fn,
        persistent_workers=True if num_workers > 0 else False,
        pin_memory=True if num_workers > 0 else False,
    )

    # Run VLA Training
    overwatch.info("Starting VLA Training Loop")
    training_strategy.run_training(
        dataloader,
        metrics,
        start_global_step=resume_step,
        start_epoch=resume_epoch,
        save_interval=configs["save_steps"],
        epoch_save_interval=configs["epoch_save_interval"],
    )

    # Finalize
    overwatch.info("Done with Training =>> Finalizing Metrics")
    metrics.finalize()

    overwatch.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    # print the traceback on segfaults
    faulthandler.enable()

    main()
