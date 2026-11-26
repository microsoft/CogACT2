# Source: cogact/models/vla_builder.py

import torch
from . import vla
from ..overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

def build_vla(configs, precision="bf16"):
    model_fn = getattr(vla, configs["vla_name"])

    model = model_fn(
        configs=configs["model"] if "model" in configs else configs,
    )
    model = model.train()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    # print({k for k, v in model.named_parameters() if v.requires_grad})
    overwatch.info(f"Trainable Model Parameters: {total_params/1e6:.2f}M/{all_params/1e6:.2f}M")
    return model

def load_vla_checkpoint(model, checkpoint_path, *, strict: bool = False):
    """Load checkpoint weights with strict matching or legacy compatibility.

    Args:
        model: nn.Module constructed with the target inference configuration.
        checkpoint_path: str or Path to full model weights.
        strict: bool, default False; True loads a weights-only state dict
            and requires exact parameter keys and shapes. False enables
            compatibility loading for older inference checkpoints.

    Returns:
        nn.Module: the input model with checkpoint weights loaded.
    """
    overwatch.info(f"Loading checkpoint from {checkpoint_path}")
    load_options = {"weights_only": True} if strict else {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", **load_options)
    if strict:
        model.load_state_dict(checkpoint, strict=True)
        overwatch.info(f"Strict checkpoint load passed: {len(checkpoint)} tensors")
        return model

    model_state = model.state_dict()
    # The unconditional embedding shape depends on the number of images.
    key = "act_head.net.z_embedder.uncondition"
    if key in checkpoint and key in model_state and checkpoint[key].shape != model_state[key].shape:
        overwatch.warning(
            f"Size mismatch for '{key}': "
            f"checkpoint {list(checkpoint[key].shape)} vs model {list(model_state[key].shape)}. "
            f"Skipping this parameter (using model's initialization)."
        )
        checkpoint[key] = model_state[key]

    history_projector_keys = {
        "extra_encoders.history_state.projector.0.weight",
        "extra_encoders.history_state.projector.0.bias",
        "extra_encoders.history_state.projector.2.weight",
        "extra_encoders.history_state.projector.2.bias",
    }
    if history_projector_keys & model_state.keys():
        model.load_state_dict(checkpoint, strict=True)
    else:
        try:
            model.load_state_dict(checkpoint, strict=True)
        except RuntimeError as e:
            overwatch.warning(str(e))
            model.load_state_dict(checkpoint, strict=False)
    overwatch.info("Checkpoint loaded successfully")
    return model
