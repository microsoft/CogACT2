import json
import torch
from cogact.models import vla
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)

def build_vla(configs, precision="bf16"):
    model_fn = getattr(vla, configs["vla_name"])

    model = model_fn(
        configs=configs["model"] if "model" in configs else configs,
    )
    model = model.train()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    overwatch.info(f"Trainable Model Parameters: {total_params/1e6:.2f}M/{all_params/1e6:.2f}M")
    return model

def load_vla_checkpoint(model, checkpoint_path, load_from_pretrained_ckpt=False,
                        strict: bool = False):
    """Load v4.5 weights, allowing explicit finetune initialization when requested.

    Args:
        model: Target model whose parameter names and shapes define the layout.
        checkpoint_path: Path to a complete model state dictionary.
        load_from_pretrained_ckpt: Use target-model initialization for history-state
            encoder weights absent from the checkpoint; default False.
        strict: Require exact keys and shapes without permitted initialization;
            default False. With False, the learned CFG token may also be
            initialized when its view-dependent shape differs; other missing
            or unexpected keys always raise.
    Returns:
        The input model with loaded weights.
    """
    overwatch.info(f"Loading checkpoint from {checkpoint_path}")
    load_options = {"weights_only": True} if strict else {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", **load_options)
    if strict:
        model.load_state_dict(checkpoint, strict=True)
        overwatch.info(f"Strict checkpoint load passed: {len(checkpoint)} tensors")
        return model

    # The learned CFG token shape depends on the number of condition tokens.
    SIZE_MISMATCH_ALLOWED_KEYS = {
        "act_head.net.z_embedder.uncondition",
    }
    model_state = model.state_dict()
    # Missing history-state weights use model initialization when finetuning is enabled.
    allowed_missing_keys = [
        "extra_encoders.history_state.projector.0.weight",
        "extra_encoders.history_state.projector.0.bias",
        "extra_encoders.history_state.projector.2.weight",
        "extra_encoders.history_state.projector.2.bias",
    ]
    new_weight_keys = set(allowed_missing_keys) & model_state.keys()
    allowed_missing = set()
    if load_from_pretrained_ckpt:
        allowed_missing.update(new_weight_keys - checkpoint.keys())
        for key in sorted(allowed_missing):
            overwatch.info(f"Initializing new finetune weight from model initialization: {key}")
    for key in SIZE_MISMATCH_ALLOWED_KEYS:
        if key in checkpoint and key in model_state and checkpoint[key].shape != model_state[key].shape:
            overwatch.warning(
                f"Size mismatch for '{key}': "
                f"checkpoint {list(checkpoint[key].shape)} vs "
                f"model {list(model_state[key].shape)}. "
                f"Skipping this parameter (using model's initialization)."
            )
            del checkpoint[key]
            allowed_missing.add(key)

    for key in allowed_missing:
        checkpoint[key] = model_state[key]
    model.load_state_dict(checkpoint, strict=True)
    overwatch.info("Checkpoint loaded successfully")
    return model
