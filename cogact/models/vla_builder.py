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

def _shrink_typed_pe_to_checkpoint(model, checkpoint):
    """TEMPORARY: let pre-2026-08 checkpoints load after the typed-PE default grew.

    ``DEFAULT_MAX_LENS[IMAGE_EXTRA_*]`` went 256 -> 512. Checkpoints trained
    before that only recorded ``{enabled, init_std}`` in their config, so they
    rebuild at 512 and fail with a state_dict size mismatch. Those runs never
    emitted an index >= their own max_len, so truncating the table back to the
    checkpoint's row count reproduces the original model exactly.

    Only shrinks (checkpoint smaller than model). The opposite direction is a
    real incompatibility and is left to the normal load error.
    """
    pe = getattr(model, "typed_position_embedding", None)
    if pe is None:
        return
    for name, emb in pe.embeddings.items():
        ckpt_w = checkpoint.get(f"typed_position_embedding.embeddings.{name}.weight")
        if ckpt_w is None or ckpt_w.shape[0] >= emb.weight.shape[0]:
            continue
        n_ckpt = int(ckpt_w.shape[0])
        overwatch.warning(
            f"typed_position_embedding.{name}: checkpoint has {n_ckpt} rows, "
            f"model built {emb.weight.shape[0]}. Shrinking to the checkpoint's "
            f"size (old default max_len)."
        )
        new_emb = torch.nn.Embedding(n_ckpt, pe.hidden_size)
        new_emb.to(device=emb.weight.device, dtype=emb.weight.dtype)
        pe.embeddings[name] = new_emb
        for ftype in list(pe.max_lens):
            if ftype.name == name:
                pe.max_lens[ftype] = n_ckpt


def load_vla_checkpoint(model, checkpoint_path, *, strict=False):
    overwatch.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if strict:
        # Architecture-matching continuation must not shrink embeddings, skip
        # parameters or fall back to a partial load.
        model.load_state_dict(checkpoint, strict=True)
        overwatch.info("Checkpoint loaded successfully (strict)")
        return model

    _shrink_typed_pe_to_checkpoint(model, checkpoint)

    # These two parameters are relatived to the image number. Now just hack and skip loading them when there is a size mismatch
    SIZE_MISMATCH_ALLOWED_KEYS = {
        "act_head.net.z_embedder.uncondition",
    }
    model_state = model.state_dict()
    for key in SIZE_MISMATCH_ALLOWED_KEYS:
        if key in checkpoint and key in model_state and checkpoint[key].shape != model_state[key].shape:
            overwatch.warning(
                f"Size mismatch for '{key}': "
                f"checkpoint {list(checkpoint[key].shape)} vs "
                f"model {list(model_state[key].shape)}. "
                f"Skipping this parameter (using model's initialization)."
            )
            del checkpoint[key]

    try:
        model.load_state_dict(checkpoint, strict=True)
    except RuntimeError as e:
        overwatch.warning(str(e))
        model.load_state_dict(checkpoint, strict=False)
    overwatch.info("Checkpoint loaded successfully")
    return model
