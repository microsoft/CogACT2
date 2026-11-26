"""Shared CogACT inference and provenance, with no benchmark dependencies."""

INFERENCE_PRESETS = ("none", "bf16_trim", "fp32", "fp32_trim")


def resolve_inference_preset(preset, *, fp32=False, trim_condition_padding=False, auto_cast_bf16=True):
    """Combine independent switches with the caller's existing inference settings."""
    if preset not in INFERENCE_PRESETS:
        raise ValueError(f"Unknown inference_preset={preset!r}")
    if trim_condition_padding or preset in ("bf16_trim", "fp32_trim"):
        if preset == "none":
            fp32 = fp32 or not auto_cast_bf16
        return "fp32_trim" if fp32 or preset in ("fp32", "fp32_trim") else "bf16_trim"
    return "fp32" if fp32 else preset
