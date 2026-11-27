# Source: cogact/models/policy_head/rtc/guided_sampler.py

"""RTC-guided sampling for a ``predict_x0`` CogACT flow policy."""

from __future__ import annotations

import torch

from ..flow_policy import build_time_schedule


def _build_soft_mask(
    chunk_size: int,
    delay: int,
    executed: int,
    *,
    device,
    dtype,
) -> torch.Tensor:
    """Build the soft inpainting mask from the RTC paper."""
    mask = torch.zeros(chunk_size, device=device, dtype=dtype)
    overlap_end = chunk_size - executed
    if overlap_end <= 0:
        return mask

    mask[: min(delay, overlap_end)] = 1.0
    if overlap_end > delay:
        index = torch.arange(delay, overlap_end, device=device, dtype=dtype)
        c = (overlap_end - index) / float(overlap_end - delay + 1)
        mask[delay:overlap_end] = c * (torch.exp(c) - 1.0) / (torch.e - 1.0)
    return mask


def _guidance_weight(t: float, beta: float, sigma_d: float) -> float:
    """Return the scalar PiGDM guidance weight, clipped by ``beta``."""
    denominator = t * (1.0 - t) * sigma_d**2
    if denominator <= 0.0:
        return beta
    numerator = t**2 + sigma_d**2 * (1.0 - t) ** 2
    return min(beta, numerator / denominator)


@torch.no_grad()
def guided_sample(
    flow_model,
    action_features: torch.Tensor,
    action_mask: torch.Tensor,
    previous_chunk: torch.Tensor,
    noisy_action: torch.Tensor,
    *,
    delay: int,
    executed: int,
    sample_step: int,
    beta: float,
    sigma_d: float,
    apply_action_mask: bool,
    sampler_type: str = "uniform",
    rescale_t: float = 1.0,
    polynomial_power: float | None = None,
    attention_mask=None,
    **model_kwargs,
) -> torch.Tensor:
    """Sample a chunk while guiding its overlap toward the previous chunk.

    ``previous_chunk`` must be the normalized sampler feature returned by the
    preceding request, not the unnormalized robot action.
    """
    if not getattr(flow_model, "predict_x0", False) or getattr(
        flow_model, "predict_x0_v", False
    ):
        raise ValueError("RTC requires predict_x0=True and predict_x0_v=False")
    if delay < 0 or executed < 0:
        raise ValueError("RTC delay and executed steps must be non-negative")
    if beta <= 0.0:
        raise ValueError("rtc_beta must be positive")
    if sigma_d <= 0.0:
        raise ValueError("rtc_sigma_d must be positive")

    batch_size, chunk_size, action_dim = previous_chunk.shape
    expected_chunk_size = flow_model.future_action_window_size + 1
    if chunk_size != expected_chunk_size:
        raise ValueError(
            f"previous chunk length {chunk_size} does not match model chunk size "
            f"{expected_chunk_size}"
        )
    if action_dim != flow_model.in_channels:
        raise ValueError(
            f"previous chunk action dim {action_dim} does not match model action dim "
            f"{flow_model.in_channels}"
        )
    if batch_size != action_features.shape[0]:
        raise ValueError(
            f"previous chunk batch size {batch_size} does not match inference batch "
            f"size {action_features.shape[0]}"
        )
    if delay + executed >= chunk_size:
        raise ValueError("RTC requires delay + executed < chunk size")

    device = action_features.device
    dtype = torch.float32
    overlap = chunk_size - executed

    target = torch.zeros(
        batch_size, chunk_size, action_dim, device=device, dtype=dtype
    )
    target[:, :overlap] = previous_chunk[:, executed:].to(device=device, dtype=dtype)
    soft_mask = _build_soft_mask(
        chunk_size, delay, executed, device=device, dtype=dtype
    ).view(1, chunk_size, 1)

    schedule = build_time_schedule(
        sample_step,
        sampler_type=sampler_type,
        rescale_t=rescale_t,
        polynomial_power=polynomial_power,
    )
    if tuple(noisy_action.shape) != (batch_size, chunk_size, action_dim):
        raise ValueError(
            "initial noise must have shape "
            f"[{batch_size}, {chunk_size}, {action_dim}], got {list(noisy_action.shape)}"
        )
    noisy_action = noisy_action.to(device=device, dtype=dtype)

    net_kwargs = {
        "x_mask": action_mask,
        "z_attn_mask": attention_mask,
        **model_kwargs,
    }
    for t, t_previous in zip(schedule[:-1], schedule[1:]):
        t = float(t)
        t_previous = float(t_previous)
        with torch.enable_grad():
            action_t = noisy_action.detach().requires_grad_(True)
            timestep = torch.full(
                (batch_size,), t * 1000.0, device=device, dtype=action_t.dtype
            )
            prediction = flow_model.net(
                action_t, timestep, action_features, **net_kwargs
            )
            if isinstance(prediction, tuple):
                prediction = prediction[0]
            error = (target - prediction) * soft_mask
            # Reuse the normal-inference mask; RTC has no hard-coded dimensions.
            if apply_action_mask:
                error = error * action_mask
            (gradient,) = torch.autograd.grad(
                prediction,
                action_t,
                grad_outputs=error,
                create_graph=False,
                retain_graph=False,
            )

        velocity = (action_t.detach() - prediction.detach()) / max(t, 1e-6)
        velocity -= _guidance_weight(t, beta, sigma_d) * gradient
        noisy_action = (
            action_t.detach() - (t - t_previous) * velocity
        ).detach()

    return noisy_action
