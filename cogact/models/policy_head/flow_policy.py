from cogact.models.policy_head.flow_matching.sde_lib import RectifiedFlow
from cogact.models.loss import build_loss_calculator
import torch
from torch import nn
import numpy as np

def logit_normal_sample(mean=0.0, std=1.0, batch_size=1):
    t = torch.sigmoid(torch.randn(batch_size) * std + mean)
    return t

def uniform_sample(batch_size=1, device=None):
    t = (torch.rand(batch_size, device=device) + torch.arange(batch_size, device=device)) / batch_size
    t = t % 1.0
    assert t.max() <= 1.0 and t.min() >= 0.0
    return t

def beta_sample(alpha=1.0, beta=1.5, batch_size=1, device=None):
    dist = torch.distributions.Beta(
        torch.tensor(float(alpha)),
        torch.tensor(float(beta)),
    )
    t = dist.sample((batch_size,))  # [batch_size], 值域 (0, 1)
    if device is not None:
        t = t.to(device)
    return t


SAMPLER_TYPES = ("uniform", "rescale", "polynomial", "two_stage")


def build_time_schedule(sample_step, sampler_type="uniform", rescale_t=1.0, polynomial_power=None):
    """Build descending integration time schedule from t=1 down to t=0.

    Returned array has length ``sample_step + 1`` (i.e. one boundary per Euler step plus the endpoint).

    Three sampler families are supported, and they are mutually exclusive:

    - ``"uniform"``: ``t_i = 1 - i/N``. Equal step size in t. Requires
      ``rescale_t == 1.0`` and ``polynomial_power is None``.
    - ``"rescale"``: Mobius rescaling ``t' = a*t / (1 + (a-1)*t)`` of the
      uniform grid (with ``a = rescale_t``). Used to shift more steps toward
      higher or lower noise levels. ``polynomial_power`` must be None.
    - ``"polynomial"``: ``t_i = (1 - i/N) ** p`` with ``p = polynomial_power``.
      ``p == 1`` degenerates to uniform; ``p > 1`` makes step sizes smaller
      near ``t = 0`` (denser sampling close to the final denoising stage);
      ``p < 1`` does the opposite. Requires ``rescale_t == 1.0``.
    - ``"two_stage"``: coarse-to-fine fixed schedule. Step down from ``t=1`` to
      ``t=0.1`` with step size ``0.1`` (9 steps), then from ``t=0.1`` to ``t=0``
      with step size ``0.01`` (10 steps), for 19 Euler steps total. Ignores
      ``sample_step`` (the schedule is fully determined by the two step sizes).
      Requires ``rescale_t == 1.0`` and ``polynomial_power is None``.
    """
    assert sampler_type in SAMPLER_TYPES, \
        f"Unknown sampler_type {sampler_type!r}; must be one of {SAMPLER_TYPES}"

    if sampler_type == "uniform":
        assert rescale_t == 1.0, \
            f"sampler_type='uniform' requires rescale_t==1.0, got {rescale_t}"
        assert polynomial_power is None, \
            "sampler_type='uniform' does not use polynomial_power; leave it None"
        t_seq = np.linspace(1.0, 0.0, sample_step + 1)
    elif sampler_type == "rescale":
        assert polynomial_power is None, \
            "sampler_type='rescale' does not use polynomial_power; leave it None"
        t = np.linspace(1.0, 0.0, sample_step + 1)
        t_seq = rescale_t * t / (1 + (rescale_t - 1) * t)
    elif sampler_type == "polynomial":
        assert rescale_t == 1.0, \
            f"sampler_type='polynomial' requires rescale_t==1.0, got {rescale_t}"
        assert polynomial_power is not None, \
            "sampler_type='polynomial' requires polynomial_power to be set"
        assert polynomial_power > 0, \
            f"polynomial_power must be > 0, got {polynomial_power}"
        i = np.arange(sample_step + 1)
        t_seq = (1.0 - i / sample_step) ** polynomial_power
    elif sampler_type == "two_stage":
        assert rescale_t == 1.0, \
            f"sampler_type='two_stage' requires rescale_t==1.0, got {rescale_t}"
        assert polynomial_power is None, \
            "sampler_type='two_stage' does not use polynomial_power; leave it None"
        stage1 = np.arange(10, 0, -1) / 10.0    # 1.0, 0.9, ..., 0.1
        stage2 = np.arange(9, -1, -1) / 100.0   # 0.09, 0.08, ..., 0.01, 0.0
        t_seq = np.concatenate([stage1, stage2])
    return t_seq


class RandomChunkSampler:
    """Per-sample random chunk-length truncation for action-head training.

    Encapsulates configuration parsing, validation, and runtime mask generation
    so callers (e.g. ``FlowModel``) only need a single entry point. Not an
    ``nn.Module`` since there are no learnable parameters.

    Behavior:
      - When disabled or ``training=False``, ``__call__`` returns the input
        ``x_mask`` unchanged and ``x_attn_mask=None`` so DiT keeps its
        all-ones behavior.
      - When active, samples ``L_i ~ Uniform[min_len, max_len]`` (inclusive) per
        sample. Steps with index ``>= L_i`` are zeroed in ``x_mask`` (loss
        masking) and reported as False via a bool ``x_attn_mask`` of shape
        ``[B, T_x]`` for DiT self-attention masking. The returned
        ``x_attn_mask`` is ANDed with the original per-step validity inferred
        from ``x_mask`` itself, so dataset-level padded steps (where all
        feature dims are masked out) also remain False in ``x_attn_mask``.

    DiT consumes ``x_attn_mask`` only alongside the cond-stream mask, so
    enabling this requires ``act_head.use_attn_mask=true``; otherwise DiT
    raises at the first forward.

    ``max_len`` is fixed by the caller (== ``future_action_window_size + 1``)
    and is intentionally not part of the user-facing config.
    """

    def __init__(self, enabled: bool, min_len, max_len: int):
        # `min_len` may be None when disabled; only validated below when enabled.
        self.enabled = bool(enabled)
        self.min_len = min_len
        self.max_len = int(max_len)
        if self.enabled:
            assert self.min_len is not None, "RandomChunkSampler enabled but min_len is None"
            assert 1 <= self.min_len <= self.max_len, \
                f"min_len {self.min_len} must be in [1, {self.max_len}]"

    @classmethod
    def from_config(cls, cfg, *, max_len: int) -> "RandomChunkSampler":
        """Build from a config block (dict-like) found under ``act_head.flow_matching_config.random_chunk``.

        ``max_len`` is provided by the caller (``future_action_window_size + 1``)
        and must NOT appear in ``cfg`` — that key is rejected to keep the
        action chunk length aligned with model configuration.
        """
        if cfg is None or not cfg.get("enabled", False):
            return cls(enabled=False, min_len=None, max_len=max_len)

        assert "max_len" not in cfg, \
            "random_chunk.max_len is not configurable; it is fixed to future_action_window_size + 1"
        sample_method = cfg.get("sample_method", "uniform")
        assert sample_method == "uniform", \
            f"random_chunk.sample_method only supports 'uniform' for now, got {sample_method}"
        return cls(enabled=True, min_len=int(cfg["min_len"]), max_len=max_len)

    def __call__(self, x_mask: torch.Tensor, training: bool):
        """Return ``(x_mask, x_attn_mask)`` after applying random chunk truncation.

        Args:
            x_mask: tensor of shape ``[B, T_x]`` or ``[B, T_x, D]``.
            training: whether the parent module is in training mode.

        The returned ``x_attn_mask`` combines two sources of invalidity:
          1. Per-sample random chunk truncation: steps with index ``>= L_i``
             are marked invalid (loss + attention masking).
          2. Original per-step validity inferred from ``x_mask``: a step is
             considered originally invalid if every feature dim at that step
             is masked out (e.g. dataset padding from
             ``mask_padding_action=True``). Such steps remain False in
             ``x_attn_mask`` even when they fall within the sampled chunk.
        """
        if not (self.enabled and training):
            return x_mask, None

        B, T_x = x_mask.shape[0], x_mask.shape[1]
        assert T_x == self.max_len, \
            f"x_mask T_x ({T_x}) != max_len ({self.max_len})"

        # Per-step original validity from x_mask itself.
        if x_mask.dim() == 3:
            orig_valid_steps = x_mask.bool().any(dim=-1)  # [B, T_x]
        else:
            orig_valid_steps = x_mask.bool()              # [B, T_x]

        chunk_lens = torch.randint(
            self.min_len, self.max_len + 1, (B,), device=x_mask.device,
        )  # [B], values in [min_len, max_len]
        step_idx = torch.arange(T_x, device=x_mask.device)[None, :]  # [1, T_x]
        chunk_valid_steps = (step_idx < chunk_lens[:, None])         # [B, T_x] bool

        # Final validity must respect both random chunk truncation AND the
        # original dataset-level per-step validity.
        valid_steps = chunk_valid_steps & orig_valid_steps           # [B, T_x] bool

        if x_mask.dim() == 3:
            x_mask = x_mask * valid_steps.unsqueeze(-1).to(x_mask.dtype)
        else:
            x_mask = x_mask * valid_steps.to(x_mask.dtype)

        return x_mask, valid_steps


class FlowModel(nn.Module):
    def __init__(self, net,
                in_channels,
                future_action_window_size,
                loss_config,
                past_action_window_size=0,
                sigma_min=1e-5,
                time_sample_method='uniform',
                predict_x0=False,
                predict_x0_v=False,
                sample_mean=0.0,
                beta_alpha=1.0,
                beta_beta=1.5,
                random_chunk=None,
                cfg_type: str = "learnable_token",
                class_dropout_prob: float = 0.1,
                rotation_type='6d'):
        super().__init__()
        assert cfg_type in {"learnable_token", "attn_mask"}, \
            f"unknown cfg_type={cfg_type!r}"
        self.cfg_type = cfg_type
        self.class_dropout_prob = class_dropout_prob
        self.in_channels = in_channels
        self.past_action_window_size = past_action_window_size
        self.future_action_window_size = future_action_window_size
        self.time_sample_method = time_sample_method
        self.predict_x0 = predict_x0
        self.predict_x0_v = predict_x0_v
        self.sample_mean = sample_mean
        self.beta_alpha = beta_alpha
        self.beta_beta = beta_beta
        assert self.beta_alpha > 0 and self.beta_beta > 0, \
            f"Beta sampling requires alpha>0 and beta>0, got alpha={self.beta_alpha}, beta={self.beta_beta}"

        # --- random_chunk sampler ---
        # Encapsulates per-sample chunk-length truncation behavior. When
        # disabled, becomes a no-op at call time. ``max_len`` is fixed to
        # ``future_action_window_size + 1`` (== action_chunk_size) and is not
        # user-configurable.
        self.random_chunk = RandomChunkSampler.from_config(
            random_chunk,
            max_len=future_action_window_size + 1,
        )

        self.net = net
        self.flow = RectifiedFlow()
        self.sigma_min = sigma_min

        self.loss_calculator = build_loss_calculator(loss_config, rotation_type=rotation_type)

    def set_key_frame_mode(self):
        self.loss_calculator.minimize_second_order_weight = 0.0
        self.loss_calculator.minimize_third_order_weight = 0.0
        self.loss_calculator.first_order_weight = 0.0
        self.loss_calculator.second_order_weight = 0.0

    def loss(self, x, z, x_mask, return_all_hidden_states=False, global_step=None, attn_mask=None,
             intrinsic=None, cam2world=None, image_grid_patch=None, type_ids=None,
             patch_ij=None, patch_hw=None):
        """Compute flow-matching training loss.

        Args:
            x: Ground-truth action tokens [B, T, C].
            z: Conditioning features.
            x_mask: Binary mask over action dimensions.
            return_all_hidden_states: If True, also return intermediate DiT hidden states.
            global_step: Current training step (forwarded to loss calculator).
            attn_mask: Optional attention mask.
        """
        # Per-sample random chunk truncation (no-op when disabled / not training).
        x_mask, x_attn_mask = self.random_chunk(x_mask, training=self.training)

        # CFG via attn_mask: per-sample drop the entire condition by zeroing
        # the cond attn_mask. The unconditional branch reuses the same z but
        # is fully masked out, so action tokens only self-attend.
        if self.cfg_type == "attn_mask":
            assert attn_mask is not None, \
                "cfg_type='attn_mask' requires upstream to pass a condition attn_mask (set use_attn_mask=True)"
            cond_mask = attn_mask.bool().clone()
            if self.training and self.class_dropout_prob > 0:
                drop_ids = torch.rand(z.shape[0], device=z.device) < self.class_dropout_prob
                cond_mask = cond_mask & (~drop_ids[:, None])
            attn_mask = cond_mask

        noise = self.flow.get_noise(x)  # [B, T, C]

        if self.time_sample_method == 'uniform':
            timestep = uniform_sample(batch_size=x.shape[0], device=x.device).to(dtype=x.dtype)
        elif self.time_sample_method == 'beta':
            timestep = beta_sample(
                alpha=self.beta_alpha, beta=self.beta_beta,
                batch_size=x.shape[0], device=x.device,
            ).to(dtype=x.dtype)
        elif self.time_sample_method == 'logit':
            timestep = logit_normal_sample(mean=self.sample_mean, std=1.0, batch_size=x.shape[0]).to(x.device, dtype=x.dtype)
        else:
            raise ValueError(f"Unknown time_sample_method: {self.time_sample_method!r}")
        timestep = timestep * 0.999 + 0.001

        # Flow forward process
        t_expand = timestep[:, None, None]
        x_t = t_expand * noise + (1. - t_expand) * x

        # Compute target based on prediction mode
        target = noise - x
        if self.predict_x0:
            target = x
        if self.predict_x0_v:
            target = x / t_expand

        # Prepare input
        x_t = x_t * x_mask
        x_t = torch.cat([x_t, x_mask], dim=2)

        # Forward pass
        prope_kwargs = dict(intrinsic=intrinsic, cam2world=cam2world,
                            image_grid_patch=image_grid_patch, type_ids=type_ids,
                            patch_ij=patch_ij, patch_hw=patch_hw)
        if not return_all_hidden_states:
            score = self.net(x_t, timestep*1000, z, z_attn_mask=attn_mask, x_attn_mask=x_attn_mask, **prope_kwargs)
            all_hidden_states = None
        else:
            score, all_hidden_states = self.net(x_t, timestep*1000, z, return_all_hidden_states=True, z_attn_mask=attn_mask, x_attn_mask=x_attn_mask, **prope_kwargs)

        # Compute losses using LossCalculator
        loss_dict = self.loss_calculator.compute_loss(
            score=score,
            target=target,
            x_mask=x_mask,
            timestep=timestep,
            global_step=global_step,
        )

        return loss_dict, all_hidden_states

    @torch.no_grad()
    def _sample(self, sample_fn, noisy_action, sample_step, model_kwargs=None, device=None,
                sampler_type="uniform", rescale_t=1.0, polynomial_power=None,
                sampling_trace=None, start_t=1.0):
        """Run Euler ODE solver to denoise ``noisy_action``."""
        model_kwargs = model_kwargs or {}

        # Build time schedule
        if start_t is not None and start_t < 1.0:
            t_seq = [start_t, 0]
        else:
            t_seq = build_time_schedule(
                sample_step,
                sampler_type=sampler_type,
                rescale_t=rescale_t,
                polynomial_power=polynomial_power,
            )
        t_pairs = [(t_seq[i], t_seq[i + 1]) for i in range(len(t_seq) - 1)]

        for t, t_prev in t_pairs:
            t_batch = torch.full((noisy_action.shape[0],), t * 1000,
                                 device=noisy_action.device)
            out = sample_fn(noisy_action, t_batch, **model_kwargs)
            pred = out[0] if isinstance(out, tuple) else out

            if self.predict_x0:
                pred = (noisy_action - pred) / t
            elif self.predict_x0_v:
                pred = noisy_action / t - pred

            noisy_action = noisy_action - (t - t_prev) * pred
            if sampling_trace is not None:
                sampling_trace.append({
                    "t": float(t),
                    "t_previous": float(t_prev),
                    "sampler_action_chunk": noisy_action.cpu().numpy(),
                })
        return noisy_action

    def sample(self, action_features, chunk_size, action_mask, sample_step, cfg_scale=1.0,
               sampler_type="uniform", rescale_t=1.0, polynomial_power=None,
               ground_truth_action=None, start_t=1.0, attn_mask=None,
               intrinsic=None, cam2world=None, image_grid_patch=None, type_ids=None,
               patch_ij=None, patch_hw=None, rtc=None,
               **kwargs):
        B = action_features.shape[0]
        noise = torch.randn(B, chunk_size, self.in_channels, device=action_features.device)   #[B, T, D]
        if start_t is not None and start_t < 1.0:
            assert ground_truth_action is not None
            ground_truth_action = torch.tensor(ground_truth_action, device=action_features.device)
            if ground_truth_action.ndim == 2:
                ground_truth_action = ground_truth_action.unsqueeze(0)
            noise = start_t * noise + (1. - start_t) * ground_truth_action
        using_cfg = cfg_scale > 1.0
        print(
            "Flow Matching Sampling | using_cfg:", using_cfg,
            "cfg_scale:", cfg_scale,
            "sampler_type:", sampler_type,
            "rescale_t:", rescale_t,
            "polynomial_power:", polynomial_power,
        )
        prope_kwargs = dict(intrinsic=intrinsic, cam2world=cam2world,
                            image_grid_patch=image_grid_patch, type_ids=type_ids,
                            patch_ij=patch_ij, patch_hw=patch_hw)

        # RTC changes only the Flow sampling step.
        if rtc is not None:
            if using_cfg:
                raise ValueError("RTC currently requires cfg_scale=1.0")
            if start_t is not None and start_t < 1.0:
                raise ValueError("RTC does not support partial-noise sampling")
            from cogact.models.policy_head.rtc import guided_sample
            return guided_sample(
                self,
                action_features,
                action_mask,
                rtc["previous_sampler_action_chunk"],
                noisy_action=noise,
                delay=rtc["delay_steps"],
                executed=rtc["executed_steps"],
                sample_step=sample_step,
                beta=rtc["beta"],
                sigma_d=rtc["sigma_d"],
                apply_action_mask=rtc["apply_action_mask"],
                sampler_type=sampler_type,
                rescale_t=rescale_t,
                polynomial_power=polynomial_power,
                attention_mask=attn_mask,
                **prope_kwargs,
            )

        if using_cfg:
            def _dup(t):
                return torch.cat([t, t], 0) if t is not None else None
            prope_kwargs = {k: _dup(v) for k, v in prope_kwargs.items()}
            noise = torch.cat([noise, noise], 0)
            if self.cfg_type == "attn_mask":
                assert attn_mask is not None, \
                    "cfg_type='attn_mask' requires upstream to pass a condition attn_mask at sample time"
                z = torch.cat([action_features, action_features], 0)
                cond_mask = attn_mask.bool()
                uncond_mask = torch.zeros_like(cond_mask)
                full_attn_mask = torch.cat([cond_mask, uncond_mask], 0)
                model_kwargs = dict(z=z, x_mask=action_mask, cfg_scale=cfg_scale,
                                    z_attn_mask=full_attn_mask, **prope_kwargs)
            else:
                uncondition = self.net.z_embedder.uncondition
                uncondition = uncondition.unsqueeze(0).expand(B, -1, -1)  # [B, 1, D]
                # Prepend state token if present
                if action_features.shape[1] == uncondition.shape[1] + 1:
                    uncondition = torch.cat([action_features[:, :1], uncondition], dim=1)
                z = torch.cat([action_features, uncondition], 0)
                # Both halves share the same cond mask; the uncondition lives
                # in z, not in the mask.
                model_kwargs = dict(z=z, x_mask=action_mask, cfg_scale=cfg_scale,
                                    z_attn_mask=_dup(attn_mask), **prope_kwargs)
            sample_fn = self.net.forward_with_cfg
        else:
            model_kwargs = dict(z=action_features, x_mask=action_mask, z_attn_mask=attn_mask, **prope_kwargs)
            sample_fn = self.net.forward
        samples = self._sample(
            sample_fn,
            noisy_action=noise,
            sample_step=sample_step,
            model_kwargs=model_kwargs,
            sampler_type=sampler_type,
            rescale_t=rescale_t,
            polynomial_power=polynomial_power,
            start_t=start_t,
            **kwargs
            )
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
        return samples
