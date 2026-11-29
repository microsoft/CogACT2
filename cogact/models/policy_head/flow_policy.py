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

    Args:
        sample_step: Euler step count N; ignored by two_stage.
        sampler_type: uniform, rescale, polynomial or two_stage; default uniform.
        rescale_t: Factor a in a*t/(1+(a-1)*t); must be 1 outside rescale.
        polynomial_power: Positive exponent p in (1-i/N)**p; required for
            polynomial and must be None otherwise.
    Returns:
        NumPy array of N+1 boundaries, including both endpoints. two_stage
        returns 20 boundaries: 9 steps of 0.1, then 10 steps of 0.01.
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

    ``uniform`` samples lengths in [min_len, max_len]. ``half_max`` selects
    max_len with probability 0.5, otherwise uniformly samples [min_len, max_len-1];
    equal bounds always select max_len. Truncation masks both loss and attention
    while preserving invalid dataset frames. Disabled or inference calls keep
    the input mask and derive attention validity without sampling.

    The caller fixes max_len to future_action_window_size + 1.
    """

    def __init__(self, enabled: bool, min_len, max_len: int, sample_method: str = "uniform"):
        # `min_len` may be None when disabled; only validated below when enabled.
        self.enabled = bool(enabled)
        self.min_len = min_len
        self.max_len = int(max_len)
        assert sample_method in ("uniform", "half_max"), \
            f"Unknown random_chunk.sample_method: {sample_method}"
        self.sample_method = sample_method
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
        return cls(enabled=True, min_len=int(cfg["min_len"]), max_len=max_len,
                   sample_method=sample_method)

    def __call__(self, x_mask: torch.Tensor, training: bool):
        """Return ``(x_mask, x_attn_mask)`` after applying random chunk truncation.

        Args:
            x_mask: tensor of shape ``[B, T_x]`` or ``[B, T_x, D]``.
            training: whether the parent module is in training mode.

        Returns:
            tuple: Feature/row mask with the input shape and boolean attention
            mask (B, T_x), intersected with sampled truncation during training.
            Frames with all features masked out remain invalid.
        """
        # Per-step original validity from x_mask itself.
        if x_mask.dim() == 3:
            orig_valid_steps = x_mask.bool().any(dim=-1)  # [B, T_x]
        else:
            orig_valid_steps = x_mask.bool()              # [B, T_x]

        if not (self.enabled and training):
            return x_mask, orig_valid_steps

        B, T_x = x_mask.shape[0], x_mask.shape[1]
        assert T_x == self.max_len, \
            f"x_mask T_x ({T_x}) != max_len ({self.max_len})"

        if self.sample_method == "half_max" and self.min_len < self.max_len:
            chunk_lens = torch.randint(self.min_len, self.max_len, (B,), device=x_mask.device)
            choose_max = torch.rand(B, device=x_mask.device) < 0.5
            chunk_lens = chunk_lens.masked_fill(choose_max, self.max_len)
        else:
            chunk_lens = torch.randint(
                self.min_len, self.max_len + 1, (B,), device=x_mask.device,
            )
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
                time_sample_method='uniform',
                predict_x0=False,
                predict_x0_v=False,
                sample_mean=0.0,
                beta_alpha=1.0,
                beta_beta=1.5,
                random_chunk=None,
                cfg_type: str = "learnable_token",
                class_dropout_prob: float = 0.1,
                rotation_type='6d',
                cfg_visual_only_ratio: float = 0.0):
        """Configure flow training, condition dropout and action sampling.

        Args:
            net: DiT action backbone.
            in_channels: Action feature width A.
            future_action_window_size: Future rows; total action length is this value plus one.
            loss_config: Configuration passed to the loss calculator factory.
            time_sample_method: Training time distribution: uniform, beta or logit.
            predict_x0: Predict clean actions instead of velocity, default False.
            predict_x0_v: Predict clean actions divided by t, default False.
            sample_mean: Mean of logit-normal time sampling, default 0.
            beta_alpha: Positive beta distribution alpha, default 1.
            beta_beta: Positive beta distribution beta, default 1.5.
            random_chunk: Optional random action-length sampler configuration.
            cfg_type: Condition dropout mechanism: learnable_token or attn_mask.
            class_dropout_prob: Total per-sample CFG probability, default 0.1.
            rotation_type: Rotation representation for the loss calculator, default 6d.
            cfg_visual_only_ratio: Fraction of CFG rows retaining images, default 0.

        Returns:
            None.
        """
        super().__init__()
        assert cfg_type in {"learnable_token", "attn_mask"}, \
            f"unknown cfg_type={cfg_type!r}"
        self.cfg_type = cfg_type
        if not 0 <= class_dropout_prob <= 1 or not 0 <= cfg_visual_only_ratio <= 1:
            raise ValueError("CFG probabilities must lie in [0, 1]")
        if cfg_visual_only_ratio > 0 and cfg_type != "attn_mask":
            raise ValueError("visual-only CFG requires cfg_type='attn_mask'")
        self.class_dropout_prob = class_dropout_prob
        self.cfg_visual_only_ratio = cfg_visual_only_ratio
        self.in_channels = in_channels
        self.future_action_window_size = future_action_window_size
        self.time_sample_method = time_sample_method
        self.predict_x0 = predict_x0
        self.predict_x0_v = predict_x0_v
        self.sample_mean = sample_mean
        self.beta_alpha = beta_alpha
        self.beta_beta = beta_beta
        assert self.beta_alpha > 0 and self.beta_beta > 0, \
            f"Beta sampling requires alpha>0 and beta>0, got alpha={self.beta_alpha}, beta={self.beta_beta}"

        self.random_chunk = RandomChunkSampler.from_config(
            random_chunk,
            max_len=future_action_window_size + 1,
        )

        self.net = net

        self.loss_calculator = build_loss_calculator(loss_config, rotation_type=rotation_type)
        if getattr(self.loss_calculator, 'requires_x0', False):
            assert self.predict_x0 and not self.predict_x0_v, \
                'The loss calculator requires predict_x0=True and predict_x0_v=False'

    def loss(self, x, z, x_mask, global_step=None, attn_mask=None,
             type_ids=None, patch_ij=None,
             current_state=None, current_state_mask=None, auxiliary_condition=None, visual_token_mask=None):
        """Sample noisy actions and compute flow-matching loss.

        Args:
            self: FlowModel instance.
            x: Tensor of ground-truth action features (B, T, A); B is base batch, T action-token count and A action
                width.
            z: Tensor of condition features (B, L, C).
            x_mask: Tensor of action-feature validity (B, T, A); zeros exclude inactive dimensions.
                Optionally truncated with x.
            global_step: Optimizer step passed to the loss calculator, default None.
            attn_mask: Condition-token validity (B,L), default None; required for attn_mask CFG.
            visual_token_mask: Bool image positions (B,L), required when using visual-only CFG.
            type_ids: Token types (B,L), required by HWT RoPE.
            patch_ij: Patch indices (B,L,2), -1 for non-image tokens; required by HWT RoPE.
            current_state: Current state features (B,S), following StateFeature; None unless state context is
                needed.
            current_state_mask: State-validity mask (B,S), default None; paired with current_state.
            auxiliary_condition: Extra adaLN features (B,C_aux); None unless an auxiliary embedder is configured.

        Returns:
            Loss dictionary with metrics including scalar "loss".
        """
        # Per-sample random chunk truncation (no-op when disabled / not training).
        x_mask, x_attn_mask = self.random_chunk(x_mask, training=self.training)

        # Sample complete, empty or visual-only conditions at condition batch size.
        auxiliary_drop_mask = None
        if self.cfg_type == "attn_mask":
            assert attn_mask is not None, \
                "cfg_type='attn_mask' requires upstream to pass a condition attn_mask (set use_attn_mask=True)"
            cond_mask = attn_mask.bool().clone()
            if self.training and self.class_dropout_prob > 0:
                u = torch.rand(z.shape[0], device=z.device)
                auxiliary_drop_mask = u < self.class_dropout_prob
                if self.cfg_visual_only_ratio > 0:
                    if visual_token_mask.shape != cond_mask.shape or visual_token_mask.dtype != torch.bool:
                        raise ValueError("visual_token_mask must be bool with the same shape as the condition mask")
                    image_mask = cond_mask & visual_token_mask
                    if not image_mask.any(dim=1).all():
                        raise ValueError("visual-only CFG requires a valid image token in every sample")
                    visual_rows = auxiliary_drop_mask & (
                        u >= self.class_dropout_prob * (1 - self.cfg_visual_only_ratio)
                    )
                    cond_mask = (cond_mask & ~auxiliary_drop_mask[:, None]) | (image_mask & visual_rows[:, None])
                else:
                    cond_mask = cond_mask & ~auxiliary_drop_mask[:, None]
            attn_mask = cond_mask

        x = x.float()
        noise = torch.randn_like(x)  # [B, T, C], FP32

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
        condition_kwargs = dict(type_ids=type_ids, patch_ij=patch_ij)
        if auxiliary_condition is not None:
            condition_kwargs["auxiliary_condition"] = auxiliary_condition
        if auxiliary_drop_mask is not None:
            condition_kwargs["auxiliary_drop_mask"] = auxiliary_drop_mask
        score = self.net(x_t, timestep*1000, z, z_attn_mask=attn_mask, x_attn_mask=x_attn_mask, **condition_kwargs)

        # Compute losses using LossCalculator
        loss_kwargs = {}
        if getattr(self.loss_calculator, 'requires_x0', False):
            loss_kwargs = dict(current_state=current_state, current_state_mask=current_state_mask)
        loss_dict = self.loss_calculator.compute_loss(
            score=score,
            target=target,
            x_mask=x_mask,
            timestep=timestep,
            global_step=global_step,
            **loss_kwargs,
        )

        return loss_dict

    @torch.no_grad()
    def _sample(self, sample_fn, noisy_action, sample_step, model_kwargs=None, device=None,
                sampler_type="uniform", rescale_t=1.0, polynomial_power=None,
                sampling_trace=None, start_t=1.0):
        """Integrate the flow with Euler updates from noise toward an action chunk.

        Args:
            self: FlowModel instance.
            sample_fn: callable receiving (noisy_action, timestep, **model_kwargs), returning a prediction tensor.
            noisy_action: Tensor (B, T, A) initial sampler state; B may include paired CFG rows.
            sample_step: int ODE step count; two_stage uses its fixed schedule.
            model_kwargs: dict | None forwarded unchanged at every model call, default None for {}. Carries
                condition tensors, masks and geometry.
            device: Unused argument, default None; allocation follows noisy_action.device.
            sampler_type: Schedule name: uniform (default), rescale, polynomial or two_stage.
            rescale_t: float time-rescaling factor, default 1; other values require rescale sampling.
            polynomial_power: Positive float polynomial exponent; None unless polynomial sampling is used.
            sampling_trace: Optional list receiving per-step times and CPU NumPy chunks.
            start_t: float | None initial noise level, default 1.0. A value below 1 uses one direct Euler interval
                [start_t, 0]; None uses the normal full schedule.

        Returns:
            Tensor (B, T, A) of final normalized sampler action features on the input device.
        """
        model_kwargs = model_kwargs or {}
        noisy_action = noisy_action.float()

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
            pred = sample_fn(noisy_action, t_batch, **model_kwargs).float()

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
               type_ids=None, patch_ij=None, rtc=None, auxiliary_condition=None,
               cfg_baseline="all_masked", visual_token_mask=None,
               inference_seeds=None, first_frame_offset=None,
               **kwargs):
        """Sample normalized action chunks, optionally using CFG or RTC guidance.

        Args:
            self: FlowModel instance.
            inference_seeds: list[int] of B seeds in [0, 2**63); None uses the
                global RNG. Each explicit seed generates one sample before CFG duplication.
            action_features: Tensor (B, L, C) of condition features; B is sample batch, L condition length and C
                feature width.
            chunk_size: int number T of action rows to generate.
            action_mask: Tensor of action-feature validity, normally (B, T, A), also (B, T, 1) or (B, T) where
                supported by the backbone. A=self.in_channels. Rows with no valid
                features are excluded from action attention, as during training.
            sample_step: int ODE step count; two_stage uses its fixed schedule.
            cfg_scale: float CFG strength, default 1 (disabled); values >1 enable guidance.
            cfg_baseline: "all_masked" (default), "visual_only", or "none" for sampling without CFG.
            sampler_type: Schedule name: uniform (default), rescale, polynomial or two_stage.
            rescale_t: float time-rescaling factor, default 1; other values require rescale sampling.
            polynomial_power: Positive float polynomial exponent; None unless polynomial sampling is used.
            ground_truth_action: array-like | None action chunk (B, T, A) or (T, A), default None. Required when
                start_t<1 to mix clean action with noise.
            start_t: float | None initial noise level, default 1.0 for full noise. A value below 1 enables one-step
                partial-noise sampling; None also uses the full schedule.
            attn_mask: Condition-token validity (B,L), default None; required for attn_mask CFG.
            visual_token_mask: Bool image positions (B,L), required when using visual-only CFG.
            type_ids: Token types (B,L), required by HWT RoPE.
            patch_ij: Patch indices (B,L,2), -1 for non-image tokens; required by HWT RoPE.
            rtc: dict | None, default None for ordinary sampling. RTC requires previous_sampler_action_chunk
                (B,T,A), delay_steps, executed_steps, beta, sigma_d and apply_action_mask; supported only with
                predict_x0, no CFG and no partial-noise start.
            auxiliary_condition: Extra adaLN features (B,C_aux); None unless an auxiliary embedder is configured.
            kwargs: Optional _sample arguments: sampling_trace (list receiving per-step time/chunk records) and
                device (unused). These are used by ordinary sampling; the RTC path has its
                own guided integrator.

        Returns:
            Normalized action Tensor (B,chunk_size,self.in_channels); CFG duplicate rows are removed.

        Use eval mode. Condition K/V are not automatically reused across ODE calls.
        """
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        if cfg_scale > 1 and cfg_baseline == "visual_only" and self.cfg_type != "attn_mask":
            raise ValueError("visual-only CFG requires cfg_type='attn_mask'")
        B = action_features.shape[0]
        if inference_seeds is None:
            noise = torch.randn(B, chunk_size, self.in_channels, device=action_features.device)
        else:
            if len(inference_seeds) != B or any(type(s) is not int or not 0 <= s < 2**63 for s in inference_seeds):
                raise ValueError("inference_seeds must contain one uint63 seed per sample")
            # Explicit request seeds make noise independent of batch order and size.
            # Calls without request seeds use the global RNG.
            noise = torch.stack([
                torch.randn(chunk_size, self.in_channels, device=action_features.device,
                            generator=torch.Generator(device=action_features.device).manual_seed(seed))
                for seed in inference_seeds
            ])
        if start_t is not None and start_t < 1.0:
            assert ground_truth_action is not None
            ground_truth_action = torch.tensor(ground_truth_action, device=action_features.device)
            if ground_truth_action.ndim == 2:
                ground_truth_action = ground_truth_action.unsqueeze(0)
            noise = start_t * noise + (1. - start_t) * ground_truth_action
        using_cfg = cfg_scale > 1.0 and cfg_baseline != "none"
        print(
            "Flow Matching Sampling | using_cfg:", using_cfg,
            "cfg_scale:", cfg_scale,
            "sampler_type:", sampler_type,
            "rescale_t:", rescale_t,
            "polynomial_power:", polynomial_power,
        )
        x_attn_mask = action_mask.bool()
        if x_attn_mask.dim() == 3:
            x_attn_mask = x_attn_mask.any(dim=-1)
        condition_kwargs = dict(x_attn_mask=x_attn_mask, type_ids=type_ids, patch_ij=patch_ij)
        if first_frame_offset is not None:
            first_frame_offset = torch.as_tensor(first_frame_offset)
            if first_frame_offset.shape != (B,) or first_frame_offset.dtype not in (torch.int32, torch.int64):
                raise ValueError("first_frame_offset must be an integer tensor with shape (B,)")
            if first_frame_offset.device.type == "cpu" and (first_frame_offset > 0).any():
                raise ValueError("first_frame_offset must be nonpositive")
            condition_kwargs["first_frame_offset"] = first_frame_offset
        if auxiliary_condition is not None:
            condition_kwargs["auxiliary_condition"] = auxiliary_condition

        # RTC guides the flow sampler with an overlapping action chunk.
        if rtc is not None:
            if using_cfg:
                raise ValueError("RTC requires cfg_scale=1.0")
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
                **condition_kwargs,
            )

        paired_cfg = using_cfg and cfg_baseline != "none"
        if paired_cfg:
            def _dup(t):
                """Duplicate a tensor batch for conditional and unconditional sampling.

                Args:
                    t: Tensor | None with leading batch dimension B; None represents absent optional metadata.

                Returns:
                    Tensor with leading dimension 2*B, or None when t is None.
                """
                return torch.cat([t, t], 0) if t is not None else None
            condition_kwargs = {k: _dup(v) for k, v in condition_kwargs.items()}
            noise = torch.cat([noise, noise], 0)
            if self.cfg_type == "attn_mask":
                assert attn_mask is not None, \
                    "cfg_type='attn_mask' requires upstream to pass a condition attn_mask at sample time"
                z = torch.cat([action_features, action_features], 0)
                cond_mask = attn_mask.bool()
                if cfg_baseline == "visual_only":
                    if visual_token_mask.shape != cond_mask.shape or visual_token_mask.dtype != torch.bool:
                        raise ValueError("visual_token_mask must be bool with the same shape as the condition mask")
                    uncond_mask = cond_mask & visual_token_mask
                    if not uncond_mask.any(dim=1).all():
                        raise ValueError("visual-only CFG requires a valid image token in every sample")
                else:
                    uncond_mask = torch.zeros_like(cond_mask)
                condition_kwargs["auxiliary_drop_mask"] = torch.cat([
                    torch.zeros(B, dtype=torch.bool, device=z.device),
                    torch.ones(B, dtype=torch.bool, device=z.device),
                ])
                full_attn_mask = torch.cat([cond_mask, uncond_mask], 0)
                model_kwargs = dict(z=z, x_mask=action_mask, cfg_scale=cfg_scale,
                                    z_attn_mask=full_attn_mask, **condition_kwargs)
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
                                    z_attn_mask=_dup(attn_mask), **condition_kwargs)
            sample_fn = self.net.forward_with_cfg
        else:
            model_kwargs = dict(z=action_features, x_mask=action_mask, z_attn_mask=attn_mask, **condition_kwargs)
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
        if paired_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
        return samples
