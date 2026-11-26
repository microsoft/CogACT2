# Source: cogact/models/policy_head/flow_policy.py

from ..loss_config import validate_flow_loss_config
import torch
from torch import nn
import numpy as np


SAMPLER_TYPES = ("uniform", "rescale", "polynomial", "two_stage")


def trim_condition_suffix(features, attn_mask, type_ids, patch_ij, patch_hw, visual_token_mask):
    """Remove only a common masked suffix, keeping internal positions intact.

    Interior holes participate in the running text RoPE indices and must stay.
    This never trims action/auxiliary rows or batch-level camera/state tensors.
    A completely masked condition is left intact rather than creating an empty
    sequence. The caller validates the fixed-anchor hwt_rope inference contract.
    """
    if attn_mask is None or attn_mask.ndim != 2 or attn_mask.shape != features.shape[:2]:
        raise ValueError("Condition trimming requires a (B,L) mask matching features")
    metadata = (attn_mask, type_ids, patch_ij, patch_hw, visual_token_mask)
    if any(v is not None and v.shape[:2] != features.shape[:2] for v in metadata):
        raise ValueError("Condition metadata must match features before trimming")
    columns = torch.where(attn_mask.bool().any(dim=0))[0]
    end = int(columns[-1].item()) + 1 if columns.numel() else features.shape[1]
    return (features[:, :end], *(v[:, :end] if v is not None else None for v in metadata))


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
    """Load and validate random-chunk training settings from saved checkpoints."""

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
                rotation_type='6d',
                action_repeat_factor=1, cfg_visual_only_ratio: float = 0.0):
        """Build the inference action head from its saved flow-matching configuration.

        Args:
            net: DiT action backbone.
            in_channels: Action feature width A.
            future_action_window_size: Future rows; total action length is this value plus one.
            loss_config: Saved training loss settings to validate when loading the head.
            past_action_window_size: Past action context length, default 0.
            sigma_min: Stored minimum noise scale, default 1e-5.
            time_sample_method: Training time distribution: uniform, beta or logit.
            predict_x0: Predict clean actions instead of velocity, default False.
            predict_x0_v: Predict clean actions divided by t, default False.
            sample_mean: Mean of logit-normal time sampling, default 0.
            beta_alpha: Positive beta distribution alpha, default 1.
            beta_beta: Positive beta distribution beta, default 1.5.
            random_chunk: Optional random action-length sampler configuration.
            cfg_type: Condition dropout mechanism: learnable_token or attn_mask.
            class_dropout_prob: Total per-sample CFG probability, default 0.1.
            rotation_type: Wrist rotation representation in the checkpoint, default 6d.
            action_repeat_factor: Saved training setting. DiT requires 1.
            cfg_visual_only_ratio: Fraction of CFG rows retaining images, default 0.

        Returns:
            None.
        """
        super().__init__()
        if type(action_repeat_factor) is not int or action_repeat_factor != 1:
            raise ValueError("DiT requires action_repeat_factor=1")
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

        self.random_chunk = RandomChunkSampler.from_config(
            random_chunk,
            max_len=future_action_window_size + 1,
        )

        self.net = net
        self.trim_condition_padding = False
        self.sigma_min = sigma_min

        validate_flow_loss_config(
            loss_config, rotation_type=rotation_type, predict_x0=predict_x0, predict_x0_v=predict_x0_v,
        )

    def enable_condition_trimming(self):
        """Trim the shared masked suffix when sampling with the audited HWT RoPE layout."""
        from .diffusion.models import DiT

        if (
            not isinstance(self.net, DiT) or self.training or self.net.training or self.cfg_type != "attn_mask"
            or self.net.pe_type != "hwt_rope" or self.net.pe_scope != "none"
            or self.net.attn_backend != "sdpa"
        ):
            raise ValueError("Condition trimming requires eval-mode DiT, hwt_rope and SDPA with condition masks")
        self.trim_condition_padding = True

    def loss(self, x, z, x_mask, return_all_hidden_states=False, global_step=None, attn_mask=None,
             intrinsic=None, cam2world=None, image_grid_patch=None, type_ids=None,
             patch_ij=None, patch_hw=None, view_calib_valid=None,
             current_state=None, current_state_mask=None, auxiliary_condition=None, visual_token_mask=None):
        raise NotImplementedError(
            'Use cogact/models/policy_head/flow_policy.py in the CogACT training repo to compute this loss'
        )

    @torch.no_grad()
    def _sample(self, sample_fn, noisy_action, sample_step, model_kwargs=None, device=None,
                sampler_type="uniform", rescale_t=1.0, polynomial_power=None,
                sampling_trace=None, start_t=1.0):
        """Integrate the flow with Euler updates from noise toward an action chunk.

        Args:
            self: FlowModel instance.
            sample_fn: callable receiving (noisy_action, timestep, **model_kwargs), returning prediction or
                (prediction, hidden_states).
            noisy_action: Tensor (B, T, A) initial sampler state; B may include paired CFG rows.
            sample_step: int ODE step count; two_stage uses its fixed schedule.
            model_kwargs: dict | None forwarded unchanged at every model call, default None for {}. Carries
                condition tensors, masks and geometry.
            device: Unused compatibility argument, default None; allocation follows noisy_action.device.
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
            out = sample_fn(noisy_action, t_batch, **model_kwargs)
            pred = (out[0] if isinstance(out, tuple) else out).float()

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
               patch_ij=None, patch_hw=None, view_calib_valid=None, rtc=None, auxiliary_condition=None,
               cfg_baseline="all_masked", visual_token_mask=None, inference_seeds=None, first_frame_offset=None,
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
            cfg_baseline: "all_masked" (default) or "visual_only". Use "none" to disable guidance.
            sampler_type: Schedule name: uniform (default), rescale, polynomial or two_stage.
            rescale_t: float time-rescaling factor, default 1; other values require rescale sampling.
            polynomial_power: Positive float polynomial exponent; None unless polynomial sampling is used.
            ground_truth_action: array-like | None action chunk (B, T, A) or (T, A), default None. Required when
                start_t<1 to mix clean action with noise.
            start_t: float | None initial noise level, default 1.0 for full noise. A value below 1 enables one-step
                partial-noise sampling; None also uses the full schedule.
            attn_mask: Condition-token validity (B,L), default None; required for attn_mask CFG.
            visual_token_mask: Bool image positions (B,L), required when using visual-only CFG.
            intrinsic: Normalized camera intrinsics (B,V,3,3); None unless required by geometric PE.
            cam2world: Camera-to-reference transforms (B,V,4,4); None unless required by geometric PE.
            image_grid_patch: Patch-grid sizes (B,V,2), default None; used by PRoPE.
            type_ids: Token types (B,L), default None; required by type-aware PE.
            patch_ij: Patch indices (B,L,2), -1 for non-image tokens; default None.
            patch_hw: Patch-grid sizes (B,L,2), default None; required by RayPE.
            view_calib_valid: Bool calibration mask (B,V); None means no explicit view exclusion.
            rtc: dict | None, default None for ordinary sampling. RTC requires previous_sampler_action_chunk
                (B,T,A), delay_steps, executed_steps, beta, sigma_d and apply_action_mask; supported only with
                predict_x0, no CFG and no partial-noise start.
            auxiliary_condition: Extra adaLN features (B,C_aux); None unless an auxiliary embedder is configured.
            kwargs: Optional _sample arguments: sampling_trace (list receiving per-step time/chunk records) and
                device (compatibility argument, unused). These are used by ordinary sampling; the RTC path has its
                own guided integrator.

        Returns:
            Normalized action Tensor (B,chunk_size,self.in_channels); CFG duplicate rows are removed.

        Use eval mode.
        """
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        if cfg_scale > 1 and cfg_baseline == "visual_only" and self.cfg_type != "attn_mask":
            raise ValueError("visual-only CFG requires cfg_type='attn_mask'")
        if self.trim_condition_padding:
            if self.training:
                raise RuntimeError("Condition trimming is inference-only")
            action_features, attn_mask, type_ids, patch_ij, patch_hw, visual_token_mask = trim_condition_suffix(
                action_features, attn_mask, type_ids, patch_ij, patch_hw, visual_token_mask,
            )
        B = action_features.shape[0]
        if inference_seeds is None:
            noise = torch.randn(B, chunk_size, self.in_channels, device=action_features.device)
        else:
            if len(inference_seeds) != B or any(type(s) is not int or not 0 <= s < 2**63 for s in inference_seeds):
                raise ValueError("inference_seeds must contain one uint63 seed per sample")
            # Each request owns its noise, independent of batch order/size and
            # other episodes. Legacy callers retain the global RNG above.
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
        prope_kwargs = dict(x_attn_mask=x_attn_mask, intrinsic=intrinsic, cam2world=cam2world,
                            image_grid_patch=image_grid_patch, type_ids=type_ids,
                            patch_ij=patch_ij, patch_hw=patch_hw,
                            view_calib_valid=view_calib_valid)
        if first_frame_offset is not None:
            prope_kwargs["first_frame_offset"] = first_frame_offset
        if auxiliary_condition is not None:
            prope_kwargs["auxiliary_condition"] = auxiliary_condition

        # RTC changes only the Flow sampling step.
        if rtc is not None:
            if using_cfg:
                raise ValueError("RTC currently requires cfg_scale=1.0")
            if start_t is not None and start_t < 1.0:
                raise ValueError("RTC does not support partial-noise sampling")
            from .rtc import guided_sample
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
                """Duplicate a tensor batch for conditional and unconditional sampling.

                Args:
                    t: Tensor | None with leading batch dimension B; None represents absent optional metadata.

                Returns:
                    Tensor with leading dimension 2*B, or None when t is None.
                """
                return torch.cat([t, t], 0) if t is not None else None
            prope_kwargs = {k: _dup(v) for k, v in prope_kwargs.items()}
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
                prope_kwargs["auxiliary_drop_mask"] = torch.cat([
                    torch.zeros(B, dtype=torch.bool, device=z.device),
                    torch.ones(B, dtype=torch.bool, device=z.device),
                ])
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
