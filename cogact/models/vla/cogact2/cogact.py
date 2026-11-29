import copy
import numpy as np
from typing import Optional, Tuple, List
import torch
from torch import nn
from torch.utils._pytree import tree_leaves
from PIL import Image
from omegaconf import OmegaConf

from cogact.overwatch import initialize_overwatch
overwatch = initialize_overwatch(__name__)

from cogact.datasets.utils.action_state_transform import get_rotation_feature_key_name
from cogact.models.layers.projector import MLPProjector
from cogact.models.vla.base_vla import BaseVLA
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature

from cogact.models import vl_encoder
from cogact.models.vl_encoder.feature_types import FeatureType, IMAGE_FEATURE_TYPES, validate_first_frame_views
from cogact.utils.tensor_utils import concat_features
from cogact.models.vla.loss_utils import update_loss


def _expand_and_flatten(tensor, num_repeats):
    """Repeat tensor along a new leading dim and flatten back into batch dim.

    Returns ``None`` unchanged so callers can plumb optional tensors uniformly.
    """
    if tensor is None:
        return None
    repeated = tensor.unsqueeze(0)
    expanded = repeated.expand(num_repeats, -1, *repeated.shape[2:])
    return expanded.flatten(0, 1)


def _fill_ids(x, value, feat_dim=None):
    """Build a Long tensor matching x's leading dims filled with ``value``.

    ``feat_dim=None`` returns shape ``x.shape[:2]`` (per-token scalar id).
    ``feat_dim=k`` returns shape ``(*x.shape[:2], k)`` (per-token vector id).
    """
    shape = x.shape[:2] if feat_dim is None else (*x.shape[:2], feat_dim)
    return torch.full(shape, value, dtype=torch.long, device=x.device)


class CogACT2(BaseVLA):
    def __init__(
        self,
        configs,
        **kwargs,
    ):
        """Build the VLM and action head with configured conditioning.

        Args:
            self: CogACT2 instance.
            configs: Model configuration mapping for encoders and action head.
                Auxiliary adaLN includes FOV only when extra_encoders.fov.enabled is true.
            **kwargs: Additional model options stored by BaseVLA in self.kwargs.

        Returns:
            None.
        """
        configs = (
            OmegaConf.to_container(configs, resolve=True)
            if OmegaConf.is_config(configs)
            else copy.deepcopy(dict(configs))
        )
        super().__init__(
            configs,
            **kwargs,
        )
        self.future_action_window_size = configs["action_chunk_size"] - 1

        self.vl_encoder_names = list(configs["vl_encoders"])
        self.backbone_list = nn.ModuleList()
        self.processor_list = []
        for vl_encoder_config in self.vl_encoder_names:
            vl_encoder_class = getattr(vl_encoder, vl_encoder_config["name"])
            vl_encoder_instance = vl_encoder_class(
                configs=configs,
                model_name_or_path=vl_encoder_config["model_name_or_path"],
                use_system_prompt=vl_encoder_config.get("use_system_prompt", False),
            )
            self.backbone_list.append(vl_encoder_instance)
            self.processor_list.append(vl_encoder_instance.processor)
            
        self.state_mask_prob = configs["state_encoder"].get("state_mask_prob", 0.0)
        if not 0 <= self.state_mask_prob <= 1:
            raise ValueError("state_encoder.state_mask_prob must be in [0, 1]")
        self.state_fov_injection = configs["act_head"].get("state_fov_injection", "none")
        assert self.state_fov_injection in ("none", "adaln"), \
            "act_head.state_fov_injection must be 'none' or 'adaln'"
        self.auxiliary_condition_dim = None
        self.use_fov_in_adaln = False
        if self.state_fov_injection == "adaln":
            fov_cfg = configs.get("extra_encoders", {}).get("fov", {})
            self.use_fov_in_adaln = fov_cfg.get("enabled", False)
            self.auxiliary_condition_dim = 2 * StateFeature.ALL_FEATURES[1]
            if self.use_fov_in_adaln:
                self.auxiliary_condition_dim += fov_cfg["dim"] * fov_cfg["num_tokens"]
        
        self.action_feature_length = self.configs["act_head"]["action_feature_length"]
        self.pe_config = self.configs["act_head"]["position_embedding"]

        act_head_action_feature_length = self._compute_act_head_feature_length()
        self.act_head = self._init_head(future_action_window_size=self.future_action_window_size, action_feature_length=act_head_action_feature_length)
        
        self.state_dim = 2 * StateFeature.ALL_FEATURES[1]
        self.state_encoder = self._init_state_encoder(
            state_dim=self.state_dim,
            hidden_size=self.hidden_size,
        )
        
        # --- Extra encoders for dynamic numeric features ---
        self.extra_encoders = nn.ModuleDict()
        self.extra_encoder_configs = {}
        extra_encoder_cfgs = configs.get("extra_encoders", {})
        if extra_encoder_cfgs:
            for name, cfg in extra_encoder_cfgs.items():
                if not cfg.get("enabled", False):
                    continue
                dim = cfg["dim"]
                input_dim = dim * 2 if cfg.get("concat_mask", False) else dim
                encoder = self._init_state_encoder(input_dim, self.hidden_size)
                self.extra_encoders[name] = encoder
                self.extra_encoder_configs[name] = dict(cfg)
                print(f"Extra encoder '{name}': dim={dim}, input_dim={input_dim}, "
                      f"concat_mask={cfg.get('concat_mask', False)}, "
                      f"num_tokens={cfg.get('num_tokens', 1)}")
        print(f"Extra encoders: {list(self.extra_encoders.keys())}")

        self.repeated_diffusion_steps = configs.get("repeated_diffusion_steps", 4)

    @property
    def model(self):
        return self.backbone_list[0].model
    
    @property
    def processor(self):
        return self.processor_list[0]   
        
    @property
    def language_model(self):
        return self.backbone_list[0].language_model
    
    @property
    def vision_tower(self):
        return self.backbone_list[0].vision_tower
    
    @property
    def word_embedding(self):
        return self.backbone_list[0].word_embedding
    
    @property
    def hidden_size(self):
        return self.backbone_list[0].hidden_size
    
    @property
    def pad_id(self):
        return self.backbone_list[0].pad_id
    
    def get_fsdp_wrap_policy(self):
        """Select DiT, projector and VLM classes for FSDP wrapping.

        Returns:
            Set of module classes to wrap.
        """
        from cogact.models.policy_head.diffusion.models import DiTBlock
        results = set([DiTBlock, MLPProjector])
        for backbone in self.backbone_list:
            results = results.union(backbone.get_fsdp_wrap_policy())
        return results
    
    def get_grad_checkpointing_policy(self, targets=None):
        """Select module classes for activation checkpointing.

        Args:
            targets: Optional vision/language/action_head Boolean mapping;
                omitted groups enable checkpointing.
        Returns:
            Set of DiT and VLM module classes to checkpoint.
        """
        from cogact.models.policy_head.diffusion.models import DiTBlock
        targets = targets or {}
        results = set()
        if targets.get("action_head", True):
            results.add(DiTBlock)
        # Activation checkpointing covers DiT/VLM blocks; state/extra MLPs are excluded.
        for backbone in self.backbone_list:
            sub = backbone.get_grad_checkpointing_policy(targets)
            if sub:
                results = results.union(sub)
        return results
        
    def batch_tokenize_text_image(self, lang_list: List[str], img_list: List[List[Image.Image]],
                                  img_types_list: Optional[List[List["FeatureType"]]] = None):
        return self.backbone_list[0].batch_tokenize_text_image(
            lang_list, img_list, img_types_list=img_types_list
        )
    
    def _init_state_encoder(self, state_dim, hidden_size):
        mlp = MLPProjector(state_dim, hidden_size)
        nn.init.normal_(mlp.projector[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[0].bias, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].bias, mean=0.0, std=0.02)
        return mlp

    def _encode_extras(self, **kwargs) -> List[dict]:
        """Encode enabled extra features for action-head conditioning.

        Args:
            **kwargs: Feature tensors (B, D) or (B, L, D), paired masks for
                concat_mask encoders, optional per-sample validity and drop_state.
        Returns:
            List of embed (B, L, H), token_mask (B, L), and type_ids (B, L)
            dictionaries. Extras use type -1 and receive ordinary non-image HWT
            positions when assembled into the condition sequence.
        """
        extras: List[dict] = []
        for name, encoder in self.extra_encoders.items():
            cfg = self.extra_encoder_configs[name]
            if name not in kwargs or kwargs[name] is None:
                raise ValueError(f"Extra encoder '{name}' is enabled but data key '{name}' is not provided in kwargs")
            x = kwargs[name]
            mask_in = kwargs.get(name + "_mask")
            if cfg.get("concat_mask", False):
                assert mask_in is not None, \
                    f"Extra encoder '{name}' requires mask key '{name}_mask' but it was not provided"
                if x.ndim != mask_in.ndim:
                    assert x.shape == mask_in.shape, \
                        f"Extra encoder '{name}': x shape {tuple(x.shape)} != mask shape {tuple(mask_in.shape)}"
                if name == "history_state":
                    if kwargs.get("drop_state") is not None:
                        mask_in = mask_in.masked_fill(kwargs["drop_state"].bool().reshape(-1, 1, 1), False)
                    x = x * mask_in
                x = torch.cat([x, mask_in.to(x.dtype)], dim=-1)
            embed = encoder(x)
            if embed.ndim == 2:
                embed = embed.unsqueeze(1)
            B, L, _ = embed.shape

            if mask_in is not None and mask_in.ndim == 3:
                token_mask = mask_in.to(torch.bool).any(dim=-1)
            else:
                token_mask = torch.ones(B, L, dtype=torch.bool, device=embed.device)

            # Dataset-side random dropping supplies a per-sample validity flag.
            # Keep the encoded value for shape stability, but remove invalid
            # tokens from the action-head attention stream.
            valid = kwargs.get(name + "_valid")
            if valid is not None:
                valid = valid.to(device=embed.device, dtype=torch.bool)
                if valid.ndim == 1:
                    valid = valid.unsqueeze(1)
                token_mask = token_mask & valid

            type_ids = torch.full((B, L), -1, dtype=torch.long, device=embed.device)

            extras.append({
                "embed": embed,
                "token_mask": token_mask,
                "type_ids": type_ids,
            })
        return extras

    def _slice_and_pad_cond_stream(self, last_hidden, attention_mask, action_feature_length,
                                   type_ids, patch_ij):
        """Take the first ``action_feature_length`` valid tokens; right-pad to length.

        Padded positions get zero features and ``-1`` sentinels
        (type_ids / patch_ij).
        """
        assert last_hidden.ndim == 3, f"last_hidden shape {last_hidden.shape} is not [B, T, D]"
        expanded_attention_mask = attention_mask.unsqueeze(-1).expand(-1, -1, last_hidden.size(-1))
        action_features = last_hidden * expanded_attention_mask
        action_features = action_features[:, :action_feature_length, :]
        attention_mask = attention_mask[:, :action_feature_length]
        action_type_ids = type_ids[:, :action_feature_length]
        action_patch_ij = patch_ij[:, :action_feature_length]
        if action_features.shape[1] < action_feature_length:
            pad = action_feature_length - action_features.shape[1]
            B = action_features.shape[0]
            device = action_features.device
            action_features = torch.cat(
                [action_features, torch.zeros(B, pad, action_features.shape[2],
                                              dtype=action_features.dtype, device=device)],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask, torch.zeros(B, pad, dtype=torch.bool, device=device)], dim=1,
            )
            action_type_ids = torch.cat(
                [action_type_ids, torch.full((B, pad), -1, dtype=torch.long, device=device)], dim=1,
            )
            action_patch_ij = torch.cat(
                [action_patch_ij, torch.full((B, pad, 2), -1, dtype=torch.long, device=device)], dim=1,
            )
        return action_features, attention_mask, action_type_ids, action_patch_ij

    def _build_act_head_inputs(
        self,
        hidden: torch.Tensor,
        hidden_mask: torch.Tensor,
        vlm_out: dict,
        type_ids_after: torch.LongTensor,
        state_embeds: torch.Tensor,
        act_head_extras: list,
        drop_state: Optional[torch.Tensor] = None,
        current_state=None, current_state_mask=None, fov=None,
    ):
        """Assemble aligned condition features, visibility, types and patch positions.

        Args:
            hidden: VLM features (B, L, D).
            hidden_mask: Valid VLM positions (B, L).
            vlm_out: Encoder outputs, including patch_ij metadata.
            type_ids_after: VLM token types (B, L).
            state_embeds: Encoded state (B, D) or (B, 1, D).
            act_head_extras: Extra token dictionaries with embed, token_mask and type_ids.
            drop_state: Optional bool state dropout (B,).
            current_state: Raw state (B, S), required for auxiliary adaLN.
            current_state_mask: State validity (B, S), required for auxiliary adaLN.
            fov: Optional FOV tensor (B, V, 2), where V is the view count.
                Required for auxiliary adaLN only when the FOV encoder is enabled.

        Returns:
            Features (B, N, D), visibility (B, N), types (B, N), and
            action-head kwargs containing patch positions, types, visual_token_mask (B,N)
            and auxiliary features. The visual mask marks token identity; visibility is applied by FlowModel.
        """
        action_features, action_attention_mask, action_llm_type_ids, action_patch_ij = self._slice_and_pad_cond_stream(
            hidden, hidden_mask, self.action_feature_length,
            type_ids_after, vlm_out["patch_ij"],
        )

        action_feature_list = [(action_features, action_attention_mask)]
        action_type_id_list = [action_llm_type_ids]
        action_patch_ij_list = [action_patch_ij]
        for extra in act_head_extras:
            action_feature_list.insert(0, (extra["embed"], extra["token_mask"]))
            action_type_id_list.insert(0, extra["type_ids"])
            action_patch_ij_list.insert(0, _fill_ids(extra["embed"], -1, 2))
        state_embed_3d = state_embeds.unsqueeze(1) if state_embeds.ndim == 2 else state_embeds
        if drop_state is not None:
            state_token_mask = (~drop_state.to(torch.bool)).unsqueeze(1).to(state_embeds.device)
        else:
            state_token_mask = 1
        action_feature_list.insert(0, (state_embeds, state_token_mask))
        action_type_id_list.insert(0, _fill_ids(state_embed_3d, int(FeatureType.NUMERIC_STATE)))
        action_patch_ij_list.insert(0, _fill_ids(state_embed_3d, -1, 2))
        action_features, action_attention_mask = concat_features(action_feature_list, move_to_left=False)
        act_head_type_ids = torch.cat(action_type_id_list, dim=1)
        act_head_patch_ij = torch.cat(action_patch_ij_list, dim=1)
        image_ids = act_head_type_ids.new_tensor([int(kind) for kind in IMAGE_FEATURE_TYPES])
        condition_kwargs = dict(
            type_ids=act_head_type_ids,
            patch_ij=act_head_patch_ij,
            visual_token_mask=torch.isin(act_head_type_ids, image_ids),
        )
        if self.state_fov_injection == "adaln":
            state, state_mask = (
                torch.as_tensor(value, device=action_features.device, dtype=action_features.dtype).reshape(action_features.shape[0], -1)
                for value in (current_state, current_state_mask)
            )
            if drop_state is not None:
                state_mask = state_mask.masked_fill(drop_state.bool().reshape(-1, 1), 0)
            auxiliary_parts = [state * state_mask, state_mask]
            if self.use_fov_in_adaln:
                fov = torch.as_tensor(fov, device=action_features.device, dtype=action_features.dtype).reshape(action_features.shape[0], -1)
                auxiliary_parts.append(fov)
            auxiliary = torch.cat(auxiliary_parts, dim=-1)
            assert auxiliary.shape[1] == self.auxiliary_condition_dim, "State/mask/FOV dimensions do not match config"
            condition_kwargs["auxiliary_condition"] = auxiliary
        return action_features, action_attention_mask, act_head_type_ids, condition_kwargs

    def _forward_action_module(
        self,
        act_head,
        action_features: torch.Tensor,
        action_attention_mask: torch.Tensor,
        action_labels: Tuple[torch.Tensor, torch.Tensor] = None,
        action_masks: Optional[torch.BoolTensor] = None,
        mode: str = "train",
        global_step=None,
        type_ids: Optional[torch.Tensor] = None,
        patch_ij: Optional[torch.Tensor] = None,
        current_state: Optional[torch.Tensor] = None,
        current_state_mask: Optional[torch.Tensor] = None,
        auxiliary_condition: Optional[torch.Tensor] = None,
        visual_token_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        actions_repeated = _expand_and_flatten(action_labels, self.repeated_diffusion_steps)
        action_masks_repeated = _expand_and_flatten(action_masks, self.repeated_diffusion_steps)
        action_features_repeated = _expand_and_flatten(action_features, self.repeated_diffusion_steps)

        if self.use_attn_mask:
            assert action_attention_mask is not None, "action_attention_mask must be provided when use_attn_mask is True"
            action_attention_mask_repeated = _expand_and_flatten(action_attention_mask, self.repeated_diffusion_steps)

        condition_kwargs = dict(
            type_ids=_expand_and_flatten(type_ids, self.repeated_diffusion_steps),
            patch_ij=_expand_and_flatten(patch_ij, self.repeated_diffusion_steps),
        )
        if auxiliary_condition is not None:
            condition_kwargs["auxiliary_condition"] = _expand_and_flatten(auxiliary_condition, self.repeated_diffusion_steps)

        action_loss = act_head.loss(
            actions_repeated, action_features_repeated, action_masks_repeated,
            global_step=global_step,
            attn_mask=action_attention_mask_repeated if self.use_attn_mask else None,
            visual_token_mask=_expand_and_flatten(visual_token_mask, self.repeated_diffusion_steps),
            current_state=_expand_and_flatten(current_state, self.repeated_diffusion_steps),
            current_state_mask=_expand_and_flatten(current_state_mask, self.repeated_diffusion_steps),
            **condition_kwargs,
        )

        return action_loss
    
    def _forward_vlm(self, *args, **kwargs):
        # FSDP may expose frozen backbone weights as grad-enabled views when
        # the root flat parameter also owns trainable action-side parameters.
        # Avoid saving frozen VLM activations unless an input needs gradients.
        if self._vlm_frozen and not any(
            isinstance(value, torch.Tensor) and value.requires_grad
            for value in tree_leaves((args, kwargs))
        ):
            with torch.no_grad():
                return self.backbone_list[0]._forward_vlm(*args, **kwargs)
        return self.backbone_list[0]._forward_vlm(*args, **kwargs)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        action_labels: Tuple[torch.Tensor, torch.Tensor] = None,
        action_masks: Optional[torch.BoolTensor] = None,
        current_state_mask: Optional[torch.BoolTensor] = None,
        current_state: Optional[torch.FloatTensor] = None,
        type_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        mode="train",
        global_step=None,
        **kwargs,
    ):
        """Compute training losses with optional per-sample state-conditioning dropout.

        Args:
            pixel_values: Backbone-specific image tensor, batch-aligned with input_ids.
            input_ids: Integer text token IDs (B,L).
            labels: Optional text targets (B,L); default None.
            attention_mask: Optional text visibility (B,L); default None.
            position_ids: Optional backbone position IDs; default None.
            action_labels: Optional action targets (B,T,A); default None.
            action_masks: Optional bool action validity (B,T,A); default None.
            current_state_mask: Optional bool state validity (B,S); required for state conditioning.
            current_state: Optional state tensor (B,S); original values remain available to loss.
            type_ids: Token type IDs (B,L), required by HWT RoPE.
            use_cache: Unused bool flag, default False; VLM caching is disabled.
            mode: Loss mode string, default 'train'; other modes are unsupported.
            global_step: Optional integer training step passed to the action loss.
            **kwargs: Explicit drop_state (B,), extra encoder inputs such as fov, and
                backbone-specific image/token metadata forwarded to the VLM.
        Returns:
            Dict of action losses and total action loss.
            Random dropout affects conditioning only while self.training is True;
            state and validity passed to the loss are unchanged.
        """
        loss = {}
        B = input_ids.shape[0]

        conditioning_state_mask = current_state_mask
        if self.training and self.state_mask_prob > 0:
            drop_state = torch.rand(B, device=current_state_mask.device) < self.state_mask_prob
            conditioning_state_mask = current_state_mask.masked_fill(drop_state[:, None], 0)
            if "history_state_mask" in kwargs:
                kwargs["history_state_mask"] = kwargs["history_state_mask"].masked_fill(
                    drop_state[:, None, None], False,
                )

        state_embeds = self.state_encoder(torch.cat([
            current_state * conditioning_state_mask,
            conditioning_state_mask.to(current_state.dtype),
        ], dim=1))

        act_head_extras = self._encode_extras(**kwargs)

        assert type_ids is not None, "HWT RoPE requires 'type_ids'"

        vlm_out = self._forward_vlm(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            type_ids=type_ids,
            **kwargs,
        )
        inputs_masks = vlm_out["attention_mask"]
        type_ids_after = vlm_out["type_ids"]
        outputs = vlm_out["outputs"]
        attention_mask = inputs_masks

        output_hs = outputs.hidden_states[-1]

        action_features, action_attention_mask, act_head_type_ids, condition_kwargs = self._build_act_head_inputs(
            hidden=output_hs,
            hidden_mask=inputs_masks,
            vlm_out=vlm_out,
            type_ids_after=type_ids_after,
            state_embeds=state_embeds,
            act_head_extras=act_head_extras,
            drop_state=kwargs.get("drop_state", None),
            current_state=current_state, current_state_mask=conditioning_state_mask, fov=kwargs.get("fov"),
        )
        action_loss = self._forward_action_module(
            act_head=self.act_head,
            action_features=action_features,
            action_attention_mask=action_attention_mask,
            action_labels=action_labels,
            action_masks=action_masks,
            global_step=global_step,
            current_state=current_state,
            current_state_mask=current_state_mask,
            **condition_kwargs,
        )

        if mode == "train":
            update_loss(loss, action_loss, "act")
            loss['loss'] = loss['loss_act']
        else:
            raise NotImplementedError("Inference mode not supported")

        return loss

    def _compute_act_head_feature_length(self):
        """Count VLM and enabled extra-encoder conditioning tokens.

        Returns:
            Integer condition length; the state token is concatenated separately.
        """
        length = self.action_feature_length
        extra_encoder_cfgs = self.configs.get("extra_encoders", {})
        if extra_encoder_cfgs:
            for name, cfg in extra_encoder_cfgs.items():
                if not cfg.get("enabled", False):
                    continue
                length += cfg.get("num_tokens", 1)
        return length

    def _init_head(self, future_action_window_size, action_feature_length):
        """Build the action head and its loss calculator.

        Args:
            future_action_window_size: Number of future action steps.
            action_feature_length: Number of VLM and extra conditioning tokens.
        Returns:
            FlowModel configured for the action feature layout and conditioning.
        """
        act_head_type = self.configs["act_head"]["type"]
        self.act_head_type = act_head_type
        self.use_attn_mask = self.configs["act_head"].get("use_attn_mask", True)
        self.cfg_type = self.configs["act_head"].get("cfg_type", "learnable_token")
        if self.cfg_type == "attn_mask":
            assert self.use_attn_mask, \
                "act_head.cfg_type='attn_mask' requires act_head.use_attn_mask=True"
        if act_head_type == "flow_matching":
            from cogact.models.policy_head.flow_policy import FlowModel
            from cogact.models.policy_head.build import build_net

            act_head_configs = copy.deepcopy(self.configs["act_head"]["flow_matching_config"])
            in_channels = ActionFeature.ALL_FEATURES[1]

            net_config = act_head_configs.pop("net")

            # Loss config: nested dict passed through to FlowModel as-is.
            loss_config = act_head_configs.pop("loss_config")

            class_dropout_prob = act_head_configs.pop("class_dropout_prob", 0.1)

            net = build_net(
                net_config,
                token_size=self.hidden_size,
                action_dim=in_channels,
                future_action_window_size=future_action_window_size,
                cfg_type=self.cfg_type,
                class_dropout_prob=class_dropout_prob,
                learn_sigma=False,
                action_feature_length=action_feature_length,
                pe_config=self.pe_config,
                auxiliary_condition_dim=self.auxiliary_condition_dim,
            )

            action_head = FlowModel(
                net=net,
                in_channels=in_channels,
                future_action_window_size=future_action_window_size,
                rotation_type=self.configs["rotation_type"],
                cfg_type=self.cfg_type,
                class_dropout_prob=class_dropout_prob,
                loss_config=loss_config,
                **act_head_configs,
            )
        else:
            raise ValueError(f"Unsupported act_head type: {act_head_type}")
        return action_head
    
    def image_preprocess(self, image: np.ndarray, size: Tuple[int, int] = (224, 224)) -> Image:
        image = Image.fromarray(image)
        image = image.resize(size, Image.LANCZOS)
        return image

    @staticmethod
    def _default_image_types(num_images: int) -> List["FeatureType"]:
        """Count-based defaults for clients that didn't pass image_types.

        Convention: 1 image → HEAD; 2 images → HEAD + RIGHT (gripper); 3
        images → HEAD + LEFT + RIGHT. Any other count is rejected — the
        caller must pass image_types explicitly so that HWT RoPE has a
        well-defined view layout.
        """
        if num_images == 1:
            return [FeatureType.IMAGE_HEAD]
        if num_images == 2:
            return [FeatureType.IMAGE_HEAD, FeatureType.IMAGE_RIGHT]
        if num_images == 3:
            return [FeatureType.IMAGE_HEAD, FeatureType.IMAGE_LEFT, FeatureType.IMAGE_RIGHT]
        raise ValueError(
            f"Cannot infer default image_types for num_images={num_images}. "
            "Only 1 (HEAD), 2 (HEAD+RIGHT), and 3 (HEAD+LEFT+RIGHT) are supported "
            "as defaults; pass image_types explicitly for other counts."
        )

    def preprocess_ndarray_image(self, image: np.ndarray, size: Tuple[int, int] = (224, 224)):
        ndim = image.ndim
        if ndim == 3:  # 单张图片
            return [[self.image_preprocess(image)]]
        elif ndim == 4:  # 多张图片
            return [[self.image_preprocess(im) for im in image]]
        elif ndim == 5:  # 多组多张图片
            return [[self.image_preprocess(im) for im in batch] for batch in image]
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

    def get_state_embedding(self, current_state, current_state_mask, model_dtype, device):
        """Encode inference state values concatenated with their validity mask.

        Args:
            current_state: Tensor or NumPy state array (B, S).
            current_state_mask: Tensor or NumPy validity array (B, S).
            model_dtype: Dtype used to convert NumPy state values.
            device: Destination device for state and mask tensors.
        Returns:
            Encoded state tensor (B, hidden_size).
        """
        if isinstance(current_state, np.ndarray):
            current_state = torch.tensor(current_state, dtype=model_dtype)
        if isinstance(current_state_mask, np.ndarray):
            current_state_mask = torch.tensor(current_state_mask, dtype=torch.bool)
        current_state = current_state.to(device)
        current_state_mask = current_state_mask.to(device)
        
        state_embeds = self.state_encoder(torch.cat([current_state, current_state_mask.to(current_state.dtype)], dim=1))
        return state_embeds
    
    def get_mask_from_action_space(self, action_space, batch_size, include_progress=True, include_gripper=True, rotation_rep="euler", has_left=True, has_right=True, action_feature_cls=None, joint_dof=7):
        """
        Get action mask based on action space and rotation representation.

        Args:
            action_space: Type of action space ("camera", "robot", "joint", "camera_joint", "robot_joint"),
                          or "+" joined string for multi-type (e.g. "robot+camera").
            self: Model instance.
            batch_size: Batch size for expanding the mask
            include_progress: Whether to include progress token
            include_gripper: Whether to include gripper actions
            rotation_rep: Rotation representation ("euler", "quat", "6d"), or "+"
                          joined string for multi-type (e.g. "6d+euler").
            has_left: Whether to include left-arm features.
            has_right: Whether to include right-arm features.
            action_feature_cls: Feature layout class; None uses ActionFeature.
            joint_dof: Joint count per arm, 6 or 7; default 7.

        Returns:
            Boolean tensor (batch_size, feature_dim) and selected feature names.
            A trailing +joint includes joint features alongside the pose output.
        """
        # Parse multi-type rotation rep
        rot_type_list = rotation_rep.split("+")

        # Type 0 rotation key selects the base left/right arm slots.
        key_name = get_rotation_feature_key_name(rot_type_list[0])
        left_rot_key = f"ROBOT_LEFT_ROT_{key_name}"
        right_rot_key = f"ROBOT_RIGHT_ROT_{key_name}"

        # Build action dimension names based on action space (use first element for multi-type)
        base_action_space = action_space.split("+")[0]
        if joint_dof not in (6, 7):
            raise ValueError(f"joint_dof must be 6 or 7, got {joint_dof}")
        joint_key_suffix = "_6DOF" if joint_dof == 6 else ""
        left_joint_key = f"ROBOT_LEFT_JOINTS{joint_key_suffix}"
        right_joint_key = f"ROBOT_RIGHT_JOINTS{joint_key_suffix}"
        if base_action_space == "camera" or base_action_space == "robot":
            action_dim_names = ["ROBOT_LEFT_TRANS", left_rot_key, "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_TRANS", right_rot_key, "ROBOT_RIGHT_GRIPPER", "PROGRESS"]
        elif base_action_space == "joint":
            action_dim_names = [left_joint_key, right_joint_key, "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_GRIPPER", "PROGRESS"]
        elif base_action_space == "camera_joint" or base_action_space == "robot_joint":
            action_dim_names = ["ROBOT_LEFT_TRANS", left_rot_key, "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_TRANS", right_rot_key, "ROBOT_RIGHT_GRIPPER", left_joint_key, right_joint_key, "PROGRESS"]
        else:
            raise ValueError(f"Unsupported action space: {action_space}")

        if "joint" in action_space.split("+")[1:]:
            action_dim_names.extend([left_joint_key, right_joint_key])

        # Add T1/T2 slot names for multi-type
        for type_idx in range(1, len(rot_type_list)):
            suffix = ActionFeature.TYPE_SUFFIX_MAP[type_idx]
            rot_key_ti = get_rotation_feature_key_name(rot_type_list[type_idx])
            action_dim_names.append(f"ROBOT_RIGHT_TRANS{suffix}")
            action_dim_names.append(f"ROBOT_RIGHT_ROT_{rot_key_ti}{suffix}")

        # Filter out progress and gripper if needed
        if not include_progress:
            action_dim_names = [name for name in action_dim_names if name != "PROGRESS"]
        if not include_gripper:
            action_dim_names = [name for name in action_dim_names if "GRIPPER" not in name]
        if not has_left:
            action_dim_names = [name for name in action_dim_names if "LEFT" not in name]
        if not has_right:
            action_dim_names = [name for name in action_dim_names if "RIGHT" not in name]

        _ActionFeature = action_feature_cls if action_feature_cls is not None else ActionFeature
        action_mask_np = _ActionFeature.get_mask(action_dim_names)
        action_mask_torch = torch.tensor(action_mask_np, dtype=torch.bool)
        action_mask_torch = action_mask_torch.expand(batch_size, -1)
        return action_mask_torch, action_dim_names
    
    def predict_action_batch(
        self, image, instruction: List[str], current_state, current_state_mask, use_ddim=True, num_ddim_steps=10, cfg_scale=1.0, action_mask_torch=None, is_hand=True, statistics_path=None, rescale_t=1.0, start_t=1.0, ground_truth_action=None, return_dict=False, num_samples=1,
        sampler_type: str = "uniform", polynomial_power: Optional[float] = None,
        image_types: Optional[List[List["FeatureType"]]] = None,
        rtc=None, cfg_baseline="all_masked",
        inference_seeds=None,
        **kwargs,
    ) -> np.ndarray:
        """Encode batched observations and sample normalized action features.

        Args:
            self: CogACT2 instance.
            inference_seeds: list[int] of B seeds in [0, 2**63); None uses the
                global RNG. Explicit seeds require num_samples=1.
            image: Batched images: list of B per-sample PIL image lists, or NumPy images accepted by
                preprocess_ndarray_image. Image dimensions are handled by the processor.
            instruction: list[str] of B task instructions.
            current_state: Tensor or array-like state features (B, S), with S following StateFeature. Used for state
                embeddings and configured auxiliary conditioning.
            current_state_mask: State-validity mask (B,S), default None; paired with current_state.
            use_ddim: Unused bool argument, default True; sampling uses flow matching.
            num_ddim_steps: int integration-step request, default 10; passed as sample_step to the flow head.
            cfg_scale: float CFG strength, default 1 (disabled); values >1 enable guidance.
            cfg_baseline: "all_masked" (default), "visual_only", or unmasked "none" baseline.
            action_mask_torch: Tensor | None, default None but required here. Shape (B, A) broadcasts across the
                chunk, or (B, T, A) specifies row-wise validity; T=future_action_window_size+1.
            is_hand: bool, default True. Only False returns robot predictions; True raises NotImplementedError.
            statistics_path: Unused str | None argument, default None. This method returns
                normalized features.
            rescale_t: float time-rescaling factor, default 1; other values require rescale sampling.
            start_t: float | None passed to FlowModel.sample, default 1.0. Partial-noise sampling is not supported
                here because the clean action is not forwarded.
            ground_truth_action: Unused array-like | None argument, default None; the sample
                call receives None.
            return_dict: Unused bool argument, default False; robot predictions always return a dict
                regardless of this value.
            num_samples: positive int draws per observation, default 1. Reuses one VLM result and repeats action
                inputs in whole-batch order.
            sampler_type: Schedule name: uniform (default), rescale, polynomial or two_stage.
            polynomial_power: Positive float polynomial exponent; None unless polynomial sampling is used.
            image_types: list[list[FeatureType]] | None tagging each input image, default None. Required by system-
                prompt processors; HWT RoPE otherwise uses count-based view defaults when omitted.
            rtc: dict | None RTC guidance request, default None. Contains previous_sampler_action_chunk,
                delay_steps, executed_steps, beta, sigma_d and apply_action_mask; passed to the flow head.
            kwargs: Optional drop_state and configured extra-encoder inputs such as fov,
                history_state and history_state_mask, forwarded to enabled encoders.

        Returns:
            Dict with action and sampler_action_chunk: separate normalized NumPy arrays (B*num_samples,T,A).
        """
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        if isinstance(image, np.ndarray):
            image = self.preprocess_ndarray_image(image)
        B = len(image)
        if inference_seeds is not None and num_samples != 1:
            raise ValueError("Per-request inference seeds require num_samples=1")

        # With system prompts disabled, missing image_types warns and uses count-based roles:
        # 1 -> HEAD, 2 -> HEAD+RIGHT, 3 -> HEAD+LEFT+RIGHT.
        if image_types is None and getattr(self.processor, "use_system_prompt", False):
            raise ValueError("Qwen system prompt requires explicit image_types during inference")
        if image_types is None:
            image_types = [self._default_image_types(len(imgs)) for imgs in image]
            overwatch.warning(
                "HWT RoPE needs image_types but it was not "
                "provided; falling back to count-based defaults "
                "(1->HEAD, 2->HEAD+RIGHT, 3->HEAD+LEFT+RIGHT). "
                f"Per-sample counts: {[len(imgs) for imgs in image]}"
            )

        first_frame = self.configs.get("first_frame") or {}
        for roles in image_types:
            validate_first_frame_views(roles, first_frame.get("enable", False))

        tokenize_results = self.batch_tokenize_text_image(instruction, image, img_types_list=image_types)
        if isinstance(tokenize_results, tuple):
            input_ids, pixel_values = tokenize_results
            input_ids = input_ids.to(device)
            pixel_values = pixel_values.to(device).to(dtype)

            attention_mask = input_ids.ne(self.pad_id)
            if pixel_values.dim() == 5:
                pixel_values = pixel_values.view(-1, *pixel_values.shape[2:])
            B = input_ids.shape[0]
            tokenize_results = {
                "input_ids": input_ids,
                "pixel_values": pixel_values,
                "attention_mask": attention_mask,
            }
        else:
            B = tokenize_results["input_ids"].shape[0]
            # Only move tensor values to device. Batched tokenizers may carry
            # non-tensor entries (e.g. Qwen3VL keeps unbatchable keys like
            # mm_token_type_ids as a Python list);
            tokenize_results = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in tokenize_results.items()
            }
            tokenize_results["pixel_values"] = tokenize_results["pixel_values"].to(dtype)
        
        state_embeds = self.get_state_embedding(
            current_state, current_state_mask, dtype, device
        )

        act_head_extras = self._encode_extras(**kwargs)

        assert "type_ids" in tokenize_results, "HWT RoPE requires tokenizer 'type_ids'"

        vlm_out = self._forward_vlm(
            ** tokenize_results,
        )
        inputs_embeds = vlm_out["inputs_embeds"]
        inputs_masks = vlm_out["attention_mask"]
        type_ids_after = vlm_out["type_ids"]
        outputs = vlm_out["outputs"]

        last_hidden = outputs.hidden_states[-1]
        last_attention_mask = inputs_masks

        assert action_mask_torch is not None, "action_mask_torch is None, must provide action mask for inference"
        device = last_hidden.device
        action_mask_torch = action_mask_torch.to(device)
        T = self.future_action_window_size + 1
        if action_mask_torch.dim() == 2:
            x_mask = action_mask_torch[:, None, :].expand(-1, T, -1)
        elif action_mask_torch.dim() == 3:
            assert action_mask_torch.shape[1] == T, (
                f"action_mask_torch has T={action_mask_torch.shape[1]} but model "
                f"future_action_window_size+1={T}"
            )
            x_mask = action_mask_torch
        else:
            raise ValueError(
                f"action_mask_torch must be [B, D] or [B, T, D], got shape "
                f"{tuple(action_mask_torch.shape)}"
            )

        action_features, action_attention_mask, act_head_type_ids, condition_kwargs = self._build_act_head_inputs(
            hidden=last_hidden,
            hidden_mask=last_attention_mask,
            vlm_out=vlm_out,
            type_ids_after=type_ids_after,
            state_embeds=state_embeds,
            act_head_extras=act_head_extras,
            drop_state=kwargs.get("drop_state", None),
            current_state=current_state, current_state_mask=current_state_mask, fov=kwargs.get("fov"),
        )

        if first_frame.get("enable") and first_frame.get("t") == "relative":
            if kwargs.get("first_frame_offset") is None:
                raise ValueError("first_frame.t=relative requires first_frame_offset")
            condition_kwargs["first_frame_offset"] = kwargs["first_frame_offset"]

        # Replicate for num_samples (1 VLM forward, multiple action head samples)
        if num_samples > 1:
            action_features = action_features.repeat(num_samples, 1, 1)
            action_attention_mask = action_attention_mask.repeat(num_samples, 1) if action_attention_mask.dim() == 2 else action_attention_mask.repeat(num_samples, 1, 1)
            x_mask = x_mask.repeat(num_samples, 1, 1)
            condition_kwargs = {
                key: value.repeat(num_samples, *([1] * (value.ndim - 1))) if value is not None else None
                for key, value in condition_kwargs.items()
            }

        if self.act_head_type == "flow_matching":
            samples = self.act_head.sample(
                action_features,
                chunk_size=self.future_action_window_size+1,
                action_mask=x_mask,
                sample_step=num_ddim_steps,
                cfg_scale=cfg_scale,
                cfg_baseline=cfg_baseline,
                sampler_type=sampler_type,
                rescale_t=rescale_t,
                polynomial_power=polynomial_power,
                start_t=start_t,
                ground_truth_action=None,
                attn_mask=action_attention_mask if self.use_attn_mask else None,
                rtc=rtc,
                inference_seeds=inference_seeds,
                **condition_kwargs,
            )  #[B*num_samples, T, D]

        if is_hand:
            raise NotImplementedError
        else:
            sampler_action_chunk = samples.detach().cpu().numpy()
            return {
                # Keep RTC sampler state isolated from in-place normalization.
                "action": sampler_action_chunk.copy(),
                "sampler_action_chunk": sampler_action_chunk,
            }
