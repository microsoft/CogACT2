# Source: cogact/models/vla/cogactv2/cogact.py

import copy
import numpy as np
from typing import Optional, Tuple, List
import torch
from torch import nn
from torch.utils._pytree import tree_leaves
from PIL import Image
from omegaconf import OmegaConf

from ....overwatch import initialize_overwatch
overwatch = initialize_overwatch(__name__)

from ....datasets.utils.action_state_transform import get_rotation_feature_key_name
from ...layers.projector import MLPProjector
from ...layers import TypedPositionEmbedding
from ..base_vla import BaseVLA
from ....utils.tensor_utils import move_masked_to_left, move_masked_to_left_ids
from ....datasets.utils.action_feature import ActionFeature, StateFeature

from ... import vl_encoder
from ...vl_encoder.feature_types import FeatureType, IMAGE_FEATURE_TYPES
from ....utils.tensor_utils import concat_features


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
        from ....utils.first_frame import validate_first_frame_model
        self.first_frame = validate_first_frame_model(configs)
        super().__init__(
            configs,
            **kwargs,
        )
        self.loss_action_weight = configs.get("loss_action_weight", 1.0)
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

        self.learnable_token_count = configs.get("learnable_token_count", 0)
        if self.learnable_token_count > 0:
            overwatch.info(f"Using {self.learnable_token_count} learnable tokens")
            self.learnable_tokens = nn.Parameter(torch.randn(1, self.learnable_token_count, self.hidden_size))

        self.vlm_feature_layer = configs.get("vlm_feature_layer", -1)
        feature_layers = self.vlm_feature_layer
        if type(feature_layers) is int:
            feature_layers = [feature_layers]
        if (not isinstance(feature_layers, list) or not feature_layers
                or any(type(layer) is not int for layer in feature_layers)):
            raise ValueError("vlm_feature_layer must be an integer or a non-empty list of integers")
        if isinstance(self.vlm_feature_layer, list):
            self.vlm_feature_norms = nn.ModuleList([
                nn.LayerNorm(self.hidden_size) for _ in feature_layers
            ])
            self.vlm_feature_proj = nn.Linear(len(feature_layers) * self.hidden_size, self.hidden_size)
            self.vlm_feature_post_norm = nn.LayerNorm(self.hidden_size)

        self.use_cognition_token = configs.get("use_cognition_token", True)
        self.cognition_token_number = self.configs.get("cognition_token_number", 1)
        self.use_state_in_llm = self.configs["state_encoder"].get("use_state_in_llm", True)
        self.use_state_in_act_head = self.configs["state_encoder"].get("use_state_in_act_head", False)
        self.use_state = self.use_state_in_llm or self.use_state_in_act_head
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
        overwatch.info(f"Use state in llm: {self.use_state_in_llm}")
        overwatch.info(f"Use state in act head: {self.use_state_in_act_head}")
        overwatch.info(f"Use state: {self.use_state}")

        self.action_feature_length = self.configs["act_head"]["action_feature_length"]
        self.only_use_cognition_token_as_input = self.configs["act_head"].get("only_use_cognition_token_as_input", False)
        pe_cfg = self.configs["act_head"]["position_embedding"]
        self.pe_config = {**pe_cfg, "first_frame": self.first_frame}
        self.pe_type = str(pe_cfg["pe_type"]).lower()
        VALID_PE_TYPES = ("typed", "learnable", "prope",
                          "hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")
        assert self.pe_type in VALID_PE_TYPES, (
            f"act_head.position_embedding.pe_type must be one of {VALID_PE_TYPES}, got {self.pe_type!r}"
        )
        self.prope_enabled = self.pe_type == "prope"
        self.raype_enabled = self.pe_type in ("hwt_rope+raype", "t_rope+raype")
        self.rope_enabled = self.pe_type in ("hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")

        visual_cfg = (self.configs["act_head"]["type"] == "flow_matching"
                      and self.configs["act_head"]["flow_matching_config"]["cfg_visual_only_ratio"] > 0)
        if visual_cfg and self.only_use_cognition_token_as_input:
            raise ValueError("visual-only CFG is incompatible with cognition-only action inputs")
        self.needs_type_ids = self.pe_type != "learnable" or visual_cfg

        # Per-type learnable PE, added to the act-head cond stream.
        if self.pe_type == "typed":
            typed_pe_cfg = configs.get("typed_position_embedding", None) or {}
            user_max_lens_raw = typed_pe_cfg.get("max_lens", None)
            if user_max_lens_raw is not None:
                user_max_lens = {
                    FeatureType[name.upper()]: int(v)
                    for name, v in user_max_lens_raw.items()
                }
            else:
                user_max_lens = None
            if self.first_frame["enable"]:
                user_max_lens = dict(user_max_lens or {})
                user_max_lens[FeatureType.IMAGE_INITIAL_HEAD] = user_max_lens.get(FeatureType.IMAGE_HEAD, 512)
            self.typed_position_embedding = TypedPositionEmbedding(
                hidden_size=self.hidden_size,
                max_lens=user_max_lens,
                init_std=typed_pe_cfg.get("init_std", 0.02),
            )
            overwatch.info(
                f"TypedPositionEmbedding enabled with max_lens={self.typed_position_embedding.max_lens}"
            )
        else:
            self.typed_position_embedding = None

        act_head_action_feature_length = self._compute_act_head_feature_length()
        self.act_head = self._init_head(future_action_window_size=self.future_action_window_size, action_feature_length=act_head_action_feature_length)

        if self.use_state:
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
                      f"inject_to={cfg.get('inject_to', 'act_head')}, "
                      f"concat_mask={cfg.get('concat_mask', False)}, "
                      f"num_tokens={cfg.get('num_tokens', 1)}")
        print(f"Extra encoders: {list(self.extra_encoders.keys())}")

        if self.use_cognition_token:
            self.cognition_token = self._init_cognition_token()
        else:
            self.cognition_token = None

        self.freeze_options = configs.get("freeze", {})
        self._apply_freeze_options()

    def _get_vlm_features(self, hidden_states):
        """Select one layer or fuse normalized layers without changing token layout."""
        if isinstance(self.vlm_feature_layer, int):
            return hidden_states[self.vlm_feature_layer]
        selected = [hidden_states[layer] for layer in self.vlm_feature_layer]
        features = [
            norm(hidden) for hidden, norm in zip(selected, self.vlm_feature_norms)
        ]
        return self.vlm_feature_post_norm(
            self.vlm_feature_proj(torch.cat(features, dim=-1))
        )

    def _apply_freeze_options(self):
        if self.freeze_options.get("vision_encoder", False):
            overwatch.info(f"Freezing vision encoder")
            self.vision_tower.requires_grad_(False)
        if self.freeze_options.get("vision_language_projector", False):
            if hasattr(self.vision_language_projector, 'requires_grad_'):
                overwatch.info(f"Freezing vision-language projector")
                self.vision_language_projector.requires_grad_(False)
        if self.freeze_options.get("word_embedding", False):
            overwatch.info(f"Freezing word embedding")
            self.word_embedding.requires_grad_(False)
        llm_before_layer = self.freeze_options.get("llm_before_layer", -1)
        if llm_before_layer >= 0:
            overwatch.info(f"Freezing LLM layers before layer {llm_before_layer}")
            for i, layer in enumerate(self.language_model.layers):
                if i < llm_before_layer:
                    for param in layer.parameters():
                        param.requires_grad = False
        if self.freeze_options.get("act_head", False):
            assert self.act_head is not None, \
                "freeze.act_head=True but act_head is not built (loss_action_weight may be 0)"
            overwatch.info(f"Freezing entire act_head (action policy head)")
            self.act_head.requires_grad_(False)
        if self.freeze_options.get("action_transformer", False):
            assert self.act_head is not None, \
                "freeze.action_transformer=True but act_head is not built (loss_action_weight may be 0)"
            assert hasattr(self.act_head, "net"), \
                "freeze.action_transformer=True but act_head has no `net` submodule"
            net = self.act_head.net
            assert hasattr(net, "blocks") and hasattr(net, "t_embedder"), \
                "freeze.action_transformer requires transformer blocks and time embedding"
            overwatch.info("Freezing action transformer blocks and time embedding")
            net.blocks.requires_grad_(False)
            net.t_embedder.requires_grad_(False)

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
    def vision_language_projector(self):
        return self.backbone_list[0].vision_language_projector

    @property
    def word_embedding(self):
        return self.backbone_list[0].word_embedding

    @property
    def hidden_size(self):
        return self.backbone_list[0].hidden_size

    @property
    def pad_id(self):
        return self.backbone_list[0].pad_id

    def batch_tokenize_text_image(self, lang_list: List[str], img_list: List[List[Image.Image]],
                                  img_types_list: Optional[List[List["FeatureType"]]] = None):
        return self.backbone_list[0].batch_tokenize_text_image(
            lang_list, img_list, img_types_list=img_types_list
        )

    def _init_cognition_token(self):
        cognition_token_number = self.configs.get("cognition_token_number", 1)
        overwatch.info(f"Using separate cognition token")
        random_std = self.configs.get('cognition_token_random_std', None)

        assert random_std is not None, "cognition_token_random_std must be specified when using random cognition token"
        overwatch.info(f"Using random cognition token with std={random_std}")
        cognition_token = nn.Parameter(
            torch.randn((cognition_token_number, self.hidden_size)) * random_std
        )
        cognition_token.requires_grad_(True)

        return cognition_token

    def _init_state_encoder(self, state_dim, hidden_size):
        mlp = MLPProjector(state_dim, hidden_size)
        nn.init.normal_(mlp.projector[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[0].bias, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].bias, mean=0.0, std=0.02)
        return mlp

    def _encode_extras(self, **kwargs) -> List[dict]:
        """Encode all enabled extra features into per-encoder dicts.

        Each dict has keys ``embed``, ``token_mask``, ``type_ids``,
        ``inject_to``. Multi-view ``view_camera`` forwards its per-token mask
        and stamps ``NUMERIC_VIEW_CAMERA`` type_ids; other extras get all-True
        masks and ``-1`` (no PE contribution).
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
                    if self.configs["state_encoder"].get("set_state_to_zero", False):
                        mask_in = torch.zeros_like(mask_in)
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

            if name == "view_camera":
                type_ids = torch.full((B, L), int(FeatureType.NUMERIC_VIEW_CAMERA), dtype=torch.long, device=embed.device)
            else:
                type_ids = torch.full((B, L), -1, dtype=torch.long, device=embed.device)

            extras.append({
                "embed": embed,
                "token_mask": token_mask,
                "type_ids": type_ids,
                "inject_to": cfg.get("inject_to", "act_head"),
            })
        return extras

    def _gather_cognition_tail(self, last_hidden, attention_mask, type_ids, patch_ij, patch_hw):
        """Gather the last ``cognition_token_number`` valid tokens per sample.

        Used when ``only_use_cognition_token_as_input=True``. Returns fixed-length
        ``[B, cognition_token_number, ...]`` tensors and an all-ones mask.
        """
        assert last_hidden.ndim == 3, f"last_hidden shape {last_hidden.shape} is not [B, T, D]"
        cumulative_sum = attention_mask.cumsum(dim=1)
        last_true_indices = cumulative_sum.argmax(dim=1)
        all_indices = (
            torch.arange(start=-self.cognition_token_number + 1, end=1,
                         device=last_hidden.device).unsqueeze(0)
            + last_true_indices.unsqueeze(1)
        )
        expanded_indices = all_indices.unsqueeze(-1).expand(-1, -1, last_hidden.size(-1))
        action_features = last_hidden.gather(1, expanded_indices)
        attention_mask = torch.ones(
            (action_features.shape[0], self.cognition_token_number),
            dtype=torch.bool, device=action_features.device,
        )
        action_type_ids = type_ids.gather(1, all_indices) if type_ids is not None else None
        if patch_ij is not None:
            gi = all_indices.unsqueeze(-1).expand(-1, -1, 2)
            action_patch_ij = patch_ij.gather(1, gi)
            action_patch_hw = patch_hw.gather(1, gi)
        else:
            action_patch_ij = action_patch_hw = None
        return action_features, attention_mask, action_type_ids, action_patch_ij, action_patch_hw

    def _slice_and_pad_cond_stream(self, last_hidden, attention_mask, action_feature_length,
                                   type_ids, patch_ij, patch_hw):
        """Take the first ``action_feature_length`` valid tokens; right-pad to length.

        Used when ``only_use_cognition_token_as_input=False``. Padded positions
        get zeros (features / hw as ``1``) and ``-1`` sentinels (type_ids / patch_ij).
        """
        assert last_hidden.ndim == 3, f"last_hidden shape {last_hidden.shape} is not [B, T, D]"
        expanded_attention_mask = attention_mask.unsqueeze(-1).expand(-1, -1, last_hidden.size(-1))
        if getattr(self, "first_frame", {}).get("enable") and bool((attention_mask.sum(1) > action_feature_length).any()):
            raise ValueError("First-frame conditioning exceeds action_feature_length; increase the token budget")
        action_features = last_hidden * expanded_attention_mask
        action_features = action_features[:, :action_feature_length, :]
        attention_mask = attention_mask[:, :action_feature_length]
        action_type_ids = type_ids[:, :action_feature_length] if type_ids is not None else None
        if patch_ij is not None:
            action_patch_ij = patch_ij[:, :action_feature_length]
            action_patch_hw = patch_hw[:, :action_feature_length]
        else:
            action_patch_ij = action_patch_hw = None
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
            if action_type_ids is not None:
                action_type_ids = torch.cat(
                    [action_type_ids, torch.full((B, pad), -1, dtype=torch.long, device=device)], dim=1,
                )
            if action_patch_ij is not None:
                action_patch_ij = torch.cat(
                    [action_patch_ij, torch.full((B, pad, 2), -1, dtype=torch.long, device=device)], dim=1,
                )
                action_patch_hw = torch.cat(
                    [action_patch_hw, torch.ones((B, pad, 2), dtype=torch.long, device=device)], dim=1,
                )
        return action_features, attention_mask, action_type_ids, action_patch_ij, action_patch_hw

    def _validate_camera_inputs(
        self, image_types_list, intrinsic, cam2world, view_calib_valid, batch_size,
    ):
        """Validate camera metadata required by camera-aware positional encodings."""
        if not (self.prope_enabled or self.raype_enabled):
            return view_calib_valid

        assert intrinsic is not None and cam2world is not None and image_types_list is not None, \
            f"pe_type={self.pe_type!r} requires intrinsic_normalized, cam2world, and image_types"
        assert intrinsic.ndim == 4 and intrinsic.shape[0] == batch_size, \
            f"intrinsic_normalized must have shape [B, V, 3, 3], got {tuple(intrinsic.shape)}"
        B, V = intrinsic.shape[:2]
        assert intrinsic.shape[2:] == (3, 3), \
            f"intrinsic_normalized must have shape [B, V, 3, 3], got {tuple(intrinsic.shape)}"
        assert cam2world.shape == (B, V, 4, 4), \
            f"cam2world must have shape [B, V, 4, 4], got {tuple(cam2world.shape)}"
        assert len(image_types_list) == B and all(len(types) <= V for types in image_types_list), \
            "image_types must fit the camera tensor batch/view shape"

        if view_calib_valid is None:
            return torch.ones((B, V), dtype=torch.bool, device=intrinsic.device)
        assert torch.is_tensor(view_calib_valid) and view_calib_valid.dtype == torch.bool, \
            "view_calib_valid must be a bool tensor"
        assert view_calib_valid.shape == (B, V), \
            f"view_calib_valid must have shape {(B, V)}, got {tuple(view_calib_valid.shape)}"
        return view_calib_valid.to(device=intrinsic.device)

    def _build_prope_camera_inputs(
        self, image_types_list, intrinsic, cam2world, view_calib_valid,
    ):
        """View-major (B, V, ...) → slot-major (B, N_slots, ...) for PRoPE.

        ``image_types_list`` is ``List[List[FeatureType]]`` from the batch —
        per-sample the k-th entry is the FeatureType of view k. That picks the
        slot to scatter view k into. Unused slots stay identity so PRoPE's D
        op is a no-op there.
        """
        from ...policy_head.diffusion.prope import image_type_to_image_id_map
        type_to_slot = image_type_to_image_id_map()
        N_slots = len(type_to_slot)
        B, V = intrinsic.shape[:2]
        device = intrinsic.device

        intrinsic_slot = torch.zeros(
            B, N_slots, *intrinsic.shape[2:], dtype=intrinsic.dtype, device=device,
        )
        intrinsic_slot[..., 0, 0] = 1.0
        intrinsic_slot[..., 1, 1] = 1.0
        intrinsic_slot[..., 2, 2] = 1.0
        cam2world_slot = torch.zeros(
            B, N_slots, *cam2world.shape[2:], dtype=cam2world.dtype, device=device,
        )
        cam2world_slot[:, :] = torch.eye(4, dtype=cam2world.dtype, device=device)
        calib_valid_slot = torch.zeros(B, N_slots, dtype=torch.bool, device=device)

        b_idx, view_idx, slot_idx = [], [], []
        for b, types in enumerate(image_types_list):
            for v, ftype in enumerate(types):
                b_idx.append(b)
                view_idx.append(v)
                slot_idx.append(type_to_slot[int(ftype)])
        b_idx = torch.tensor(b_idx, dtype=torch.long, device=device)
        view_idx = torch.tensor(view_idx, dtype=torch.long, device=device)
        slot_idx = torch.tensor(slot_idx, dtype=torch.long, device=device)
        intrinsic_slot[b_idx, slot_idx] = intrinsic[b_idx, view_idx]
        cam2world_slot[b_idx, slot_idx] = cam2world[b_idx, view_idx]
        calib_valid_slot[b_idx, slot_idx] = view_calib_valid[b_idx, view_idx]
        return intrinsic_slot, cam2world_slot, calib_valid_slot

    def _build_act_head_inputs(
        self,
        hidden: torch.Tensor,
        hidden_mask: torch.Tensor,
        vlm_out: dict,
        type_ids_after: Optional[torch.LongTensor],
        state_embeds: Optional[torch.Tensor],
        act_head_extras: list,
        image_types,
        intrinsic: Optional[torch.Tensor],
        cam2world: Optional[torch.Tensor],
        view_calib_valid: Optional[torch.Tensor] = None,
        drop_state: Optional[torch.Tensor] = None,
        current_state=None, current_state_mask=None, fov=None, need_type_ids=None,
        first_frame_offset=None,
    ):
        """Assemble aligned condition features, visibility, types and FP32 geometry.

        Args:
            hidden: VLM features (B, L, D).
            hidden_mask: Valid VLM positions (B, L).
            vlm_out: Encoder outputs, including optional patch_ij/patch_hw metadata.
            type_ids_after: VLM token types (B, L), required when types are needed.
            state_embeds: Optional encoded state (B, D) or (B, 1, D).
            act_head_extras: Extra token dictionaries with embed, token_mask and type_ids.
            image_types: Per-sample lists of view FeatureTypes for camera slot mapping.
            intrinsic: Optional normalized intrinsics (B, V, 3, 3).
            cam2world: Optional camera-to-reference matrices (B, V, 4, 4).
            view_calib_valid: Optional bool calibration validity (B, V).
            drop_state: Optional bool state dropout (B,).
            current_state: Raw state (B, S), required for auxiliary adaLN.
            current_state_mask: State validity (B, S), required for auxiliary adaLN.
            fov: Optional FOV tensor (B, V, 2), where V is the view count.
                Required for auxiliary adaLN only when the FOV encoder is enabled.
            need_type_ids: Per-call type requirement; None uses self.needs_type_ids.
            first_frame_offset: Nonpositive native-frame offsets (B,) for relative first-frame RoPE.

        Returns:
            Features (B, N, D), visibility (B, N), optional types (B, N), and
            action-head kwargs containing aligned geometry, types, visual_token_mask (B,N)
            and auxiliary features. The visual mask marks token identity; visibility is applied by FlowModel.
        """
        if need_type_ids is None:
            need_type_ids = self.needs_type_ids
        need_patch_ij = self.pe_type in ("hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")
        vlm_patch_ij = vlm_out.get("patch_ij", None)
        vlm_patch_hw = vlm_out.get("patch_hw", None)
        assert (vlm_patch_ij is None) == (vlm_patch_hw is None), \
            "vlm_out patch_ij and patch_hw must both be present or both None"
        meta_type_ids = type_ids_after if need_type_ids else None
        meta_patch_ij = vlm_patch_ij if need_patch_ij else None
        meta_patch_hw = vlm_patch_hw if need_patch_ij else None
        if self.only_use_cognition_token_as_input:
            action_features, action_attention_mask, action_llm_type_ids, action_patch_ij, action_patch_hw = self._gather_cognition_tail(
                hidden, hidden_mask, meta_type_ids, meta_patch_ij, meta_patch_hw,
            )
        else:
            action_features, action_attention_mask, action_llm_type_ids, action_patch_ij, action_patch_hw = self._slice_and_pad_cond_stream(
                hidden, hidden_mask, self.action_feature_length,
                meta_type_ids, meta_patch_ij, meta_patch_hw,
            )

        action_feature_list = [(action_features, action_attention_mask)]
        action_type_id_list = [action_llm_type_ids if action_llm_type_ids is not None else _fill_ids(action_features, -1)]
        action_patch_ij_list = [action_patch_ij if action_patch_ij is not None else _fill_ids(action_features, -1, 2)]
        action_patch_hw_list = [action_patch_hw if action_patch_hw is not None else _fill_ids(action_features, 1, 2)]
        for extra in act_head_extras:
            action_feature_list.insert(0, (extra["embed"], extra["token_mask"]))
            action_type_id_list.insert(0, extra["type_ids"])
            action_patch_ij_list.insert(0, _fill_ids(extra["embed"], -1, 2))
            action_patch_hw_list.insert(0, _fill_ids(extra["embed"], 1, 2))
        if self.use_state_in_act_head:
            state_embed_3d = state_embeds.unsqueeze(1) if state_embeds.ndim == 2 else state_embeds
            if drop_state is not None:
                state_token_mask = (~drop_state.to(torch.bool)).unsqueeze(1).to(state_embeds.device)
            else:
                state_token_mask = 1
            action_feature_list.insert(0, (state_embeds, state_token_mask))
            action_type_id_list.insert(0, _fill_ids(state_embed_3d, int(FeatureType.NUMERIC_STATE)))
            action_patch_ij_list.insert(0, _fill_ids(state_embed_3d, -1, 2))
            action_patch_hw_list.insert(0, _fill_ids(state_embed_3d, 1, 2))
        if self.learnable_token_count > 0:
            learnable_tokens_expanded = self.learnable_tokens.expand(action_features.shape[0], -1, -1)
            action_feature_list.append((learnable_tokens_expanded, 1))
            action_type_id_list.append(_fill_ids(learnable_tokens_expanded, -1))
            action_patch_ij_list.append(_fill_ids(learnable_tokens_expanded, -1, 2))
            action_patch_hw_list.append(_fill_ids(learnable_tokens_expanded, 1, 2))
        action_features, action_attention_mask = concat_features(action_feature_list, move_to_left=False)
        if need_type_ids:
            act_head_type_ids = torch.cat(action_type_id_list, dim=1)
        else:
            act_head_type_ids = None
        if self.typed_position_embedding is not None:
            act_head_pe = self.typed_position_embedding(act_head_type_ids)
            action_features = action_features + act_head_pe.to(action_features.dtype)
        act_head_patch_ij = torch.cat(action_patch_ij_list, dim=1) if need_patch_ij else None
        act_head_patch_hw = torch.cat(action_patch_hw_list, dim=1) if need_patch_ij else None

        prope_kwargs: dict = {}
        if self.prope_enabled or self.rope_enabled:
            assert act_head_type_ids is not None, \
                f"pe_type={self.pe_type!r} requires typed_pe (act_head_type_ids)."
            # PRoPE / RayPE need camera params; bare hwt_rope / t_rope don't.
            needs_cam = self.prope_enabled or self.raype_enabled
            if needs_cam:
                intrinsic = intrinsic.to(device=action_features.device, dtype=torch.float32)
                cam2world = cam2world.to(device=action_features.device, dtype=torch.float32)
                intrinsic, cam2world, calib_valid_slot = self._build_prope_camera_inputs(
                    image_types, intrinsic, cam2world, view_calib_valid,
                )
            else:
                intrinsic = cam2world = calib_valid_slot = None
            prope_kwargs = dict(
                intrinsic=intrinsic,
                cam2world=cam2world,
                view_calib_valid=calib_valid_slot if self.raype_enabled else None,
                image_grid_patch=None,
                type_ids=act_head_type_ids,
                patch_ij=act_head_patch_ij,
                patch_hw=act_head_patch_hw,
            )
        if self.first_frame["enable"] and self.first_frame["t"] == "relative":
            if first_frame_offset is None:
                raise ValueError("first_frame.t=relative requires first_frame_offset")
            prope_kwargs["first_frame_offset"] = first_frame_offset
        if need_type_ids:
            prope_kwargs["type_ids"] = act_head_type_ids
            image_ids = act_head_type_ids.new_tensor([int(kind) for kind in IMAGE_FEATURE_TYPES])
            prope_kwargs["visual_token_mask"] = torch.isin(act_head_type_ids, image_ids)
        if self.state_fov_injection == "adaln":
            state, state_mask = (
                torch.as_tensor(value, device=action_features.device, dtype=action_features.dtype).reshape(action_features.shape[0], -1)
                for value in (current_state, current_state_mask)
            )
            if drop_state is not None:
                state_mask = state_mask.masked_fill(drop_state.bool().reshape(-1, 1), 0)
            if self.configs["state_encoder"].get("set_state_to_zero", False):
                state_mask = torch.zeros_like(state_mask)
            auxiliary_parts = [state * state_mask, state_mask]
            if self.use_fov_in_adaln:
                fov = torch.as_tensor(fov, device=action_features.device, dtype=action_features.dtype).reshape(action_features.shape[0], -1)
                auxiliary_parts.append(fov)
            auxiliary = torch.cat(auxiliary_parts, dim=-1)
            assert auxiliary.shape[1] == self.auxiliary_condition_dim, "State/mask/FOV dimensions do not match config"
            prope_kwargs["auxiliary_condition"] = auxiliary
        return action_features, action_attention_mask, act_head_type_ids, prope_kwargs

    def get_cognition_embeds(self, B: int):
        if not self.use_cognition_token:
            return None
        assert self.cognition_token is not None
        cognition_embeds = self.cognition_token[None].expand(B, -1, -1)
        return cognition_embeds

    def _forward_vlm(self, *args, **kwargs):
        # FSDP may expose frozen backbone weights as grad-enabled views when
        # the root flat parameter also owns trainable action-side parameters.
        # Avoid saving the frozen VLM's activations, but keep input gradients
        # for trainable cognition/state/prompt embeddings passed into the VLM.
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
        raise NotImplementedError(
            "Use predict_action_batch() for inference. For training, see "
            "cogact/models/vla/cogact2/cogact.py in the CogACT training repo."
        )

    def _compute_act_head_feature_length(self):
        """Compute the total condition feature length for the action head.

        This accounts for all tokens that will be concatenated to the VLM
        features before being fed into the action head:
          - VLM action features  (self.action_feature_length)
          - Learnable tokens     (self.learnable_token_count)
          - Extra encoders       (sum of num_tokens for act_head-targeted encoders)

        Note: state embedding is NOT counted here; it is handled via
        DiT's use_state parameter which adds +1 to positional_embedding.
        """
        length = self.action_feature_length + self.learnable_token_count
        extra_encoder_cfgs = self.configs.get("extra_encoders", {})
        if extra_encoder_cfgs:
            for name, cfg in extra_encoder_cfgs.items():
                if not cfg.get("enabled", False):
                    continue
                inject_to = cfg.get("inject_to", "act_head")
                if inject_to in ("act_head", "both"):
                    length += cfg.get("num_tokens", 1)
        return length

    def _init_head(self, future_action_window_size, action_feature_length):
        if self.loss_action_weight == 0:
            return None

        act_head_type = self.configs["act_head"]["type"]
        self.act_head_type = act_head_type
        self.use_attn_mask = self.configs["act_head"].get("use_attn_mask", True)
        self.cfg_type = self.configs["act_head"].get("cfg_type", "learnable_token")
        if self.cfg_type == "attn_mask":
            assert self.use_attn_mask, \
                "act_head.cfg_type='attn_mask' requires act_head.use_attn_mask=True"
        if act_head_type == "flow_matching":
            from ...policy_head.flow_policy import FlowModel
            from ...policy_head.build import build_net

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
                past_action_window_size=0,
                cfg_type=self.cfg_type,
                class_dropout_prob=class_dropout_prob,
                learn_sigma=False,
                action_feature_length=action_feature_length,
                use_state=self.use_state_in_act_head,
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
                action_repeat_factor=self.configs.get("action_repeat_factor", 1),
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
        caller must pass image_types explicitly so that typed PE has a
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
        if isinstance(current_state, np.ndarray):
            current_state = torch.tensor(current_state, dtype=model_dtype)
        if isinstance(current_state_mask, np.ndarray):
            current_state_mask = torch.tensor(current_state_mask, dtype=torch.bool)
        current_state = current_state.to(device)
        current_state_mask = current_state_mask.to(device)

        set_state_to_zero = self.configs["state_encoder"].get("set_state_to_zero", False)
        if set_state_to_zero:
            overwatch.info("Setting current state to zero")
            current_state = torch.zeros_like(current_state, dtype=torch.float32, device=current_state.device)
            current_state_mask = torch.zeros_like(current_state_mask, dtype=torch.bool, device=current_state_mask.device)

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

        # Type 0 rotation key (uses existing RIGHT slots)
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
        rtc=None, cfg_baseline="all_masked", inference_seeds=None,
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
            use_ddim: bool compatibility argument, default True; not used by this flow-matching path.
            num_ddim_steps: int integration-step request, default 10; passed as sample_step to the flow head.
            cfg_scale: float CFG strength, default 1 (disabled); values >1 enable guidance.
            cfg_baseline: "all_masked" (default) or "visual_only". Use "none" to disable guidance.
            action_mask_torch: Tensor | None, default None but required here. Shape (B, A) broadcasts across the
                chunk, or (B, T, A) specifies row-wise validity; T=future_action_window_size+1.
            is_hand: bool, default True. Only False returns robot predictions; True raises NotImplementedError.
            statistics_path: str | None compatibility argument, default None; unused here. This method returns
                normalized features.
            rescale_t: float time-rescaling factor, default 1; other values require rescale sampling.
            start_t: float | None passed to FlowModel.sample, default 1.0. Partial-noise sampling is not supported
                here because the clean action is not forwarded.
            ground_truth_action: array-like | None compatibility argument, default None; unused here, the sample
                call receives None.
            return_dict: bool compatibility argument, default False; robot predictions always return a dict
                regardless of this value.
            num_samples: positive int draws per observation, default 1. Reuses one VLM result and repeats action
                inputs in whole-batch order.
            sampler_type: Schedule name: uniform (default), rescale, polynomial or two_stage.
            polynomial_power: Positive float polynomial exponent; None unless polynomial sampling is used.
            image_types: list[list[FeatureType]] | None tagging each input image, default None. Required by system-
                prompt processors; typed PE otherwise uses count-based view defaults when omitted.
            rtc: dict | None RTC guidance request, default None. Contains previous_sampler_action_chunk,
                delay_steps, executed_steps, beta, sigma_d and apply_action_mask; passed to the flow head.
            kwargs: Camera tensors intrinsic_normalized (B,V,3,3), cam2world (B,V,4,4), view_calib_valid (B,V);
                optional drop_state; and configured extra-encoder inputs such as fov, head_camera_in_world and
                ee_in_head_camera. Camera/extra features are forwarded to input preparation and enabled encoders.

        Returns:
            Dict with action and sampler_action_chunk: separate normalized NumPy arrays (B*num_samples,T,A).
        """
        if cfg_baseline not in ("all_masked", "visual_only", "none"):
            raise ValueError(f"Unknown cfg_baseline={cfg_baseline!r}")
        visual_cfg = cfg_scale > 1 and cfg_baseline == "visual_only"
        if visual_cfg and self.only_use_cognition_token_as_input:
            raise ValueError("visual-only CFG is incompatible with cognition-only action inputs")
        need_type_ids = self.needs_type_ids or visual_cfg
        first_frame_offset = kwargs.pop("first_frame_offset", None)
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        if isinstance(image, np.ndarray):
            image = self.preprocess_ndarray_image(image)
        B = len(image)
        if inference_seeds is not None and num_samples != 1:
            raise ValueError("Per-request inference seeds require num_samples=1")

        # Typed PE requires per-image FeatureType. If caller forgot to pass
        # image_types we fall back to a count-based default (1→HEAD,
        # 2→HEAD+RIGHT, 3→HEAD+LEFT+RIGHT) and warn every call so the
        # misconfiguration stays visible until the eval client is fixed.
        if image_types is None and getattr(self.processor, "use_system_prompt", False):
            raise ValueError("Qwen system prompt requires explicit image_types during inference")
        if need_type_ids and image_types is None:
            image_types = [self._default_image_types(len(imgs)) for imgs in image]
            overwatch.warning(
                f"pe_type={self.pe_type!r}, cfg_baseline={cfg_baseline!r} need image_types but it was not "
                "provided; falling back to count-based defaults "
                "(1->HEAD, 2->HEAD+RIGHT, 3->HEAD+LEFT+RIGHT). "
                f"Per-sample counts: {[len(imgs) for imgs in image]}"
            )

        intrinsic = kwargs.get("intrinsic_normalized", None)
        cam2world = kwargs.get("cam2world", None)
        view_calib_valid = self._validate_camera_inputs(
            image_types, intrinsic, cam2world, kwargs.get("view_calib_valid", None), B,
        )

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

        state_embeds = None
        if self.use_state:
            state_embeds = self.get_state_embedding(
                current_state, current_state_mask, dtype, device
            )

        cognition_embeds = None
        if self.use_cognition_token:
            cognition_embeds = self.get_cognition_embeds(B)

        extras = self._encode_extras(**kwargs)

        llm_extras = [x for x in extras if x["inject_to"] in ("llm", "both")]
        act_head_extras = [x for x in extras if x["inject_to"] in ("act_head", "both")]

        state_embeds_for_llm = None
        if self.use_state_in_llm and state_embeds is not None:
            state_embeds_for_llm = torch.cat([state_embeds.unsqueeze(1), *(x["embed"] for x in llm_extras)], dim=1)
        elif llm_extras:
            state_embeds_for_llm = torch.cat([x["embed"] for x in llm_extras], dim=1)

        if need_type_ids:
            assert "type_ids" in tokenize_results, \
                f"pe_type={self.pe_type!r}, cfg_baseline={cfg_baseline!r} require tokenizer 'type_ids'"

        vlm_out = self._forward_vlm(
            cognition_embeds=cognition_embeds if self.use_cognition_token else None,
            state_embeds=state_embeds_for_llm,
            ** tokenize_results,
        )
        inputs_embeds = vlm_out["inputs_embeds"]
        inputs_masks = vlm_out["attention_mask"]
        type_ids_after = vlm_out["type_ids"]
        outputs = vlm_out["outputs"]

        last_hidden = self._get_vlm_features(outputs.hidden_states)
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

        action_features, action_attention_mask, act_head_type_ids, prope_kwargs = self._build_act_head_inputs(
            hidden=last_hidden,
            need_type_ids=need_type_ids,
            hidden_mask=last_attention_mask,
            vlm_out=vlm_out,
            type_ids_after=type_ids_after,
            state_embeds=state_embeds,
            act_head_extras=act_head_extras,
            image_types=image_types,
            intrinsic=intrinsic,
            cam2world=cam2world,
            view_calib_valid=view_calib_valid,
            drop_state=kwargs.get("drop_state", None),
            current_state=current_state, current_state_mask=current_state_mask, fov=kwargs.get("fov"),
            first_frame_offset=first_frame_offset,
        )

        # Replicate for num_samples (1 VLM forward, multiple action head samples)
        if num_samples > 1:
            action_features = action_features.repeat(num_samples, 1, 1)
            action_attention_mask = action_attention_mask.repeat(num_samples, 1) if action_attention_mask.dim() == 2 else action_attention_mask.repeat(num_samples, 1, 1)
            x_mask = x_mask.repeat(num_samples, 1, 1)
            prope_kwargs = {
                key: value.repeat(num_samples, *([1] * (value.ndim - 1))) if value is not None else None
                for key, value in prope_kwargs.items()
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
                **prope_kwargs,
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
