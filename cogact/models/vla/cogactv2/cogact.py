import copy
import numpy as np
from typing import Optional, Tuple, List
import torch
from torch import nn
from PIL import Image

from cogact.overwatch import initialize_overwatch
overwatch = initialize_overwatch(__name__)

from cogact.datasets.utils.action_state_transform import get_rotation_feature_key_name
from cogact.models.layers.projector import MLPProjector
from cogact.models.layers import TypedPositionEmbedding
from cogact.models.vla.base_vla import BaseVLA
from cogact.datasets.utils.action_feature import ActionFeature, StateFeature

from cogact.models import vl_encoder
from cogact.models.vl_encoder.feature_types import FeatureType
from cogact.utils.tensor_utils import concat_features
from cogact.models.vla.loss_utils import update_loss
from cogact.models.vla.cogactv2.config_migration import normalize_cogactv2_config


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


class CogACTv2(BaseVLA):
    def __init__(
        self,
        configs,
        **kwargs,
    ):
        # Configs written by older revisions are rewritten onto the current
        # schema once, here; everything below indexes the current keys.
        configs = normalize_cogactv2_config(configs)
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
            )
            self.backbone_list.append(vl_encoder_instance)
            self.processor_list.append(vl_encoder_instance.processor)
            
        self.learnable_token_count = configs.get("learnable_token_count", 0)
        if self.learnable_token_count > 0:
            overwatch.info(f"Using {self.learnable_token_count} learnable tokens")
            self.learnable_tokens = nn.Parameter(torch.randn(1, self.learnable_token_count, self.hidden_size))

        self.vlm_feature_layer = configs.get("vlm_feature_layer", -1)

        # When True, collect per-layer hidden-state std for logging. Disables
        # the FA varlen packed path in DiT, so keep off in production.
        self.log_layer_std = configs.get("log_layer_std", False)

        self.use_cognition_token = configs.get("use_cognition_token", True)
        self.cognition_token_number = self.configs.get("cognition_token_number", 1)
        self.use_state_in_llm = self.configs["state_encoder"].get("use_state_in_llm", True)
        self.use_state_in_act_head = self.configs["state_encoder"].get("use_state_in_act_head", False)
        self.use_state = self.use_state_in_llm or self.use_state_in_act_head
        overwatch.info(f"Use state in llm: {self.use_state_in_llm}")
        overwatch.info(f"Use state in act head: {self.use_state_in_act_head}")
        overwatch.info(f"Use state: {self.use_state}")
        
        self.action_feature_length = self.configs["act_head"]["action_feature_length"]
        self.only_use_cognition_token_as_input = self.configs["act_head"].get("only_use_cognition_token_as_input", False)
        pe_cfg = self.configs["act_head"]["position_embedding"]
        self.pe_config = pe_cfg
        self.pe_type = str(pe_cfg["pe_type"]).lower()
        VALID_PE_TYPES = ("typed", "learnable", "prope",
                          "hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")
        assert self.pe_type in VALID_PE_TYPES, (
            f"act_head.position_embedding.pe_type must be one of {VALID_PE_TYPES}, got {self.pe_type!r}"
        )
        self.prope_enabled = self.pe_type == "prope"
        self.raype_enabled = self.pe_type in ("hwt_rope+raype", "t_rope+raype")
        self.rope_enabled = self.pe_type in ("hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")

        # Every PE scheme but plain 'learnable' consumes per-token type_ids.
        self.needs_type_ids = self.pe_type != "learnable"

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
        
        if self.use_cognition_token:
            self.cognition_token = self._init_cognition_token()
        else:
            self.cognition_token = None
        self.repeated_diffusion_steps = configs.get("repeated_diffusion_steps", 4)
        if self.act_head is not None:
            self.act_head.requires_grad_(True)
        
        self.freeze_options = configs.get("freeze", {})
        self._apply_freeze_options()
    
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
            assert hasattr(self.act_head.net, "blocks"), \
                "freeze.action_transformer=True but act_head.net has no `blocks` submodule"
            assert hasattr(self.act_head.net, "t_embedder"), \
                "freeze.action_transformer=True but act_head.net has no `t_embedder` submodule"
            overwatch.info(f"Freezing action transformer (act_head.net.blocks + act_head.net.t_embedder)")
            self.act_head.net.blocks.requires_grad_(False)
            self.act_head.net.t_embedder.requires_grad_(False)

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
    
    def get_fsdp_wrap_policy(self):
        from cogact.models.policy_head.diffusion.models import DiTBlock
        results = {DiTBlock, MLPProjector}
        for backbone in self.backbone_list:
            results = results.union(backbone.get_fsdp_wrap_policy())
        return results
    
    def get_grad_checkpointing_policy(self, targets=None):
        from cogact.models.policy_head.diffusion.models import DiTBlock
        targets = targets or {}
        results = set()
        if targets.get("action_head", True):
            results.add(DiTBlock)
        # MLPProjector (state / extra encoder) is intentionally excluded:
        # it is a shallow MLP, recompute cost > activation savings.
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

    def _build_prope_camera_inputs(self, image_types_list, intrinsic, cam2world):
        """View-major (B, V, ...) → slot-major (B, N_slots, ...) for PRoPE.

        ``image_types_list`` is ``List[List[FeatureType]]`` from the batch —
        per-sample the k-th entry is the FeatureType of view k. That picks the
        slot to scatter view k into. Unused slots stay identity so PRoPE's D
        op is a no-op there.
        """
        from cogact.models.policy_head.diffusion.prope import image_type_to_image_id_map
        type_to_slot = image_type_to_image_id_map()
        N_slots = len(type_to_slot)
        B = intrinsic.shape[0]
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
        return intrinsic_slot, cam2world_slot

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
        drop_state: Optional[torch.Tensor] = None,
        cast_camera_to_action_dtype: bool = False,
    ):
        """Assemble act-head cond stream: features + attn mask + type_ids + prope_kwargs.

        Shared by the train (loss) and inference (predict) paths.
        """
        need_patch_ij = self.pe_type in ("hwt_rope", "t_rope", "hwt_rope+raype", "t_rope+raype")
        vlm_patch_ij = vlm_out.get("patch_ij", None)
        vlm_patch_hw = vlm_out.get("patch_hw", None)
        assert (vlm_patch_ij is None) == (vlm_patch_hw is None), \
            "vlm_out patch_ij and patch_hw must both be present or both None"
        meta_type_ids = type_ids_after if self.needs_type_ids else None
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
        if self.needs_type_ids:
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
                assert intrinsic is not None and cam2world is not None and image_types is not None, \
                    f"pe_type={self.pe_type!r} but batch missing intrinsic_normalized / cam2world / image_types."
                if cast_camera_to_action_dtype:
                    intrinsic = intrinsic.to(device=action_features.device, dtype=action_features.dtype)
                    cam2world = cam2world.to(device=action_features.device, dtype=action_features.dtype)
                intrinsic, cam2world = self._build_prope_camera_inputs(
                    image_types, intrinsic, cam2world,
                )
            else:
                intrinsic = cam2world = None
            prope_kwargs = dict(
                intrinsic=intrinsic,
                cam2world=cam2world,
                image_grid_patch=None,
                type_ids=act_head_type_ids,
                patch_ij=act_head_patch_ij,
                patch_hw=act_head_patch_hw,
            )
        return action_features, action_attention_mask, act_head_type_ids, prope_kwargs

    def _forward_action_module(
        self,
        act_head,
        action_features: torch.Tensor,
        action_attention_mask: torch.Tensor,
        # last_hidden: torch.Tensor,
        action_labels: Tuple[torch.Tensor, torch.Tensor] = None,
        # attention_mask: torch.Tensor = None,
        action_masks: Optional[torch.BoolTensor] = None,
        mode: str = "train",
        global_step=None,
        intrinsic: Optional[torch.Tensor] = None,
        cam2world: Optional[torch.Tensor] = None,
        image_grid_patch: Optional[torch.Tensor] = None,
        type_ids: Optional[torch.Tensor] = None,
        patch_ij: Optional[torch.Tensor] = None,
        patch_hw: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        expected_rows = self.future_action_window_size + 1
        if (action_labels.ndim != 3 or action_labels.shape != action_masks.shape
                or action_labels.shape[1] != expected_rows):
            raise ValueError(
                f"Expected training action_labels/action_masks [B, {expected_rows}, D], "
                f"got {tuple(action_labels.shape)} / {tuple(action_masks.shape)}; "
                "check the collator and vla_prepend_rows configuration"
            )
        actions_repeated = _expand_and_flatten(action_labels, self.repeated_diffusion_steps)
        action_masks_repeated = _expand_and_flatten(action_masks, self.repeated_diffusion_steps)
        action_features_repeated = _expand_and_flatten(action_features, self.repeated_diffusion_steps)

        if self.use_attn_mask:
            assert action_attention_mask is not None, "action_attention_mask must be provided when use_attn_mask is True"
            action_attention_mask_repeated = _expand_and_flatten(action_attention_mask, self.repeated_diffusion_steps)

        prope_kwargs = dict(
            intrinsic=_expand_and_flatten(intrinsic, self.repeated_diffusion_steps),
            cam2world=_expand_and_flatten(cam2world, self.repeated_diffusion_steps),
            image_grid_patch=_expand_and_flatten(image_grid_patch, self.repeated_diffusion_steps),
            type_ids=_expand_and_flatten(type_ids, self.repeated_diffusion_steps),
            patch_ij=_expand_and_flatten(patch_ij, self.repeated_diffusion_steps),
            patch_hw=_expand_and_flatten(patch_hw, self.repeated_diffusion_steps),
        )

        action_loss, all_hidden_states = act_head.loss(
            actions_repeated, action_features_repeated, action_masks_repeated,
            return_all_hidden_states=self.log_layer_std, global_step=global_step,
            attn_mask=action_attention_mask_repeated if self.use_attn_mask else None,
            **prope_kwargs,
        )

        return action_loss, all_hidden_states

    def get_cognition_embeds(self, B: int):
        if not self.use_cognition_token:
            return None
        assert self.cognition_token is not None
        cognition_embeds = self.cognition_token[None].expand(B, -1, -1)
        return cognition_embeds
    
    def _forward_vlm(self, *args, **kwargs):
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
        loss = {}
        B = input_ids.shape[0]

        state_embeds = None
        if self.use_state:
            state_embeds = self.state_encoder(torch.cat([current_state, current_state_mask.to(current_state.dtype)], dim=1))

        cognition_embeds = None
        cognition_embeds_std = 0
        if self.use_cognition_token:
            cognition_embeds = self.get_cognition_embeds(B)
            cognition_embeds_std = cognition_embeds.to(torch.float32).std()

        state_embeds_for_llm = state_embeds.unsqueeze(1) if self.use_state_in_llm and state_embeds is not None else None

        if self.needs_type_ids:
            assert type_ids is not None, f"pe_type={self.pe_type!r} requires 'type_ids'"

        vlm_out = self._forward_vlm(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            cognition_embeds=cognition_embeds if self.use_cognition_token else None,
            state_embeds=state_embeds_for_llm,
            type_ids=type_ids,
            **kwargs,
        )
        inputs_embeds = vlm_out["inputs_embeds"]
        inputs_masks = vlm_out["attention_mask"]
        type_ids_after = vlm_out["type_ids"]
        outputs = vlm_out["outputs"]
        attention_mask = inputs_masks

        output_hs = outputs.hidden_states[self.vlm_feature_layer]

        metrics = {}
        if self.use_cognition_token:
            metrics['params/cognition_embeds_std'] = cognition_embeds_std.item()
        if self.log_layer_std and global_step is not None and global_step % 100 == 0:
            for i in range(len(outputs.hidden_states)):
                metrics[f"llm/layer_{i}"] = outputs.hidden_states[i].std().item()

        if self.loss_action_weight != 0:
            action_features, action_attention_mask, act_head_type_ids, prope_kwargs = self._build_act_head_inputs(
                hidden=output_hs,
                hidden_mask=inputs_masks,
                vlm_out=vlm_out,
                type_ids_after=type_ids_after,
                state_embeds=state_embeds,
                act_head_extras=[],
                image_types=kwargs.get("image_types", None),
                intrinsic=kwargs.get("intrinsic_normalized", None),
                cam2world=kwargs.get("cam2world", None),
                drop_state=kwargs.get("drop_state", None),
                cast_camera_to_action_dtype=False,
            )
            action_loss, action_hidden_states = self._forward_action_module(
                act_head=self.act_head,
                action_features=action_features,
                action_attention_mask=action_attention_mask,
                action_labels=action_labels,
                action_masks=action_masks,
                global_step=global_step,
                **prope_kwargs,
            )
            if action_hidden_states is not None:
                for i in range(len(action_hidden_states)):
                    metrics[f"act_head/layer_{i}"] = action_hidden_states[i].std().item()
        else:
            action_loss = {
                "loss": torch.tensor(0.0, device=inputs_embeds.device, dtype=torch.float32),
            }

        if mode == "train":
            update_loss(loss, action_loss, "act")
            loss['loss'] = loss['loss_act'] * self.loss_action_weight
        else:
            raise NotImplementedError("Inference mode not supported")

        for k, v in metrics.items():
            if k not in loss:
                loss[k] = v
            else:
                overwatch.warning(f"{k} already in loss dict, will be overwritten")
                        
        return loss

    def _compute_act_head_feature_length(self):
        """Compute the total condition feature length for the action head.

        State embedding is handled separately by DiT's ``use_state`` path.
        """
        return self.action_feature_length + self.learnable_token_count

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
                past_action_window_size=0,
                cfg_type=self.cfg_type,
                class_dropout_prob=class_dropout_prob,
                learn_sigma=False,
                action_feature_length=action_feature_length,
                use_state=self.use_state_in_act_head,
                pe_config=self.pe_config,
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
    
    def get_mask_from_action_space(self, action_space, batch_size, include_progress=True, include_gripper=True, rotation_rep="euler", has_left=True, has_right=True, action_feature_cls=None):
        """
        Get action mask based on action space and rotation representation.

        Args:
            action_space: Type of action space ("camera", "robot", "joint", "camera_joint", "robot_joint"),
                          or "+" joined string for multi-type (e.g. "robot+camera").
            batch_size: Batch size for expanding the mask
            include_progress: Whether to include progress token
            include_gripper: Whether to include gripper actions
            rotation_rep: Rotation representation ("euler", "quat", "6d"), or "+"
                          joined string for multi-type (e.g. "6d+euler").
        """
        # Parse multi-type rotation rep
        rot_type_list = rotation_rep.split("+")

        # Type 0 rotation key (uses existing RIGHT slots)
        key_name = get_rotation_feature_key_name(rot_type_list[0])
        left_rot_key = f"ROBOT_LEFT_ROT_{key_name}"
        right_rot_key = f"ROBOT_RIGHT_ROT_{key_name}"

        # Build action dimension names based on action space (use first element for multi-type)
        base_action_space = action_space.split("+")[0]
        if base_action_space == "camera" or base_action_space == "robot":
            action_dim_names = ["ROBOT_LEFT_TRANS", left_rot_key, "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_TRANS", right_rot_key, "ROBOT_RIGHT_GRIPPER", "PROGRESS"]
        elif base_action_space == "joint":
            action_dim_names = ["ROBOT_LEFT_JOINTS", "ROBOT_RIGHT_JOINTS", "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_GRIPPER", "PROGRESS"]
        elif base_action_space == "camera_joint" or base_action_space == "robot_joint":
            action_dim_names = ["ROBOT_LEFT_TRANS", left_rot_key, "ROBOT_LEFT_GRIPPER", "ROBOT_RIGHT_TRANS", right_rot_key, "ROBOT_RIGHT_GRIPPER", "ROBOT_LEFT_JOINTS", "ROBOT_RIGHT_JOINTS", "PROGRESS"]
        else:
            raise ValueError(f"Unsupported action space: {action_space}")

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
        rtc=None,
        **kwargs,
    ) -> np.ndarray:
        """
        """
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        if isinstance(image, np.ndarray):
            image = self.preprocess_ndarray_image(image)
        B = len(image)

        # Typed PE requires per-image FeatureType. If caller forgot to pass
        # image_types we fall back to a count-based default (1→HEAD,
        # 2→HEAD+RIGHT, 3→HEAD+LEFT+RIGHT) and warn every call so the
        # misconfiguration stays visible until the eval client is fixed.
        if self.needs_type_ids and image_types is None:
            image_types = [self._default_image_types(len(imgs)) for imgs in image]
            overwatch.warning(
                f"pe_type={self.pe_type!r} needs image_types but it was not "
                "provided; falling back to count-based defaults "
                "(1->HEAD, 2->HEAD+RIGHT, 3->HEAD+LEFT+RIGHT). "
                f"Per-sample counts: {[len(imgs) for imgs in image]}"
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

        state_embeds_for_llm = state_embeds.unsqueeze(1) if self.use_state_in_llm and state_embeds is not None else None

        if self.needs_type_ids:
            assert "type_ids" in tokenize_results, \
                f"pe_type={self.pe_type!r} requires the tokenizer to emit 'type_ids'"

        vlm_out = self._forward_vlm(
            cognition_embeds=cognition_embeds if self.use_cognition_token else None,
            state_embeds=state_embeds_for_llm,
            ** tokenize_results,
        )
        inputs_embeds = vlm_out["inputs_embeds"]
        inputs_masks = vlm_out["attention_mask"]
        type_ids_after = vlm_out["type_ids"]
        outputs = vlm_out["outputs"]

        last_hidden = outputs.hidden_states[self.vlm_feature_layer]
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
            hidden_mask=last_attention_mask,
            vlm_out=vlm_out,
            type_ids_after=type_ids_after,
            state_embeds=state_embeds,
            act_head_extras=[],
            image_types=image_types,
            intrinsic=kwargs.get("intrinsic_normalized", None),
            cam2world=kwargs.get("cam2world", None),
            drop_state=kwargs.get("drop_state", None),
            cast_camera_to_action_dtype=True,
        )

        # Replicate for num_samples (1 VLM forward, multiple action head samples)
        if num_samples > 1:
            action_features = action_features.repeat(num_samples, 1, 1)
            action_attention_mask = action_attention_mask.repeat(num_samples, 1) if action_attention_mask.dim() == 2 else action_attention_mask.repeat(num_samples, 1, 1)
            x_mask = x_mask.repeat(num_samples, 1, 1)
            if prope_kwargs:
                if prope_kwargs["intrinsic"] is not None:
                    prope_kwargs["intrinsic"] = prope_kwargs["intrinsic"].repeat(num_samples, *([1] * (prope_kwargs["intrinsic"].dim() - 1)))
                if prope_kwargs["cam2world"] is not None:
                    prope_kwargs["cam2world"] = prope_kwargs["cam2world"].repeat(num_samples, *([1] * (prope_kwargs["cam2world"].dim() - 1)))
                if prope_kwargs["type_ids"] is not None:
                    prope_kwargs["type_ids"] = prope_kwargs["type_ids"].repeat(num_samples, 1)
                if prope_kwargs.get("patch_ij") is not None:
                    prope_kwargs["patch_ij"] = prope_kwargs["patch_ij"].repeat(num_samples, 1, 1)
                    prope_kwargs["patch_hw"] = prope_kwargs["patch_hw"].repeat(num_samples, 1, 1)

        if self.act_head_type == "flow_matching":
            samples = self.act_head.sample(
                action_features,
                chunk_size=self.future_action_window_size+1,
                action_mask=x_mask,
                sample_step=num_ddim_steps,
                cfg_scale=cfg_scale,
                sampler_type=sampler_type,
                rescale_t=rescale_t,
                polynomial_power=polynomial_power,
                start_t=start_t,
                ground_truth_action=None,
                attn_mask=action_attention_mask if self.use_attn_mask else None,
                rtc=rtc,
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
