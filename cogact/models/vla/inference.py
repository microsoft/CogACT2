"""CogACT2 inference with sampling presets and first-frame conditioning."""

from cogact.datasets.utils.action_feature import ActionFeature
from cogact.models import vl_encoder
from cogact.models.policy_head.inference import FlowModel, build_inference_net
from cogact.models.vla import CogACT2 as SharedCogACT2


def _first_frame_config(options):
    config = {"enable": False, "mode": "prepend", "t": -2}
    config.update(options or {})
    # Released checkpoints still contain settings for the old server cache.
    config.pop("cache_size", None)
    config.pop("max_sessions", None)
    unknown = config.keys() - {"enable", "mode", "t"}
    if unknown:
        raise ValueError(f"Unknown first_frame option(s): {sorted(unknown)}")
    if not isinstance(config["enable"], bool):
        raise ValueError("first_frame.enable must be a boolean")
    if config["mode"] != "prepend":
        raise ValueError("first_frame.mode must be prepend")
    if type(config["t"]) is not int and config["t"] != "relative":
        raise ValueError("first_frame.t must be an integer or 'relative'")
    return config


class CogACT2(SharedCogACT2):
    def __init__(self, configs, **kwargs):
        self.first_frame = _first_frame_config(configs.get("first_frame"))
        head = configs["act_head"]
        state = configs["state_encoder"]
        repeats = configs.get("action_repeat_factor", 1)
        if type(repeats) is not int or repeats != 1:
            raise ValueError("DiT requires action_repeat_factor=1")
        if head["position_embedding"]["pe_type"] != "hwt_rope":
            raise ValueError("CogACT2 inference requires pe_type='hwt_rope'")
        layer = configs.get("vlm_feature_layer", -1)
        if type(layer) is not int or layer != -1 or configs.get("learnable_token_count", 0) != 0:
            raise ValueError("CogACT2 inference requires vlm_feature_layer=-1 and learnable_token_count=0")
        if not state.get("use_state_in_act_head", True) or state.get("set_state_to_zero"):
            raise ValueError("CogACT2 inference requires use_state_in_act_head=True and set_state_to_zero=False")
        if configs.get("use_prenorm_feature") or configs.get("use_cognition_token"):
            raise ValueError("CogACT2 inference requires post-norm VLM features without cognition tokens")
        if state.get("use_state_in_llm") or head.get("only_use_cognition_token_as_input"):
            raise ValueError("The shared CogACT VL encoder accepts image and text tokens only")
        for name, encoder in (configs.get("extra_encoders") or {}).items():
            if not encoder.get("enabled"):
                continue
            if name not in ("fov", "history_state"):
                raise ValueError(f"Unsupported inference extra encoder {name!r}. Expected fov or history_state.")
            if encoder.get("inject_to", "act_head") != "act_head":
                raise ValueError(f"Extra encoder {name!r} must target the action head")
        for encoder in configs["vl_encoders"]:
            name = encoder["name"]
            if self.first_frame["enable"] and name != "Qwen35VLEncoder":
                raise ValueError("first_frame currently requires a Qwen VL encoder")
            if name not in vl_encoder.__all__:
                raise ValueError(f"Unsupported CogACT VL encoder {name!r}. Available encoders: {vl_encoder.__all__}")

        super().__init__(configs, **kwargs)

    def _init_head(self, future_action_window_size, action_feature_length):
        """Use the sampling head with condition trimming and first-frame RoPE."""
        head = self.configs["act_head"]
        self.act_head_type = head["type"]
        self.cfg_type = head.get("cfg_type", "learnable_token")
        self.use_attn_mask = head.get("use_attn_mask", True)
        if self.act_head_type != "flow_matching":
            raise ValueError(f"Unsupported act_head type: {self.act_head_type}")
        if self.cfg_type == "attn_mask" and not self.use_attn_mask:
            raise ValueError("act_head.cfg_type='attn_mask' requires act_head.use_attn_mask=True")
        options = dict(head["flow_matching_config"])
        dropout = options.pop("class_dropout_prob", 0.1)
        action_dim = ActionFeature.ALL_FEATURES[1]
        net = build_inference_net(
            options.pop("net"), first_frame=self.first_frame, token_size=self.hidden_size, action_dim=action_dim,
            future_action_window_size=future_action_window_size, action_feature_length=action_feature_length,
            cfg_type=self.cfg_type, class_dropout_prob=dropout,
            pe_config=self.pe_config,
            auxiliary_condition_dim=self.auxiliary_condition_dim,
        )
        return FlowModel(
            net=net, in_channels=action_dim, future_action_window_size=future_action_window_size,
            rotation_type=self.configs["rotation_type"], cfg_type=self.cfg_type, class_dropout_prob=dropout,
            **options,
        )

    def _build_act_head_inputs(self, *, hidden_mask, **kwargs):
        if self.first_frame["enable"] and (hidden_mask.sum(1) > self.action_feature_length).any():
            raise ValueError("First-frame conditioning exceeds action_feature_length; increase the token budget")
        return super()._build_act_head_inputs(hidden_mask=hidden_mask, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Use predict_action_batch() for inference or cogact.models.vla.CogACT2 for training.")
