"""Validate model/collator/dataset sequence lengths before training starts."""


def validate_training_action_layout(configs):
    total = configs["action_chunk_size"]
    prefix = configs.get("vla_prepend_rows", 0)
    for name, value, minimum in (
        ("action_chunk_size", total, 1),
        ("vla_prepend_rows", prefix, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    robot = configs.get("robot_action_chunk_size", total - prefix)
    if type(robot) is not int or robot < 1:
        raise ValueError(f"robot_action_chunk_size must be a positive integer, got {robot!r}")
    if total != prefix + robot:
        raise ValueError("action_chunk_size must equal vla_prepend_rows + robot_action_chunk_size")
    if configs["model"]["action_chunk_size"] != total:
        raise ValueError("model.action_chunk_size must equal action_chunk_size")
    dataset = configs["train_dataset"]
    collator = dataset["collator"]
    if collator.get("vla_prepend_rows", 0) != prefix:
        raise ValueError("train_dataset.collator.vla_prepend_rows must equal vla_prepend_rows")
    if prefix and collator["class"] != "PaddedCollatorForCotrainV2":
        raise ValueError("vla_prepend_rows requires PaddedCollatorForCotrainV2")
    if dataset["frame_dataset"]["action_chunk_size"] != robot:
        raise ValueError("frame_dataset.action_chunk_size must equal robot_action_chunk_size")
    for name, params in dataset["datasets_params"].items():
        if params.get("action_chunk_size", robot) != robot:
            raise ValueError(f"datasets_params.{name}.action_chunk_size must equal robot_action_chunk_size")
    # The existing sampler counts from sequence row zero, not the robot start.
    # Do not silently truncate all robot supervision when a sampled L < prefix.
    flow = configs["model"]["act_head"].get("flow_matching_config", {})
    if prefix and flow.get("random_chunk", {}).get("enabled", False):
        raise ValueError("random_chunk is not supported with vla_prepend_rows; set enabled=false")
