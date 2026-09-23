import numpy as np
from PIL import Image

import torch
from cogact.datasets.utils.action_feature import ActionFeature
from cogact.overwatch import initialize_overwatch

overwatch = initialize_overwatch(__name__)



class BasePostProcessor:
    def __init__(self):
        pass
    
    def process(self, sample):
        raise NotImplementedError("Post processor must implement the process method.")
    
def image_preprocess(image_np):
    if image_np.dtype == np.uint8:
        image = Image.fromarray(image_np)            
        return image
    else:
        return image_np

class LightPostProcessor(BasePostProcessor):
    TENSOR_FIELD_SPECS = {
        "action_list": ("action_labels", torch.float32),
        "action_list_mask": ("action_masks", torch.bool),
        "state_list": ("current_state", torch.float32),
        "state_list_mask": ("current_state_mask", torch.bool),
        "drop_state": ("drop_state", torch.bool),
        "intrinsic": ("intrinsics", torch.float32),
        "extrinsic": ("extrinsic", torch.float32),
        "intrinsic_normalized": ("intrinsic_normalized", torch.float32),
        "cam2world": ("cam2world", torch.float32),
    }
    def __init__(self, processor, dataset_name="", instruction_lower=False, **kwargs):
        super().__init__()
        self.dataset_name = dataset_name
        self.instruction_lower = instruction_lower
        overwatch.info(f"Unimplemented image augmentation in LightPostProcessor: {kwargs}")
    
    def process(self, data):
        lang = data["instruction"]
        if not isinstance(lang, str):
            lang = lang.decode('utf8')
        if self.instruction_lower:
            lang = lang.lower()

        image_list = [image_preprocess(img) for img in data["image_list"]]
        image_types = list(data["image_types"]) if "image_types" in data else None
        assert data["action_list"].shape[1] == ActionFeature.ALL_FEATURES[1]

        return_dict = dict(
            instruction=lang,
            image_list=image_list,
            dataset_name=self.dataset_name,
        )
        if image_types:
            return_dict["image_types"] = image_types
        if "task_name" in data:
            return_dict["task_name"] = data["task_name"]
        if "is_vla" in data:
            return_dict["is_vla"] = bool(data["is_vla"])
        # Visualization side-channel; not a stackable tensor, so forwarded by hand.
        if "vis_data" in data:
            return_dict["vis_data"] = data["vis_data"]
        
        for data_key, (return_key, dtype) in self.TENSOR_FIELD_SPECS.items():
            if data_key in data:
                return_dict[return_key] = torch.tensor(np.asarray(data[data_key]), dtype=dtype)
        
        return return_dict
