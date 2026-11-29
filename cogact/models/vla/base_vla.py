from torch import nn

class BaseVLA(nn.Module):
    def __init__(
        self,
        configs,
        **kwargs,
    ):
        super().__init__()
        self.kwargs = kwargs
        self.configs = configs
        self._vlm_frozen = False

    def set_vlm_requires_grad(self, requires_grad: bool) -> None:
        """Set backbone trainability before FSDP wraps its parameters.

        Keep the requested state separately: mixed frozen/trainable FSDP flat
        parameters can expose grad-enabled views of frozen weights in forward.
        """
        self.model.requires_grad_(requires_grad)
        self._vlm_frozen = not requires_grad
    
    @property
    def model(self):
        raise NotImplementedError
        
    @property
    def language_model(self):
        raise NotImplementedError
    
    @property
    def vision_tower(self):
        raise NotImplementedError 
    
    @property
    def word_embedding(self):
        raise NotImplementedError
    
    @property
    def hidden_size(self):
        raise NotImplementedError
    
    @property
    def pad_id(self):
        raise NotImplementedError
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError
    
    def generate(self, *args, **kwargs):
        raise NotImplementedError
    
    @staticmethod
    def get_fsdp_wrap_policy():
        return None
    
    @staticmethod
    def get_grad_checkpointing_policy():
        return None
