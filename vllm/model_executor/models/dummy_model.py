import torch.nn as nn


class DummyModel(nn.Module):
    def __init__(self, config, cache_config=None, quant_config=None):
        super().__init__()
        self.config = config
        self.sampler = nn.Identity()

    def forward(
        self,
        **kwargs,
    ):
        pass

    def compute_logits(self, hidden_states, sampling_metadata):
        pass

    def sample(self, logits, sampling_metadata):
        pass