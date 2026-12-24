import torch.nn as nn

class Decoder(nn.Module):
    """No-op decoder: identity pass-through."""
    def __init__(self, configs=None):
        super().__init__()
        self.configs = configs

    def forward(self, x):
        # x: (B, C, d) -> (B, C, d) unchanged
        return x
