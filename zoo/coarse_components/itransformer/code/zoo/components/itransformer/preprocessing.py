import torch.nn as nn

class Preprocessing(nn.Module):
    """No-op preprocessing: identity pass-through."""
    def __init__(self, configs=None):
        super().__init__()
        self.configs = configs

    def forward(self, x):
        # x: (B, L, C) -> (B, L, C) unchanged
        return x
