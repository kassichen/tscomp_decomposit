import torch
import torch.nn as nn


class channel_independence(nn.Module):
    """Channel independence: fold the variate dimension into the batch dimension.

    Input:  (B, L, C)
    Output: (B*C, L)

    This module has no learnable parameters; it only performs a permute and a
    reshape so that all channels share the same (channel-independent) weights.
    """

    def __init__(self, configs):
        super().__init__()
        self.configs = configs

    def forward(self, x):
        # x: (B, L, C) -> (B, C, L) -> (B*C, L)
        x = x.permute(0, 2, 1)
        x = x.reshape(-1, x.shape[-1])
        return x
