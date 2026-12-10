import torch
import torch.nn as nn


class channel_independence(nn.Module):
    """Channel independence: fold the channel dimension into the batch dimension.

    Input:  (B, L, C)
    Output: (B*C, L)

    Each variable is processed independently with shared weights downstream.
    """

    def __init__(self, configs):
        super().__init__()
        self.enc_in = getattr(configs, 'enc_in', None)

    def forward(self, x):
        # x: (B, L, C) -> (B, C, L) -> (B*C, L)
        B, L, C = x.shape
        x = x.permute(0, 2, 1)
        x = x.reshape(B * C, L)
        return x
