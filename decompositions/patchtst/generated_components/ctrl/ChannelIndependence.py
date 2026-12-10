import torch
import torch.nn as nn


class ChannelIndependence(nn.Module):
    """Channel independence: transpose [B, L, C] -> [B, C, L] and flatten
    batch and variable dims into a single batch of size B*C, so each
    variable (channel) is processed independently.

    Input:  (B, L, C)
    Output: (B*C, L)
    """

    def __init__(self, configs=None):
        super().__init__()
        self.configs = configs

    def forward(self, x):
        # x: [B, L, C]
        x = x.permute(0, 2, 1)  # [B, C, L]
        B, C, L = x.shape
        x = x.reshape(B * C, L)  # [B*C, L]
        return x
