"""Autoformer seasonal LayerNorm.

Source: layers/Autoformer_EncDec.py, my_Layernorm.
Input: x (B,L,d_model). Output: (B,L,d_model).
No adapter is used.
"""
import torch
import torch.nn as nn


class SeasonalLayerNorm(nn.Module):
    def __init__(self, channels, **kwargs):
        super().__init__()
        self.layernorm = nn.LayerNorm(channels)

    def forward(self, x):
        x_hat = self.layernorm(x)
        bias = torch.mean(x_hat, dim=1).unsqueeze(1).repeat(1, x.shape[1], 1)
        return x_hat - bias
