import torch
import torch.nn as nn


class channel_independent_reshape(nn.Module):
    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        # x: (B, L, C) -> (B*C, L)
        b, l, c = x.shape
        return x.permute(0, 2, 1).reshape(b * c, l)
