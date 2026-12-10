import torch
import torch.nn as nn


class channel_independence(nn.Module):
    """将通道维折进 batch 维，实现通道独立建模。

    输入: (B, L, C) -> 输出: (B*C, L)
    """

    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        b, l, c = x.shape
        return x.permute(0, 2, 1).reshape(b * c, l)
