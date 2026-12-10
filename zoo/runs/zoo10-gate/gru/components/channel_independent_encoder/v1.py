import torch
import torch.nn as nn


class channel_independent_encoder(nn.Module):
    """将通道维折入 batch，使每个变量独立建模。

    输入: (B, L, C) -> 输出: (B*C, L)
    """

    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        b, l, c = x.shape
        return x.permute(0, 2, 1).reshape(b * c, l)
