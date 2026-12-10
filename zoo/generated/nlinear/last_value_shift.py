import torch
import torch.nn as nn


class last_value_shift(nn.Module):
    """NLinear 的最后值平移去趋势：减去窗口最后一步的值（detach，不参与梯度）。

    输入 (B, L, C) -> 输出 (B, L, C)，即 x - x[:, -1:, :].detach()。
    同时把平移量保存在 self.last 上，供后续组件加回。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def forward(self, x):
        # x: (B, L, C)
        self.last = x[:, -1:, :].detach()   # (B, 1, C)
        return x - self.last
