"""Normalization 组件 —— 槽位：normalization / reverse_norm（无 affine RevIN）。

对齐原模型 models/PatchTST.py:Model.forecast 内联标准化（Non-stationary Transformer）：
    means = x.mean(1, keepdim=True).detach()
    stdev = sqrt(var(x, dim=1, unbiased=False) + 1e-5)
    x = (x - means) / stdev
反标准化（denorm）逐位对齐 forecast 尾部 `dec_out * stdev + means`。
无学习参数，故无需权重映射。
"""

import torch
import torch.nn as nn


class Normalization(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.means = None   # (B,1,C)
        self.stdev = None   # (B,1,C)

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)
        x = x / self.stdev
        return x

    def denorm(self, x: torch.Tensor, horizon: int) -> torch.Tensor:
        # x: (B, H, C) —— 反标准化用首个时间步的统计量广播到 horizon
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, horizon, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, horizon, 1)
        x = x * stdev
        x = x + means
        return x

    def forward(self, x: torch.Tensor, mode: str = "norm", horizon: int = None):
        if mode == "norm":
            return self.norm(x)
        if mode == "denorm":
            return self.denorm(x, horizon)
        raise ValueError(f"mode 必须为 norm/denorm，得到 {mode}")
