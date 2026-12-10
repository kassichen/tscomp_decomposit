"""Linear：最简基线（Zeng et al., DLinear 论文里的 Linear 对照）。

每个通道共享一个 L -> H 的线性映射。
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        x = x.permute(0, 2, 1)          # (B, C, L)
        y = self.linear(x)              # (B, C, H)
        return y.permute(0, 2, 1)       # (B, H, C)
