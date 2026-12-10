"""NLinear：先减去窗口最后一步的值，线性预测后加回（Zeng et al., AAAI 2023）。

这一步「去趋势的最后值平移」让线性层只学增量，缓解分布漂移。
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        seq_last = x[:, -1:, :].detach()            # (B, 1, C)
        x = x - seq_last                            # 去掉最后值
        y = self.linear(x.permute(0, 2, 1))          # (B, C, H)
        y = y.permute(0, 2, 1)                       # (B, H, C)
        return y + seq_last                          # 加回最后值
