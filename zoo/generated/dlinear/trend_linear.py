import torch
import torch.nn as nn


class trend_linear(nn.Module):
    """(B,L,C) -> (B,H,C)：沿时间维线性映射趋势分量，通道共享权重。"""

    def __init__(self, configs):
        super().__init__()
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        out = self.linear_trend(x.permute(0, 2, 1))  # (B, C, H)
        return out.permute(0, 2, 1)                  # (B, H, C)
