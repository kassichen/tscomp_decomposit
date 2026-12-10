import torch
import torch.nn as nn


class linear_trend(nn.Module):
    """趋势分量按通道独立线性映射：(B, L, C) -> (B, H, C)。"""

    def __init__(self, configs):
        super().__init__()
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        out = self.linear_trend(x.permute(0, 2, 1))  # (B, C, H)
        return out.permute(0, 2, 1)                  # (B, H, C)
