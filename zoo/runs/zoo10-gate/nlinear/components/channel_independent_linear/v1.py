import torch
import torch.nn as nn


class channel_independent_linear(nn.Module):
    """通道独立线性预测：把通道折进 batch 维，用共享线性层对每个通道单独做时间维线性映射。

    输入: (B, L, C) -> 输出: (B*C, H)
    """

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        B, L, C = x.shape
        # (B, L, C) -> (B, C, L) -> (B*C, L)
        x = x.permute(0, 2, 1).reshape(B * C, L)
        y = self.linear(x)  # (B*C, H)
        return y
