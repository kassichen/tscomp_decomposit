import torch
import torch.nn as nn


class channel_independent_linear(nn.Module):
    """共享线性层：将每个通道的 L 步历史映射为 H 步预测。

    输入: (B, L, C) 或 (B*C, L)
    输出: (B, H, C) 或 (B*C, H)
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        if x.dim() == 3:
            # (B, L, C) -> (B, C, L) -> (B, C, H) -> (B, H, C)
            x = x.permute(0, 2, 1)
            y = self.linear(x)
            return y.permute(0, 2, 1)
        # (B*C, L) -> (B*C, H)
        return self.linear(x)
