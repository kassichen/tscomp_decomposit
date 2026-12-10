import torch
import torch.nn as nn


class linear_forecast_head(nn.Module):
    """(B*C, L) -> (B*C, H)：每通道共享的 L->H 线性映射。"""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L)
        return self.linear(x)  # (B*C, H)
