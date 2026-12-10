import torch
import torch.nn as nn


class trend_linear_head(nn.Module):
    """对趋势分量按通道共享权重做线性映射：(B*C, L) -> (B*C, H)。"""

    def __init__(self, configs):
        super().__init__()
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L) -> (B*C, H)
        return self.linear_trend(x)
