import torch
import torch.nn as nn


class trend_linear_head(nn.Module):
    """趋势分量线性预测头：(B*C, L) -> (B*C, H)。

    对趋势分量按通道独立做线性映射，输出 H 步趋势预测。
    内部参数命名与形状对齐原模型 linear_trend.weight / linear_trend.bias。
    """

    def __init__(self, configs):
        super().__init__()
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L) -> (B*C, H)
        return self.linear_trend(x)
