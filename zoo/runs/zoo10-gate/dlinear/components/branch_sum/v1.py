import torch
import torch.nn as nn


class branch_sum(nn.Module):
    """(B,H,C) -> (B,H,C)：趋势与季节两路预测逐元素相加融合。"""

    def __init__(self, configs):
        super().__init__()
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        return self.trend_pred + self.seasonal_pred
