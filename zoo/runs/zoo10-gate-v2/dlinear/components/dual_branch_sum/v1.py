import torch
import torch.nn as nn


class dual_branch_sum(nn.Module):
    """趋势与季节两路预测逐元素相加融合。

    输入形状 (B*C, H) -> 输出形状 (B*C, H)。
    两路预测由装配器通过同名属性注入：self.trend_pred / self.seasonal_pred。
    本组件无内部参数。
    """

    def __init__(self, configs):
        super().__init__()
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        trend = self.trend_pred if self.trend_pred is not None else x
        seasonal = self.seasonal_pred if self.seasonal_pred is not None else x
        return trend + seasonal
