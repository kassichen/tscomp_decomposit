import torch
import torch.nn as nn


class branch_sum(nn.Module):
    """(B,H,C) -> (B,H,C)：趋势与季节两路预测逐元素相加融合。

    该组件本身不含可训练参数，仅做逐元素相加。两路预测由装配器通过
    provides/consumes 机制注入到实例属性上：
      - self.trend_pred    : (B,H,C) 趋势分支预测
      - self.seasonal_pred : (B,H,C) 季节分支预测
    forward 的输入 x 作为兜底：若两路属性均未注入，则直接返回 x。
    """

    def __init__(self, configs):
        super().__init__()
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        trend = self.trend_pred
        seasonal = self.seasonal_pred
        if trend is None and seasonal is None:
            return x
        if trend is None:
            return seasonal
        if seasonal is None:
            return trend
        return trend + seasonal
