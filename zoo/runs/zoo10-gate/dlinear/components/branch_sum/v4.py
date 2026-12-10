import torch
import torch.nn as nn


class branch_sum(nn.Module):
    """(B,H,C) -> (B,H,C)：趋势与季节两路预测逐元素相加融合。

    该组件无可训练参数。两路预测由装配器通过 provides/consumes 机制注入到
    实例属性上：
      - self.trend_pred    : (B,H,C) 趋势分支预测
      - self.seasonal_pred : (B,H,C) 季节分支预测

    forward 的输入 x 仅用于形状校验与占位契约；两路预测必须由装配器注入，
    缺失时直接报错，避免静默产生错误结果。
    """

    def __init__(self, configs):
        super().__init__()
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        trend = self.trend_pred
        seasonal = self.seasonal_pred

        if trend is None or seasonal is None:
            raise RuntimeError(
                "branch_sum: 需要装配器注入 trend_pred 与 seasonal_pred，"
                "当前 trend_pred={}, seasonal_pred={}".format(
                    trend is not None, seasonal is not None
                )
            )

        if trend.shape != seasonal.shape:
            raise ValueError(
                "branch_sum: trend_pred shape {} 与 seasonal_pred shape {} 不一致"
                .format(tuple(trend.shape), tuple(seasonal.shape))
            )
        if trend.shape != x.shape:
            raise ValueError(
                "branch_sum: 融合分支 shape {} 与输入 x shape {} 不一致"
                .format(tuple(trend.shape), tuple(x.shape))
            )

        return trend + seasonal
