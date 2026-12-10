import torch
import torch.nn as nn


class branch_sum(nn.Module):
    """(B,H,C) -> (B,H,C)：趋势与季节两路预测逐元素相加融合。

    该组件无可训练参数。两路预测由装配器通过 provides/consumes 机制注入到
    实例属性上：
      - self.trend_pred    : (B,H,C) 趋势分支预测
      - self.seasonal_pred : (B,H,C) 季节分支预测

    forward 的输入 x 参与融合：当某一路未注入时，用 x 作为该路的占位，
    保证输出始终为 (B,H,C) 且与输入契约一致。
    """

    def __init__(self, configs):
        super().__init__()
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        trend = self.trend_pred
        seasonal = self.seasonal_pred

        # 未注入的分支用输入 x 占位，保证两路都参与融合
        if trend is None:
            trend = x
        if seasonal is None:
            seasonal = x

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
