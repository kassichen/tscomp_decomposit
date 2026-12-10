import torch
import torch.nn as nn


class dual_branch_sum(nn.Module):
    """趋势与季节两路预测逐元素相加融合。

    输入形状 (B*C, H) -> 输出形状 (B*C, H)。
    两路预测由装配器通过同名属性注入：self.trend_pred / self.seasonal_pred，
    注入时机为 forward 调用之前（装配器在构造后、前向传播前赋值）。
    本组件无自身参数，state_dict 为空。
    """

    def __init__(self, configs):
        super().__init__()
        # 由装配器注入的两路预测张量（非参数，不进入 state_dict）
        self.trend_pred = None
        self.seasonal_pred = None

    def forward(self, x):
        trend = self.trend_pred
        seasonal = self.seasonal_pred
        if trend is None or seasonal is None:
            raise RuntimeError(
                "dual_branch_sum: trend_pred/seasonal_pred 未注入，"
                "装配器必须在 forward 前设置 self.trend_pred 与 self.seasonal_pred"
            )
        if trend.shape != seasonal.shape:
            raise ValueError(
                "dual_branch_sum: trend_pred 与 seasonal_pred 形状不一致: "
                f"{tuple(trend.shape)} vs {tuple(seasonal.shape)}"
            )
        if trend.shape != x.shape:
            raise ValueError(
                "dual_branch_sum: 注入预测形状与输入 x 形状不一致: "
                f"{tuple(trend.shape)} vs {tuple(x.shape)}"
            )
        return trend + seasonal
