import torch
import torch.nn as nn


class dual_branch_sum(nn.Module):
    """趋势与季节两路预测逐元素相加融合。

    输入形状 (B*C, H) -> 输出形状 (B*C, H)。

    本组件无内部参数（state_dict 为空）。两路预测由装配器通过同名属性注入：
    self.trend_pred / self.seasonal_pred，均为形状 (B*C, H) 的张量。

    契约：
      - 装配器必须在调用 forward 之前，将形状为 (B*C, H) 的张量分别赋给
        self.trend_pred 与 self.seasonal_pred。
      - forward 的输入 x 仅用于形状校验（必须与两路预测形状一致），
        不参与数值计算。
      - 输出形状严格等于输入形状 (B*C, H)。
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
                "dual_branch_sum: trend_pred / seasonal_pred 未注入，"
                "装配器需在 forward 前设置这两个属性。"
            )
        if trend.shape != seasonal.shape:
            raise ValueError(
                "dual_branch_sum: trend_pred 与 seasonal_pred 形状不一致: "
                f"{tuple(trend.shape)} vs {tuple(seasonal.shape)}"
            )
        if x.shape != trend.shape:
            raise ValueError(
                "dual_branch_sum: 输入 x 形状与两路预测不一致: "
                f"{tuple(x.shape)} vs {tuple(trend.shape)}"
            )
        out = trend + seasonal
        if out.shape != x.shape:
            raise ValueError(
                "dual_branch_sum: 输出形状偏离声明约束 (B*C,H): "
                f"{tuple(out.shape)} vs {tuple(x.shape)}"
            )
        return out
