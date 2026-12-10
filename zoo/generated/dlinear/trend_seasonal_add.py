import torch
import torch.nn as nn


class trend_seasonal_add(nn.Module):
    """趋势与季节两路预测逐元素相加融合。

    输入形状 (B*C, H) -> 输出形状 (B*C, H)。
    语义：输入 x 为趋势路预测（trend_pred），季节路预测由外部注入到
    self.seasonal_pred（形状与 x 一致，均为 (B*C, H)）。
    融合结果 = x + seasonal_pred。
    本组件无自身参数（state_dict 为空）。
    """

    def __init__(self, configs):
        super().__init__()
        self.seasonal_pred = None

    def forward(self, x):
        if self.seasonal_pred is None:
            raise RuntimeError(
                "trend_seasonal_add: seasonal_pred 未注入，"
                "请在 forward 前设置 self.seasonal_pred。"
            )
        seasonal = self.seasonal_pred
        if seasonal.shape != x.shape:
            raise ValueError(
                "trend_seasonal_add: 形状不匹配，期望 seasonal_pred 与 x 均为 "
                f"{tuple(x.shape)}，实际 seasonal_pred={tuple(seasonal.shape)}"
            )
        if seasonal.device != x.device or seasonal.dtype != x.dtype:
            seasonal = seasonal.to(device=x.device, dtype=x.dtype)
        return x + seasonal
