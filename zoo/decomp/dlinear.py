"""DLinear 的参考拆解：分解组件 + 趋势头 + 季节头（季节头用状态总线取趋势预测）。

forward: 分解(趋势/季节) -> 两路 Linear(L->H) -> 相加
- SeriesDecomp 输出趋势，把季节分量挂到实例属性 seasonal（provides）
- TrendHead 吃趋势，产出趋势预测（provides trend_pred）
- SeasonalHead 用状态里的 seasonal + trend_pred，算季节预测并与趋势预测相加
"""

import torch
import torch.nn as nn

from zoo.models.dlinear import MovingAvg
from zoo.runner import Seg

NAME = "DLinear"
MODEL_MODULE = "zoo.models.dlinear"
SOURCE = "zoo/models/dlinear.py"


class SeriesDecomp(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。输出趋势，季节走状态交接。"""

    def __init__(self, configs):
        super().__init__()
        self.moving_avg = MovingAvg(configs.kernel_size)
        self.seasonal = None

    def forward(self, x):
        trend = self.moving_avg(x)
        self.seasonal = x - trend
        return trend


class TrendHead(nn.Module):
    """(B,L,C) -> (B,H,C)：趋势分量线性预测。"""

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)
        self.trend_pred = None

    def forward(self, x):
        self.trend_pred = self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.trend_pred


class SeasonalHead(nn.Module):
    """(B,H,C) -> (B,H,C)：季节分量线性预测 + 与趋势预测相加。"""

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)
        self.seasonal = None       # 由装配器按 provides/consumes 注入
        self.trend_pred = None

    def forward(self, x):
        out = self.linear(self.seasonal.permute(0, 2, 1)).permute(0, 2, 1)
        return self.trend_pred + out


COMPONENTS = {
    "SeriesDecomp": SeriesDecomp,
    "TrendHead": TrendHead,
    "SeasonalHead": SeasonalHead,
}

SEGMENTS = [
    Seg("series decomposition", "decomposition", "SeriesDecomp", "(B,L,C)->(B,L,C)",
        provides=["seasonal"]),
    Seg("trend linear", "output_head", "TrendHead", "(B,L,C)->(B,H,C)",
        provides=["trend_pred"]),
    Seg("seasonal linear + add", "attention_fusion", "SeasonalHead", "(B,H,C)->(B,H,C)",
        consumes=["seasonal", "trend_pred"]),
]

WEIGHT_MAP = {
    "SeriesDecomp": {},
    "TrendHead": {"linear_trend.weight": "linear.weight", "linear_trend.bias": "linear.bias"},
    "SeasonalHead": {"linear_seasonal.weight": "linear.weight",
                     "linear_seasonal.bias": "linear.bias"},
}

HOOKS = {}
