"""DLinear：序列分解 + 趋势/季节两路线性预测（Zeng et al., AAAI 2023）。

与官方实现的差别：official 的 individual 分支按通道各有一套权重，这里用共享
权重（等价于官方的 shared-weights 配置），以便和 Linear 基线直接对照。
"""

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。"""

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x = torch.cat([front, x, end], dim=1)     # (B, L+2*pad, C)
        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
        return x.permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。"""

    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.decompsition = SeriesDecomp(configs.kernel_size)
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)
        self.linear_seasonal = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        seasonal, trend = self.decompsition(x)      # 各 (B, L, C)
        trend_out = self.linear_trend(trend.permute(0, 2, 1))        # (B, C, H)
        seasonal_out = self.linear_seasonal(seasonal.permute(0, 2, 1))
        out = trend_out + seasonal_out
        return out.permute(0, 2, 1)                 # (B, H, C)
