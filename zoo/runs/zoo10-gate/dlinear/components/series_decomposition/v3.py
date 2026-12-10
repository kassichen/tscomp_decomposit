import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。"""

    def __init__(self, kernel_size):
        super().__init__()
        kernel_size = int(kernel_size)
        assert kernel_size > 0, "kernel_size must be positive"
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


class series_decomposition(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。

    输入 (B, L, C)，输出 (B, L, C) 的季节分量；趋势分量保存在 self.trend 上，
    供下游组件按需读取（与参考实现的槽位约定一致）。
    """

    def __init__(self, configs):
        super().__init__()
        assert hasattr(configs, "kernel_size"), "configs must provide kernel_size"
        self.moving_avg = MovingAvg(configs.kernel_size)
        self.trend = None

    def forward(self, x):
        # x: (B, L, C)
        trend = self.moving_avg(x)
        seasonal = x - trend
        self.trend = trend
        return seasonal
