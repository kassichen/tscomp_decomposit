import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。"""

    def __init__(self, kernel_size):
        super().__init__()
        kernel_size = int(kernel_size)
        assert kernel_size > 0, "kernel_size must be positive"
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric edge padding"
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
    """趋势 = 移动平均；季节 = 原序列 - 趋势。输出趋势，季节走状态交接。"""

    def __init__(self, configs):
        super().__init__()
        assert hasattr(configs, "kernel_size"), "configs must provide kernel_size"
        self.moving_avg = MovingAvg(configs.kernel_size)
        self.seasonal = None

    def forward(self, x):
        trend = self.moving_avg(x)
        self.seasonal = x - trend
        return trend
