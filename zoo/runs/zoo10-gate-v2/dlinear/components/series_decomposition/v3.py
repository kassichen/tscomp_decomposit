import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。

    补齐方式与 official 一致：front 补 (k-1)//2 个首值，end 补 k//2 个末值，
    这样对任意 kernel_size（奇/偶）AvgPool1d 输出长度都恰好等于输入长度 L。
    """

    def __init__(self, kernel_size):
        super().__init__()
        kernel_size = int(kernel_size)
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1, got %r" % (kernel_size,))
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        k = self.kernel_size
        front_pad = (k - 1) // 2
        end_pad = k // 2
        front = x[:, 0:1, :].repeat(1, front_pad, 1)
        end = x[:, -1:, :].repeat(1, end_pad, 1)
        x = torch.cat([front, x, end], dim=1)     # (B, L + k - 1, C)
        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
        return x.permute(0, 2, 1)                 # (B, L, C)


class series_decomposition(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。返回 (seasonal, trend)。"""

    def __init__(self, configs):
        super().__init__()
        kernel_size = getattr(configs, "kernel_size", None)
        if kernel_size is None:
            raise ValueError("configs.kernel_size is required for series_decomposition")
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend
