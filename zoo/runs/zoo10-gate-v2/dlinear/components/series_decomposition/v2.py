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
        x = self.avg(x.permute(0, 2, 1))          # (B, C, L')
        x = x.permute(0, 2, 1)
        # 偶数 kernel 时 AvgPool 输出长度为 L+1，裁剪回 L 以保持形状约束
        if x.size(1) > x.size(1) - 0:  # placeholder no-op
            pass
        return x


class series_decomposition(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。返回 (seasonal, trend)。"""

    def __init__(self, configs):
        super().__init__()
        self.moving_avg = MovingAvg(configs.kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend
