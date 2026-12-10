import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。

    支持任意 kernel_size：总补齐长度取 kernel_size - 1，使 AvgPool1d 输出长度保持为 L。
    奇数 kernel 时左右各补 (k-1)//2；偶数 kernel 时左补 (k-1)//2、右补 k//2，
    保证输出长度严格等于输入长度 L。
    """

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        k = self.kernel_size
        pad_left = (k - 1) // 2
        pad_right = k - 1 - pad_left
        front = x[:, 0:1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        x = torch.cat([front, x, end], dim=1)     # (B, L+k-1, C)
        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
        return x.permute(0, 2, 1)


class series_decomp(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。

    输出 (seasonal, trend)，两者形状均为 (B, L, C)。
    """

    def __init__(self, configs):
        super().__init__()
        self.moving_avg = MovingAvg(configs.kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend
