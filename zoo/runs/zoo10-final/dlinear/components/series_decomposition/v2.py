import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。"""

    def __init__(self, kernel_size):
        super().__init__()
        kernel_size = int(kernel_size)
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1, got %r" % (kernel_size,))
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        if x.dim() != 3:
            raise ValueError("MovingAvg expects a 3D tensor (B, L, C), got %dD" % x.dim())
        k = self.kernel_size
        if k == 1:
            return x
        # 与官方一致：两侧各补 (k-1)//2，偶数 kernel 时右侧多补 1，保证输出长度 == L
        pad_left = (k - 1) // 2
        pad_right = k - 1 - pad_left
        # F.pad 的 replicate 模式在时间维两端复制边缘值
        x = F.pad(x, (0, 0, pad_left, pad_right), mode="replicate")  # (B, L+k-1, C)
        x = self.avg(x.permute(0, 2, 1))                              # (B, C, L)
        return x.permute(0, 2, 1)


class series_decomposition(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。输出趋势，季节走状态交接。"""

    def __init__(self, configs):
        super().__init__()
        kernel_size = configs["kernel_size"] if isinstance(configs, dict) else configs.kernel_size
        self.moving_avg = MovingAvg(kernel_size)
        self.seasonal = None

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError("series_decomposition expects a 3D tensor (B, L, C), got %dD" % x.dim())
        trend = self.moving_avg(x)
        self.seasonal = x - trend
        return trend
