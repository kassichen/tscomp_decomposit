import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。

    官方实现：
        front = x[:, 0:1, :].repeat(1, (k-1)//2, 1)
        end   = x[:, -1:, :].repeat(1, (k-1)//2, 1)
        x = cat([front, x, end], dim=1)
        x = AvgPool1d(k, stride=1, padding=0)(x.permute(0,2,1))
    当 k 为偶数时，官方输出时间维为 L-1（这是官方实现的既有行为）。
    为满足本组件声明的 (B,L,C)->(B,L,C) 形状约束，这里在偶数核时额外补 1 个
    边缘值，使总长恰为 L+k-1，AvgPool1d 输出长度回到 L。
    """

    def __init__(self, kernel_size):
        super().__init__()
        kernel_size = int(kernel_size)
        assert kernel_size > 0, "kernel_size must be positive"
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, L, C)
        k = self.kernel_size
        pad = (k - 1) // 2
        # 偶数核时多补 1 个，保证总长 = L + k - 1，AvgPool1d 输出长度 = L
        extra = 1 if (k % 2 == 0) else 0
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad + extra, 1)
        x = torch.cat([front, x, end], dim=1)     # (B, L + k - 1, C)
        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
        return x.permute(0, 2, 1)


class series_decomposition(nn.Module):
    """趋势 = 移动平均；季节 = 原序列 - 趋势。

    输入 (B, L, C)，输出 (B, L, C) 的季节分量；趋势分量作为第二个返回值给出，
    避免使用实例属性保存中间量带来的重入/并发覆盖问题。
    """

    def __init__(self, configs):
        super().__init__()
        assert hasattr(configs, "kernel_size"), "configs must provide kernel_size"
        self.moving_avg = MovingAvg(configs.kernel_size)

    def forward(self, x):
        # x: (B, L, C)
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend
