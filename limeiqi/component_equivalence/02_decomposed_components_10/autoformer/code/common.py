import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class SeriesDecompositionMulti(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.decompositions = nn.ModuleList(
            [SeriesDecomposition(kernel) for kernel in kernel_size]
        )

    def forward(self, x):
        seasonal = []
        trends = []
        for decomposition in self.decompositions:
            seasonal_part, trend = decomposition(x)
            seasonal.append(seasonal_part)
            trends.append(trend)
        return sum(seasonal) / len(seasonal), sum(trends) / len(trends)


class MyLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layernorm = nn.LayerNorm(channels)

    def forward(self, x):
        x_hat = self.layernorm(x)
        bias = torch.mean(x_hat, dim=1, keepdim=True)
        return x_hat - bias
