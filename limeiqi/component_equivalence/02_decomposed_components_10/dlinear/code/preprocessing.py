import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    """Moving-average trend extraction equivalent to the source implementation."""

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, L, C], got {tuple(x.shape)}")
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be positive")

        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        padded = torch.cat([front, x, end], dim=1)
        smoothed = self.avg(padded.permute(0, 2, 1))
        return smoothed.permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    """Split a sequence into a moving-average trend and seasonal residual."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x: torch.Tensor):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class Preprocessing(nn.Module):
    """Fixed preprocessing slot implementing DLinear series decomposition."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.decomposition = SeriesDecomposition(self.kernel_size)

    def forward(self, projected_x: torch.Tensor):
        if projected_x.ndim != 3:
            raise ValueError(
                "Expected projected_x with shape [B, L, enc_in], "
                f"got {tuple(projected_x.shape)}"
            )
        seasonal, trend = self.decomposition(projected_x)
        return seasonal, trend
