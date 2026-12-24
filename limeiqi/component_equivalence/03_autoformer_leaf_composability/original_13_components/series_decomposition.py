"""Autoformer series decomposition.

Source: layers/Autoformer_EncDec.py, classes moving_avg and series_decomp.
Input: x with shape (B, L, C). Output: (seasonal, trend), each (B, L, C).
No adapter is used.
"""
import torch
import torch.nn as nn


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size, **kwargs):
        super().__init__()
        self.kernel_size = kernel_size
        self.moving_avg = _MovingAverage(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        seasonal = x - moving_mean
        return seasonal, moving_mean


class _MovingAverage(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)
