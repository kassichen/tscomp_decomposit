import torch
import torch.nn as nn


class instance_denorm(nn.Module):
    def __init__(self, configs=None):
        super().__init__()
        self.mean = None
        self.stdev = None

    def set_statistics(self, mean, stdev):
        # Keep the same shape as PatchTST: [B, 1, C] if possible
        if mean.dim() == 2:
            mean = mean.unsqueeze(1)
        if stdev.dim() == 2:
            stdev = stdev.unsqueeze(1)
        self.mean = mean.detach()
        self.stdev = stdev.detach()

    def forward(self, x):
        if self.mean is None or self.stdev is None:
            raise RuntimeError('instance_denorm: statistics not set')
        return x * self.stdev + self.mean
