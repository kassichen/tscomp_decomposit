import torch
import torch.nn as nn


class instance_norm(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5
        self.means = None
        self.stdev = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        self.means = x.mean(1, keepdim=True)
        x = x - self.means
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        )
        return x / self.stdev
