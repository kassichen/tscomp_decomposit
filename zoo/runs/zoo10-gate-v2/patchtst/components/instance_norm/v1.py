import torch
import torch.nn as nn


class instance_norm(nn.Module):
    """Instance normalization (RevIN-style) matching PatchTST's inline normalization.

    Input:  (B, L, C)
    Output: (B, L, C)

    Saves per-sample mean and stdev on the instance so a later de-normalization
    component can reuse them (self.means, self.stdev).
    """

    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: (B, L, C)
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        )
        x = x / self.stdev
        return x
