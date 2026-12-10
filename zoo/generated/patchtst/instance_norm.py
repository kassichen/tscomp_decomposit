import torch
import torch.nn as nn


class instance_norm(nn.Module):
    """Instance normalization over the time dimension (Non-stationary Transformer style).

    Input:  (B, L, C)
    Output: (B, L, C)

    Saves the per-sample mean and stdev on the instance so that a later
    de-normalization component can invert the transform.
    """

    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5
        self.means = None
        self.stdev = None

    def forward(self, x):
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        )
        x = x / self.stdev
        return x
