import torch
import torch.nn as nn


class ReverseInstanceNorm(nn.Module):
    """Reverse instance normalization (de-normalization) for PatchTST.

    Applies the inverse of instance normalization to the model output using
    the mean and standard deviation computed from the input window.

    Inputs:
        x:      (B, H, C) normalized prediction tensor
        x_enc:  (B, L, C) original (unnormalized) input window
    Output:
        (B, H, C) de-normalized prediction tensor
    """

    def __init__(self, configs=None):
        super().__init__()
        self.configs = configs
        self.eps = 1e-5

    def forward(self, x, x_enc):
        # Compute instance statistics over the time dimension of the input
        means = x_enc.mean(1, keepdim=True).detach()
        x_centered = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_centered, dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

        # De-normalize: scale by stdev then shift by mean
        out = x * stdev
        out = out + means
        return out
