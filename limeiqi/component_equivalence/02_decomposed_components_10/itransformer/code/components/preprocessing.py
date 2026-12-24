import torch
import torch.nn as nn


class PreprocessingComponent(nn.Module):
    """Per-variate instance normalization used by the non-classification paths."""

    def __init__(self):
        super().__init__()

    def forward(self, x_enc):
        if x_enc.ndim != 3:
            raise ValueError(f"x_enc must have shape [B, L, N], got {tuple(x_enc.shape)}")

        means = x_enc.mean(dim=1, keepdim=True).detach()
        normalized = x_enc - means
        stdev = torch.sqrt(
            torch.var(normalized, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        normalized = normalized / stdev
        return {
            "x_enc": normalized,
            "means": means,
            "stdev": stdev,
        }
