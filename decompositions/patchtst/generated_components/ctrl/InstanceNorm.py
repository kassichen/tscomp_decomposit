import torch
import torch.nn as nn


class InstanceNorm(nn.Module):
    """InstanceNorm (RevIN-style, no affine) for PatchTST.

    Normalizes input along the time dimension (dim=1) per (batch, channel):
        means  = x.mean(1, keepdim=True).detach()
        stdev  = sqrt(var(x - means, dim=1, keepdim=True, unbiased=False) + eps)
        x_norm = (x - means) / stdev

    Tensor contract: (B, L, C) -> (B, L, C)
    """

    def __init__(self, configs=None, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # cached statistics for optional de-normalization
        self.means = None  # (B, 1, C)
        self.stdev = None  # (B, 1, C)

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)
        x = x / stdev
        self.means = means
        self.stdev = stdev
        return x

    def denorm(self, x: torch.Tensor, horizon: int = None) -> torch.Tensor:
        # x: (B, H, C)
        if self.means is None or self.stdev is None:
            raise RuntimeError("denorm 前必须先调用 norm 以缓存统计量")
        if horizon is None:
            horizon = x.shape[1]
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, horizon, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, horizon, 1)
        return x * stdev + means

    def forward(self, x: torch.Tensor, mode: str = "norm", horizon: int = None):
        if mode == "norm":
            return self.norm(x)
        if mode == "denorm":
            return self.denorm(x, horizon)
        raise ValueError(f"mode 必须为 norm/denorm，得到 {mode}")
