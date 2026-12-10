import torch
import torch.nn as nn


class instance_norm(nn.Module):
    """RevIN 式实例归一化组件（无 affine 参数）。

    对齐 models/PatchTST.py:Model.forecast 内联标准化：
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = sqrt(var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
    并在实例上保存 self.means / self.stdev 供后续反归一化使用。
    """

    def __init__(self, configs=None, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.means = None   # (B, 1, C)
        self.stdev = None   # (B, 1, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)
        x = x / self.stdev
        return x
