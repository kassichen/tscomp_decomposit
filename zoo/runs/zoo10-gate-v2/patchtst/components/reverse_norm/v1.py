import torch
import torch.nn as nn


class reverse_norm(nn.Module):
    """PatchTST 反归一化段：用标准化段交接的 means/stdev 还原量纲。

    输入/输出形状: (B, H, C)
    反归一化: y = x * stdev + means
    其中 means/stdev 形状为 (B, 1, C)，来自标准化段（self.means / self.stdev）。
    """

    def __init__(self, configs):
        super().__init__()
        self.means = None
        self.stdev = None

    def forward(self, x):
        h = x.shape[1]
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        return x * stdev + means
