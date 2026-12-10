import torch
import torch.nn as nn


class Denorm(nn.Module):
    """PatchTST 反标准化段：用标准化段交接的 means/stdev 还原量纲。

    输入形状 (B, H, C) -> 输出形状 (B, H, C)。
    无内部可学习参数（state_dict 为空），means/stdev 由上游标准化组件在实例上保存。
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
