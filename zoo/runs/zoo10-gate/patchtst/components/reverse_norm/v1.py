import torch
import torch.nn as nn


class reverse_norm(nn.Module):
    """PatchTST 反归一化段：用标准化段交接的 means/stdev 还原预测量纲。

    对应源码中 forecast/imputation/anomaly_detection 末尾的内联代码：
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, H, 1)
    """

    def __init__(self, configs):
        super().__init__()
        # 由标准化段（normalization 槽位）在 forward 前写入
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: (B, H, C)
        h = x.shape[1]
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        return x * stdev + means
