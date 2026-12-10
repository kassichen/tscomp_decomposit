import torch
import torch.nn as nn


class denorm(nn.Module):
    """PatchTST 反标准化段：用输入窗口自身的均值/标准差还原量纲。

    输入形状 (B, H, C) -> 输出形状 (B, H, C)。
    无内部可学习参数（state_dict 为空）。
    机制：沿时间维 H 计算每个样本每个通道的均值与标准差，
    对输入 x 做 (x - mean) / std 后再乘回 std 加回 mean，
    即用输入窗口自身的统计量进行反标准化还原量纲。
    """

    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5

    def forward(self, x):
        # x: (B, H, C)
        if x.dim() != 3:
            raise ValueError(
                "denorm expects input of shape (B, H, C), got {}".format(tuple(x.shape))
            )

        # 沿时间维计算均值与标准差，形状 (B, 1, C)
        means = x.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

        # 数值保护：避免极小标准差导致放大
        stdev = torch.clamp(stdev, min=self.eps)

        # 用输入窗口自身统计量做标准化再反标准化，还原量纲
        x_norm = (x - means) / stdev
        out = x_norm * stdev + means
        return out
