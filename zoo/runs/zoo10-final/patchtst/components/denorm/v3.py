import torch
import torch.nn as nn


class denorm(nn.Module):
    """PatchTST 反标准化段：用输入窗口的均值/标准差还原量纲。

    输入形状 (B, H, C) -> 输出形状 (B, H, C)。
    无内部可学习参数（state_dict 为空）。

    机制：标准化段（reverse_norm 槽位的前序组件）会把输入窗口的
    均值 means 与标准差 stdev 以同名属性保存在实例上（self.means /
    self.stdev，形状 (B, 1, C)）。本组件读取这些外部统计量，对已标准化
    的预测/输入 x 做 x * stdev + means，从而还原到原始量纲。
    若实例上未提供统计量，则退化为用输入窗口自身的均值/标准差进行还原。
    """

    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5
        # 由标准化段交接的外部统计量（形状 (B, 1, C)）
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: (B, H, C)
        if x.dim() != 3:
            raise ValueError(
                "denorm expects input of shape (B, H, C), got {}".format(tuple(x.shape))
            )

        h = x.shape[1]

        means = self.means
        stdev = self.stdev

        if means is None or stdev is None:
            # 退化路径：用输入窗口自身的统计量还原量纲
            means = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()

        # 统一到 (B, 1, C) 形状
        if means.dim() == 3 and means.shape[1] != 1:
            means = means[:, :1, :]
        if stdev.dim() == 3 and stdev.shape[1] != 1:
            stdev = stdev[:, :1, :]

        # 数值保护：避免极小标准差导致放大
        stdev = torch.clamp(stdev, min=self.eps)

        # 反标准化：x * stdev + means，沿时间维广播
        stdev = stdev.repeat(1, h, 1)
        means = means.repeat(1, h, 1)
        return x * stdev + means
