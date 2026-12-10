import torch
import torch.nn as nn


class reverse_norm(nn.Module):
    """PatchTST 反归一化段：用标准化段交接的 means/stdev 还原预测量纲。

    对应源码中 forecast/imputation/anomaly_detection 末尾的内联代码：
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, H, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, H, 1)

    该组件无 state_dict 参数；means/stdev 由标准化段在 forward 前写入实例属性。
    为提升健壮性，这里以广播方式还原量纲，并在 forward 中做显式校验。
    """

    def __init__(self, configs):
        super().__init__()
        # 由标准化段（normalization 槽位）在 forward 前写入，形状应为 (B, 1, C)
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: (B, H, C)
        if self.means is None or self.stdev is None:
            raise RuntimeError(
                "reverse_norm: self.means/self.stdev 未设置，"
                "请先由标准化段写入 (B, 1, C) 的 means/stdev。"
            )
        if x.dim() != 3:
            raise ValueError(
                f"reverse_norm: 期望输入形状 (B, H, C)，实际得到 {tuple(x.shape)}"
            )
        b, h, c = x.shape
        if self.means.dim() != 3 or self.means.shape[0] != b or self.means.shape[1] != 1 or self.means.shape[2] != c:
            raise ValueError(
                f"reverse_norm: means 形状应为 ({b}, 1, {c})，实际得到 {tuple(self.means.shape)}"
            )
        if self.stdev.dim() != 3 or self.stdev.shape[0] != b or self.stdev.shape[1] != 1 or self.stdev.shape[2] != c:
            raise ValueError(
                f"reverse_norm: stdev 形状应为 ({b}, 1, {c})，实际得到 {tuple(self.stdev.shape)}"
            )
        # 广播还原量纲：(B, H, C) * (B, 1, C) + (B, 1, C)
        return x * self.stdev + self.means
