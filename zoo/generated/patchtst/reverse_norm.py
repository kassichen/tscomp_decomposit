import torch
import torch.nn as nn


class reverse_norm(nn.Module):
    """PatchTST 反归一化段：用标准化段交接的 means/stdev 还原量纲。

    输入/输出形状: (B, H, C)
    反归一化: y = x * stdev + means
    其中 means/stdev 形状为 (B, 1, C)，来自标准化段（self.means / self.stdev）。

    该组件本身无可学习参数（state_dict 为空），means/stdev 为运行时交接的
    中间量，以实例属性保存，不注册为 buffer/parameter。
    """

    def __init__(self, configs):
        super().__init__()
        self.means = None
        self.stdev = None

    def _check_stat(self, name, stat, x):
        if stat is None:
            raise ValueError(
                "reverse_norm: self.%s is None; the normalization stage must "
                "assign it before calling forward." % name
            )
        if not torch.is_tensor(stat):
            raise TypeError(
                "reverse_norm: self.%s must be a torch.Tensor, got %s"
                % (name, type(stat))
            )
        if stat.dim() != 3:
            raise ValueError(
                "reverse_norm: self.%s must be 3D (B, 1, C), got shape %s"
                % (name, tuple(stat.shape))
            )
        if stat.shape[1] != 1:
            raise ValueError(
                "reverse_norm: self.%s must have dim1 == 1, got shape %s"
                % (name, tuple(stat.shape))
            )
        if stat.shape[0] != x.shape[0] or stat.shape[2] != x.shape[2]:
            raise ValueError(
                "reverse_norm: self.%s shape %s incompatible with input %s"
                % (name, tuple(stat.shape), tuple(x.shape))
            )

    def forward(self, x):
        if not torch.is_tensor(x):
            raise TypeError(
                "reverse_norm: input must be a torch.Tensor, got %s" % type(x)
            )
        if x.dim() != 3:
            raise ValueError(
                "reverse_norm: input must be 3D (B, H, C), got shape %s"
                % (tuple(x.shape),)
            )

        self._check_stat("means", self.means, x)
        self._check_stat("stdev", self.stdev, x)

        h = x.shape[1]
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        return x * stdev + means
