import torch
import torch.nn as nn


class denorm(nn.Module):
    """PatchTST 反标准化段：用输入窗口的均值/标准差还原量纲。

    输入形状 (B, H, C) -> 输出形状 (B, H, C)。
    无内部可学习参数（state_dict 为空）。

    机制：标准化段（reverse_norm 槽位的前序组件）会把输入窗口的
    均值 means 与标准差 stdev 以同名属性保存在实例上（self.means /
    self.stdev，形状 (B, 1, C)）。本组件读取这些外部统计量，对已标准化
    的预测值 x 做 x * stdev + means，从而还原到原始量纲。

    语义约定：本组件接收的是“已标准化空间中的预测值”，必须由标准化段
    显式交接 means/stdev。若未交接则直接报错，避免静默退化导致语义错误。
    """

    def __init__(self, configs):
        super().__init__()
        # 由标准化段交接的外部统计量（形状 (B, 1, C)）
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: (B, H, C)
        if x.dim() != 3:
            raise ValueError(
                "denorm expects input of shape (B, H, C), got {}".format(tuple(x.shape))
            )

        means = self.means
        stdev = self.stdev

        if means is None or stdev is None:
            raise RuntimeError(
                "denorm requires self.means and self.stdev to be set by the "
                "preceding normalization component before forward is called."
            )

        b, h, c = x.shape

        # 统一到 (B, 1, C) 形状并校验维度一致性
        if means.dim() == 3:
            if means.shape[0] != b or means.shape[2] != c:
                raise ValueError(
                    "denorm means shape {} incompatible with input {}".format(
                        tuple(means.shape), tuple(x.shape)
                    )
                )
            means = means[:, :1, :]
        elif means.dim() == 2:
            if means.shape[0] != b or means.shape[1] != c:
                raise ValueError(
                    "denorm means shape {} incompatible with input {}".format(
                        tuple(means.shape), tuple(x.shape)
                    )
                )
            means = means.unsqueeze(1)
        else:
            raise ValueError(
                "denorm means must be 2D or 3D, got {}".format(tuple(means.shape))
            )

        if stdev.dim() == 3:
            if stdev.shape[0] != b or stdev.shape[2] != c:
                raise ValueError(
                    "denorm stdev shape {} incompatible with input {}".format(
                        tuple(stdev.shape), tuple(x.shape)
                    )
                )
            stdev = stdev[:, :1, :]
        elif stdev.dim() == 2:
            if stdev.shape[0] != b or stdev.shape[1] != c:
                raise ValueError(
                    "denorm stdev shape {} incompatible with input {}".format(
                        tuple(stdev.shape), tuple(x.shape)
                    )
                )
            stdev = stdev.unsqueeze(1)
        else:
            raise ValueError(
                "denorm stdev must be 2D or 3D, got {}".format(tuple(stdev.shape))
            )

        # 反标准化：x * stdev + means，沿时间维广播
        stdev = stdev.repeat(1, h, 1)
        means = means.repeat(1, h, 1)
        return x * stdev + means
