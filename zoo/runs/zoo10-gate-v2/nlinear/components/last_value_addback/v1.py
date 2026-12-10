import torch
import torch.nn as nn


class last_value_addback(nn.Module):
    """把 NLinear 的平移项 seq_last 加回预测，恢复原始量纲。

    输入 x: (B, H, C) 为线性层输出的增量预测；
    平移项 seq_last: (B, 1, C) 由上游组件通过 set_last 传入（或直接赋值 self.last）。
    输出: (B, H, C)。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def set_last(self, seq_last):
        # seq_last: (B, 1, C)，来自输入窗口最后一步
        self.last = seq_last

    def forward(self, x):
        # x: (B, H, C)
        if self.last is None:
            raise RuntimeError(
                "last_value_addback: 平移项未设置，请先调用 set_last(seq_last) "
                "或赋值 self.last。"
            )
        return x + self.last
