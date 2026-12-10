import torch
import torch.nn as nn


class last_value_add_back(nn.Module):
    """把 NLinear 的平移项（窗口最后一步的值）加回预测结果，恢复原始量级。

    输入 x: (B, H, C) 的预测增量；输出 (B, H, C)。
    平移项由上游组件通过 set_last / self.last 提供（形状 (B, 1, C)）。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def set_last(self, last):
        self.last = last

    def forward(self, x):
        last = self.last
        if last is None:
            raise RuntimeError(
                "last_value_add_back: 平移项 self.last 未设置，请先调用 set_last(seq_last)"
            )
        return x + last
