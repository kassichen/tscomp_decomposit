import torch
import torch.nn as nn


class output_unshift(nn.Module):
    """把预测增量加回窗口最后值，恢复原始量纲。

    输入: (B, H, C) 预测增量
    输出: (B, H, C) 恢复量纲后的预测

    需要在 forward 之前由上游组件设置 self.last（形状 (B, 1, C)）。
    若未设置，则退化为恒等映射。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def forward(self, x):
        if self.last is None:
            return x
        return x + self.last
