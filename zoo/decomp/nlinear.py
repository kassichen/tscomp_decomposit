"""NLinear 的参考拆解：最后值平移 → 线性预测 → 加回平移量。

forward: x - last -> Linear(L->H) -> + last
- LastShift 减掉窗口最后一步的值，并把该值交给后续段（provides last）
- LinearHead 只学增量
- ShiftBack 把最后值加回（consumes last）
"""

import torch
import torch.nn as nn

from zoo.runner import Seg

NAME = "NLinear"
MODEL_MODULE = "zoo.models.nlinear"
SOURCE = "zoo/models/nlinear.py"


class LastShift(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.last = None

    def forward(self, x):
        self.last = x[:, -1:, :].detach()     # 与原模型一致：detach 后参与减法
        return x - self.last


class LinearHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)


class ShiftBack(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.last = None

    def forward(self, x):
        return x + self.last


COMPONENTS = {"LastShift": LastShift, "LinearHead": LinearHead, "ShiftBack": ShiftBack}

SEGMENTS = [
    Seg("last-value shift", "normalization", "LastShift", "(B,L,C)->(B,L,C)",
        provides=["last"]),
    Seg("linear", "output_head", "LinearHead", "(B,L,C)->(B,H,C)"),
    Seg("shift back", "reverse_norm", "ShiftBack", "(B,H,C)->(B,H,C)",
        consumes=["last"]),
]

WEIGHT_MAP = {
    "LastShift": {},
    "LinearHead": {"linear.weight": "linear.weight", "linear.bias": "linear.bias"},
    "ShiftBack": {},
}

HOOKS = {}
