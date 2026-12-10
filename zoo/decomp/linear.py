"""Linear 的参考拆解：1 个组件 + 2 段纯形状变换。

forward: permute -> Linear(L->H) -> permute
组件：LinearHead（output_head 槽位），两段 permute 是 glue。
"""

import torch
import torch.nn as nn

from zoo.runner import Seg

NAME = "Linear"
MODEL_MODULE = "zoo.models.linear"
SOURCE = "zoo/models/linear.py"


class LinearHead(nn.Module):
    """(B,C,L) -> (B,C,H)：每通道共享的 L->H 线性映射。"""

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear(x)


COMPONENTS = {"LinearHead": LinearHead}

SEGMENTS = [
    Seg("permute", "glue", None, "(B,L,C)->(B,C,L)", op=[{"op": "permute", "dims": [0, 2, 1]}]),
    Seg("linear", "output_head", "LinearHead", "(B,C,L)->(B,C,H)"),
    Seg("permute", "glue", None, "(B,C,H)->(B,H,C)", op=[{"op": "permute", "dims": [0, 2, 1]}]),
]

WEIGHT_MAP = {
    "LinearHead": {"linear.weight": "linear.weight", "linear.bias": "linear.bias"},
}

HOOKS = {}
