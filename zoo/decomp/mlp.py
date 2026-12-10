"""MLP 的参考拆解：1 个组件（fc1 -> GELU -> fc2），输入的 permute 由组件内部吸收。

在这里，「线性层不算独立组件」的粒度规则意味着两层全连接 + 激活属于同一个预测头机制。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.runner import Seg

NAME = "MLP"
MODEL_MODULE = "zoo.models.mlp"
SOURCE = "zoo/models/mlp.py"


class MLPHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)
        self.fc2 = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        h = x.permute(0, 2, 1)
        h = F.gelu(self.fc1(h))
        return self.fc2(h).permute(0, 2, 1)


COMPONENTS = {"MLPHead": MLPHead}

SEGMENTS = [
    Seg("mlp head", "output_head", "MLPHead", "(B,L,C)->(B,H,C)"),
]

WEIGHT_MAP = {
    "MLPHead": {"fc1.weight": "fc1.weight", "fc1.bias": "fc1.bias",
                "fc2.weight": "fc2.weight", "fc2.bias": "fc2.bias"},
}

HOOKS = {}
