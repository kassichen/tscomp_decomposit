"""TCN 的参考拆解：时序卷积主干 + 线性输出头。

主干里两次「permute -> 卷积 -> permute」被组件内部吸收，不单独拆成 glue——
它们是卷积层对布局的要求，不是一个独立机制。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.runner import Seg

NAME = "TCN"
MODEL_MODULE = "zoo.models.tcn"
SOURCE = "zoo/models/tcn.py"


class TemporalConv(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = configs.enc_in
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=2, dilation=2, groups=c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1, dilation=1, groups=c)

    def forward(self, x):
        h = x.permute(0, 2, 1)
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h))
        return h.permute(0, 2, 1)


class TCNHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)


COMPONENTS = {"TemporalConv": TemporalConv, "TCNHead": TCNHead}

SEGMENTS = [
    Seg("dilated convs", "backbone", "TemporalConv", "(B,L,C)->(B,L,C)"),
    Seg("output head", "output_head", "TCNHead", "(B,L,C)->(B,H,C)"),
]

WEIGHT_MAP = {
    "TemporalConv": {"conv1.weight": "conv1.weight", "conv1.bias": "conv1.bias",
                     "conv2.weight": "conv2.weight", "conv2.bias": "conv2.bias"},
    "TCNHead": {"head.weight": "linear.weight", "head.bias": "linear.bias"},
}

HOOKS = {}
