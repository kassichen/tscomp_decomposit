"""GRU 的参考拆解：通道折叠 -> 循环编码器 -> 输出头。

- ChannelFlatten（channel_adaptation 槽位）把 C 折进 batch：(B,L,C) -> (B*C,L)
- GRUBody（backbone 槽位）逐步读入序列，取最后一步隐状态
- GRUHead（output_head 槽位）线性映射到 H 步并还原成 (B,H,C)
"""

import torch
import torch.nn as nn

from zoo.runner import Seg

NAME = "GRU"
MODEL_MODULE = "zoo.models.gru"
SOURCE = "zoo/models/gru.py"


class ChannelFlatten(nn.Module):
    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        b, l, c = x.shape
        return x.permute(0, 2, 1).reshape(b * c, l)


class GRUBody(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                          num_layers=1, batch_first=True)

    def forward(self, x):
        out, _ = self.gru(x.unsqueeze(-1))     # (B*C, L, hidden)
        return out[:, -1, :]                    # (B*C, hidden)


class GRUHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.linear = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        b = x.shape[0] // self.n_vars
        y = self.linear(x)                                   # (B*C, H)
        return y.reshape(b, self.n_vars, -1).permute(0, 2, 1)  # (B, H, C)


COMPONENTS = {"ChannelFlatten": ChannelFlatten, "GRUBody": GRUBody, "GRUHead": GRUHead}

SEGMENTS = [
    Seg("channel flatten", "channel_adaptation", "ChannelFlatten", "(B,L,C)->(B*C,L)"),
    Seg("gru encoder", "backbone", "GRUBody", "(B*C,L)->(B*C,d)"),
    Seg("output head", "output_head", "GRUHead", "(B*C,d)->(B,H,C)"),
]

WEIGHT_MAP = {
    "ChannelFlatten": {},
    "GRUBody": {"gru.weight_ih_l0": "gru.weight_ih_l0",
                "gru.weight_hh_l0": "gru.weight_hh_l0",
                "gru.bias_ih_l0": "gru.bias_ih_l0",
                "gru.bias_hh_l0": "gru.bias_hh_l0"},
    "GRUHead": {"head.weight": "linear.weight", "head.bias": "linear.bias"},
}

HOOKS = {}
