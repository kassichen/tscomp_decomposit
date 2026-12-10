"""iTransformer 的参考拆解：变量 token 化 + 变量间注意力 + 逐变量解码头。

与 Transformer 的差别全在「谁是 token」：这里 inversion（permute）由组件内部吸收，
注意力在 C 个变量之间做，输出头对每个变量的 d 维特征映射出 H 步。
"""

import torch
import torch.nn as nn

from zoo.runner import Seg

NAME = "iTransformer"
MODEL_MODULE = "zoo.models.itransformer"
SOURCE = "zoo/models/itransformer.py"


class VariateEmbedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.seq_len, configs.d_model)
        self.pos = nn.Parameter(torch.randn(1, configs.enc_in, configs.d_model) * 0.02)

    def forward(self, x):
        h = x.permute(0, 2, 1)              # (B, C, L)：变量当 token
        return self.embed(h) + self.pos


class VariateEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        return self.encoder(x)


class VariateHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        return self.head(x).permute(0, 2, 1)     # (B, C, H) -> (B, H, C)


COMPONENTS = {"VariateEmbedding": VariateEmbedding, "VariateEncoder": VariateEncoder,
              "VariateHead": VariateHead}

SEGMENTS = [
    Seg("variate embedding", "embedding", "VariateEmbedding", "(B,L,C)->(B,C,d)"),
    Seg("variate attention", "backbone", "VariateEncoder", "(B,C,d)->(B,C,d)"),
    Seg("variate head", "output_head", "VariateHead", "(B,C,d)->(B,H,C)"),
]

WEIGHT_MAP = {
    "VariateEmbedding": {"embed.weight": "embed.weight", "embed.bias": "embed.bias", "pos": "pos"},
    "VariateEncoder": "*",
    "VariateHead": {"head.weight": "head.weight", "head.bias": "head.bias"},
}

HOOKS = {}
