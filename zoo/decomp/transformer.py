"""Transformer 的参考拆解：输入投影（通道混合）+ 编码器 + 末时刻解码头。

- InputEmbedding（embedding 槽位）: Linear(C->d) + 位置编码
- EncoderBody（backbone 槽位）: 单层自注意力编码器
- TransformerHead（output_head 槽位）: 取最后时刻向量，Linear(d -> H*C) 后 reshape
"""

import torch
import torch.nn as nn

from zoo.runner import Seg

NAME = "Transformer"
MODEL_MODULE = "zoo.models.transformer"
SOURCE = "zoo/models/transformer.py"


class InputEmbedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)
        self.pos = nn.Parameter(torch.randn(1, configs.seq_len, configs.d_model) * 0.02)

    def forward(self, x):
        return self.embed(x) + self.pos


class EncoderBody(nn.Module):
    def __init__(self, configs):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        return self.encoder(x)


class TransformerHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.pred_len = configs.pred_len
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)

    def forward(self, x):
        y = self.head(x[:, -1, :])                    # (B, H*C)
        return y.reshape(x.shape[0], self.pred_len, self.n_vars)


COMPONENTS = {"InputEmbedding": InputEmbedding, "EncoderBody": EncoderBody,
              "TransformerHead": TransformerHead}

SEGMENTS = [
    Seg("input projection + pos", "embedding", "InputEmbedding", "(B,L,C)->(B,L,d)"),
    Seg("encoder", "backbone", "EncoderBody", "(B,L,d)->(B,L,d)"),
    Seg("last-step decode", "output_head", "TransformerHead", "(B,L,d)->(B,H,C)"),
]

WEIGHT_MAP = {
    "InputEmbedding": {"embed.weight": "embed.weight", "embed.bias": "embed.bias", "pos": "pos"},
    "EncoderBody": "*",   # 参数名与原模型完全一致（encoder.layers.N.*），恒等映射
    "TransformerHead": {"head.weight": "head.weight", "head.bias": "head.bias"},
}

HOOKS = {}
