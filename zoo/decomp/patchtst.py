"""PatchTST 的参考拆解（与 patchtst/proposal.py 同一套划分，按 zoo 配置跑）。

forward: 内联 RevIN -> permute -> patching+embedding -> encoder -> 重排 -> flatten head
         -> permute -> 反归一化

5 个组件：InstanceNorm / Tokenization / Backbone / FlattenHead / ReverseChannel / InstanceDenorm
（实际 6 个：norm 与 denorm 拆成两个，因为装配器按「一段一入一出」调用组件）
2 段 glue：norm 后的 permute、encoder 后的 (B*C,Np,d)->(B*C,d,Np)
"""

import torch
import torch.nn as nn

from zoo.models.patchtst import (Encoder, EncoderLayer, AttentionLayer, FullAttention,
                                 PatchEmbedding, Transpose)
from zoo.runner import Seg

NAME = "PatchTST"
MODEL_MODULE = "zoo.models.patchtst"
SOURCE = "decompositions/patchtst/source_model/models/PatchTST.py"


class InstanceNorm(nn.Module):
    """内联 RevIN 的标准化段（无 affine，与源码逐行一致）。"""

    def __init__(self, configs):
        super().__init__()
        self.eps = 1e-5
        self.means = None
        self.stdev = None

    def forward(self, x):
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)
        return x / self.stdev


class InstanceDenorm(nn.Module):
    """内联 RevIN 的反标准化段：用标准化段交接的 means/stdev 还原量纲。"""

    def __init__(self, configs):
        super().__init__()
        self.means = None
        self.stdev = None

    def forward(self, x):
        h = x.shape[1]
        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        means = self.means[:, 0, :].unsqueeze(1).repeat(1, h, 1)
        return x * stdev + means


class Tokenization(nn.Module):
    """Series Patching + value/position embedding。"""

    def __init__(self, configs):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            configs.d_model, configs.patch_len, configs.stride, configs.stride,
            configs.dropout)

    def forward(self, x):          # (B, C, L)
        out, _ = self.patch_embedding(x)
        return out                 # (B*C, Np, d)


class Backbone(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False),
                    configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout,
                activation=configs.activation) for _ in range(configs.e_layers)],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model),
                                     Transpose(1, 2)))

    def forward(self, x):
        out, _ = self.encoder(x)
        return out


class FlattenHead(nn.Module):
    """(B*C, d, Np) -> (B*C, H)：与官方 Flatten(start_dim=-2) 的 d*Np 展开序一致。"""

    def __init__(self, configs):
        super().__init__()
        self.patch_num = int((configs.seq_len - configs.patch_len) / configs.stride + 2)
        self.linear = nn.Linear(configs.d_model * self.patch_num, configs.pred_len)

    def forward(self, x):
        return self.linear(x.flatten(start_dim=-2))


class ReverseChannel(nn.Module):
    """(B*C, H) -> (B, H, C)：把折进 batch 的通道维展开。"""

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        b = x.shape[0] // self.n_vars
        return x.reshape(b, self.n_vars, -1).permute(0, 2, 1)


COMPONENTS = {
    "InstanceNorm": InstanceNorm,
    "Tokenization": Tokenization,
    "Backbone": Backbone,
    "FlattenHead": FlattenHead,
    "ReverseChannel": ReverseChannel,
    "InstanceDenorm": InstanceDenorm,
}

SEGMENTS = [
    Seg("instance norm", "normalization", "InstanceNorm", "(B,L,C)->(B,L,C)",
        provides=["means", "stdev"]),
    Seg("permute to (B,C,L)", "glue", None, "(B,L,C)->(B,C,L)",
        op=[{"op": "permute", "dims": [0, 2, 1]}]),
    Seg("patching + embedding", "embedding", "Tokenization", "(B,C,L)->(B*C,Np,d)"),
    Seg("encoder", "backbone", "Backbone", "(B*C,Np,d)->(B*C,Np,d)"),
    Seg("permute to (B*C,d,Np)", "glue", None, "(B*C,Np,d)->(B*C,d,Np)",
        op=[{"op": "permute", "dims": [0, 2, 1]}]),
    Seg("flatten head", "output_head", "FlattenHead", "(B*C,d,Np)->(B*C,H)"),
    Seg("reverse channel", "reverse_adaptation", "ReverseChannel", "(B*C,H)->(B,H,C)"),
    Seg("instance denorm", "reverse_norm", "InstanceDenorm", "(B,H,C)->(B,H,C)",
        consumes=["means", "stdev"]),
]

WEIGHT_MAP = {
    "InstanceNorm": {},
    "Tokenization": {"patch_embedding.value_embedding.weight": "patch_embedding.value_embedding.weight",
                     "patch_embedding.position_embedding.pe": "patch_embedding.position_embedding.pe"},
    "Backbone": "*",
    "FlattenHead": {"head.linear.weight": "linear.weight", "head.linear.bias": "linear.bias"},
    "ReverseChannel": {},
    "InstanceDenorm": {},
}

HOOKS = {}
