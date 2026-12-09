"""Backbone 组件 —— 槽位：backbone（Channel-Independent Self-Attention Encoder）。

对齐原模型 models/PatchTST.py:Model.__init__ 中的 `self.encoder`：
    Encoder([EncoderLayer(AttentionLayer(FullAttention(...), d_model, n_heads),
                          d_model, d_ff, dropout, activation) for _ in range(e_layers)],
            norm_layer=Sequential(Transpose(1,2), BatchNorm1d(d_model), Transpose(1,2)))
内部包裹在 self.encoder 下，使原模型 `encoder.*` 权重经前缀重映射直接加载。
"""

import torch.nn as nn

from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from models.PatchTST import Transpose


class Backbone(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, activation, e_layers, factor=3):
        super().__init__()
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=False),
                        d_model, n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model),
                                     Transpose(1, 2)),
        )

    def forward(self, x):
        # x: (B*C, patch_num, d_model)
        out, attns = self.encoder(x)
        return out, attns
