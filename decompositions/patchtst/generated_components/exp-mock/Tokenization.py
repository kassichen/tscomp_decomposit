"""Tokenization 组件 —— 槽位：embedding（Series Patching + Input Encoding）。

对齐原模型 layers/Embed.py:PatchEmbedding。保持子模块命名
（padding_patch_layer / value_embedding / position_embedding / dropout），
使原模型 `patch_embedding.*` 权重经前缀重映射直接加载。
"""

import torch
import torch.nn as nn

from layers.Embed import PositionalEmbedding


class Tokenization(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # Patching
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        # Input encoding: patch_len -> d_model
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)
        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, L) —— 已由 glue permute 从 (B, L, C) 转来
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # u: (B*C, patch_num, d_model)
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars
