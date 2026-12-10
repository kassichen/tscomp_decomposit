import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        pe = torch.zeros(max_len, d_model).float()

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B*C, Np, d_model); 位置编码按 patch 索引取用
        n = x.size(1)
        if n > self.pe.size(1):
            raise ValueError(
                f"patch number {n} exceeds positional embedding max_len {self.pe.size(1)}")
        return self.pe[:, :n]


class patch_embedding(nn.Module):
    """PatchTST patching + value/position embedding + dropout.

    Input:  (B*C, L)
    Output: (B*C, Np, d_model)
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        # 原模型 PatchEmbedding 中 padding = stride（尾部 ReplicationPad1d）
        padding = getattr(configs, 'padding', self.stride)
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(self.patch_len, configs.d_model, bias=False)
        self.position_embedding = PositionalEmbedding(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, x):
        # x: (B*C, L)
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: (B*C, Np, patch_len)
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)
