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
        return self.pe[:, :x.size(1)]


class patch_embedding(nn.Module):
    def __init__(self, configs):
        super(patch_embedding, self).__init__()
        self.d_model = getattr(configs, 'd_model', 128)
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        padding = self.stride
        dropout = getattr(configs, 'dropout', 0.1)

        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(self.patch_len, self.d_model, bias=False)
        self.position_embedding = PositionalEmbedding(self.d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C, L = x.shape
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        N = x.shape[2]
        x = x.reshape(B * C, N, self.patch_len)
        x = self.value_embedding(x) + self.position_embedding(x)
        x = self.dropout(x)
        x = x.reshape(B, C, N, self.d_model)
        return x
