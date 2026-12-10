import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (N, patch_num, d_model) -> (1, patch_num, d_model)
        return self.pe[:, :x.size(1)]


class PatchEmbedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = configs.d_model
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)
        padding = getattr(configs, 'padding', stride)
        dropout = configs.dropout

        self.patch_len = patch_len
        self.stride = stride
        self.padding = padding
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, L) -> (B, patch_num, d_model)
        if x.dim() != 2:
            raise ValueError(
                f"PatchEmbedding expects 2D input (B, L), got shape {tuple(x.shape)}"
            )

        # (B, L) -> (B, 1, L)
        x = x.unsqueeze(1)
        x = self.padding_patch_layer(x)  # (B, 1, L + padding)

        if x.shape[-1] < self.patch_len:
            raise ValueError(
                f"Sequence length after padding ({x.shape[-1]}) is smaller than "
                f"patch_len ({self.patch_len}); cannot form any patch."
            )

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B, 1, patch_num, patch_len)
        x = x.squeeze(1)  # (B, patch_num, patch_len)

        patch_num = x.shape[1]
        if patch_num > self.position_embedding.pe.shape[1]:
            raise ValueError(
                f"patch_num ({patch_num}) exceeds positional embedding max_len "
                f"({self.position_embedding.pe.shape[1]})."
            )

        # Input encoding: (B, patch_num, patch_len) -> (B, patch_num, d_model)
        x = self.value_embedding(x) + self.position_embedding(x)
        x = self.dropout(x)
        return x
