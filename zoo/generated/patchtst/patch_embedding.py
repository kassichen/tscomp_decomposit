import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding, buffer shape (1, max_len, d_model)."""

    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        pe = torch.zeros(max_len, d_model).float()

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (N, L, d_model) or (N, L); return (1, L, d_model)
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                "PositionalEmbedding: sequence length {} exceeds max_len {}".format(
                    seq_len, self.pe.size(1)))
        return self.pe[:, :seq_len]


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (N, L) 2D input
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: (N, Np, patch_len)
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class patch_embedding(nn.Module):
    """ReplicationPad1d + unfold patching + linear projection + sinusoidal positional embedding + dropout."""

    def __init__(self, configs):
        super().__init__()
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)
        padding = getattr(configs, 'padding', stride)
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)

    def forward(self, x):
        # Accept (B*C, L) 2D input; if (B, C, L) flatten to (B*C, L)
        if x.dim() == 3:
            b, c, l = x.shape
            x = x.reshape(b * c, l)
        out = self.patch_embedding(x)
        return out
