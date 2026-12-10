import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class FullAttention(nn.Module):
    def __init__(self, mask_flag=False, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        # scale 语义：乘性因子，默认 1/sqrt(E)
        scale = self.scale if self.scale is not None else 1.0 / sqrt(E)
        scores = torch.einsum('blhe,bshe->bhls', queries, keys)
        if self.mask_flag:
            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask, float('-inf'))
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum('bhls,bshd->blhd', A, values)
        if self.output_attention:
            return V.contiguous(), A
        return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model ({}) must be divisible by n_heads ({})'.format(d_model, n_heads)
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(queries, keys, values, attn_mask, tau=tau, delta=delta)
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation='relu'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'gelu':
            self.activation = F.gelu
        else:
            raise ValueError("activation must be 'relu' or 'gelu', got: {}".format(activation))

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # 与 Informer/PatchTST 原版一致：残差基准为 norm1 之后的张量
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


class TransformerEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = getattr(configs, 'd_model')
        n_heads = getattr(configs, 'n_heads')
        d_ff = getattr(configs, 'd_ff', 4 * d_model)
        dropout = getattr(configs, 'dropout', 0.1)
        activation = getattr(configs, 'activation', 'relu')
        e_layers = getattr(configs, 'e_layers', 1)
        factor = getattr(configs, 'factor', 3)

        assert d_model % n_heads == 0, 'd_model ({}) must be divisible by n_heads ({})'.format(d_model, n_heads)

        self.d_model = d_model
        self.attn_layers = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                    d_model, n_heads,
                ),
                d_model, d_ff, dropout=dropout, activation=activation,
            )
            for _ in range(e_layers)
        ])

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        assert x.dim() == 3, 'expected input of shape (B, patch_num, d_model), got {}'.format(tuple(x.shape))
        assert x.size(-1) == self.d_model, 'expected last dim == d_model ({}), got {}'.format(self.d_model, x.size(-1))
        # 注意：内部 FullAttention 固定 mask_flag=False，attn_mask 不会生效（与原模型一致）
        for attn_layer in self.attn_layers:
            x, _ = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
        return x
