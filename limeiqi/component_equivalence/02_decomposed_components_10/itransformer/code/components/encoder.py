import math
import torch
import torch.nn as nn


class FullAttentionComponent(nn.Module):
    def __init__(self, scale=None, attention_dropout=0.1):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        batch, length, heads, head_dim = queries.shape
        key_length = keys.shape[1]

        scale = self.scale if self.scale is not None else 1.0 / math.sqrt(head_dim)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        values_out = torch.einsum("bhls,bshd->blhd", attention, values)
        return values_out.contiguous()


class AttentionLayerComponent(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_heads = configs.n_heads
        self.d_keys = configs.d_model // configs.n_heads
        self.d_values = configs.d_model // configs.n_heads

        self.query_projection = nn.Linear(
            configs.d_model, self.d_keys * configs.n_heads
        )
        self.key_projection = nn.Linear(
            configs.d_model, self.d_keys * configs.n_heads
        )
        self.value_projection = nn.Linear(
            configs.d_model, self.d_values * configs.n_heads
        )
        self.out_projection = nn.Linear(
            self.d_values * configs.n_heads, configs.d_model
        )
        self.inner_attention = FullAttentionComponent(
            attention_dropout=configs.dropout
        )

    def forward(self, queries, keys, values):
        batch, length, _ = queries.shape
        key_length = keys.shape[1]
        heads = self.n_heads

        queries = self.query_projection(queries).view(batch, length, heads, -1)
        keys = self.key_projection(keys).view(batch, key_length, heads, -1)
        values = self.value_projection(values).view(batch, key_length, heads, -1)

        output = self.inner_attention(queries, keys, values)
        output = output.view(batch, length, -1)
        return self.out_projection(output)


class EncoderLayerComponent(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_ff = configs.d_ff or 4 * configs.d_model
        self.attention = AttentionLayerComponent(configs)
        self.conv1 = nn.Conv1d(
            in_channels=configs.d_model,
            out_channels=d_ff,
            kernel_size=1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=d_ff,
            out_channels=configs.d_model,
            kernel_size=1,
        )
        self.norm1 = nn.LayerNorm(configs.d_model)
        self.norm2 = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.activation = (
            nn.functional.relu
            if configs.activation == "relu"
            else nn.functional.gelu
        )

    def forward(self, x):
        attention_out = self.attention(x, x, x)
        x = x + self.dropout(attention_out)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class EncoderComponent(nn.Module):
    """Non-causal self-attention over variable tokens."""

    def __init__(self, configs):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayerComponent(configs) for _ in range(configs.e_layers)]
        )
        self.norm = nn.LayerNorm(configs.d_model)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(
                f"encoder input must have shape [B, N, d_model], got {tuple(x.shape)}"
            )

        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
