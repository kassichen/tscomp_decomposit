import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import AttentionLayer


class DecoderLayer(nn.Module):
    def __init__(
        self,
        self_attention,
        cross_attention,
        d_model,
        d_ff=None,
        dropout=0.1,
        activation='relu',
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(
        self,
        x,
        cross,
        x_mask=None,
        cross_mask=None,
        tau=None,
        delta=None,
    ):
        self_out, _ = self.self_attention(
            x, x, x, attn_mask=x_mask, tau=tau, delta=None
        )
        x = x + self.dropout(self_out)
        x = self.norm1(x)

        cross_out, _ = self.cross_attention(
            x, cross, cross, attn_mask=cross_mask, tau=tau, delta=delta
        )
        x = x + self.dropout(cross_out)
        x = self.norm2(x)

        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y)


class DecoderComponent(nn.Module):
    """Informer decoder slot. Attributes preserve the original state_dict prefix."""

    def __init__(self, configs):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    AttentionLayer(
                        AttentionLayer.__module__ and __import__(
                            'encoder'
                        ).ProbAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    AttentionLayer(
                        __import__('encoder').ProbAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ]
        )
        self.norm = nn.LayerNorm(configs.d_model)
        self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)

    def forward(
        self,
        x,
        cross,
        x_mask=None,
        cross_mask=None,
        tau=None,
        delta=None,
    ):
        for layer in self.layers:
            x = layer(
                x,
                cross,
                x_mask=x_mask,
                cross_mask=cross_mask,
                tau=tau,
                delta=delta,
            )
        x = self.norm(x)
        return self.projection(x)


class IdentityDecoder(nn.Module):
    """True no-op used by tasks that do not execute the decoder slot."""

    def forward(
        self,
        x,
        cross=None,
        x_mask=None,
        cross_mask=None,
        tau=None,
        delta=None,
    ):
        return x
