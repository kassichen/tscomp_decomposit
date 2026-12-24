import torch
import torch.nn as nn

from layers.SelfAttention_Family import AttentionLayer, DSAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class EncoderComponent(nn.Module):
    """Shared non-causal DSAttention encoder with convolutional feed-forward blocks."""

    def __init__(self, d_model, n_heads, d_ff, dropout, activation, e_layers, factor):
        super().__init__()
        layers = []
        for _ in range(e_layers):
            layers.append(
                EncoderLayer(
                    AttentionLayer(
                        DSAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=False,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
            )
        self.encoder = Encoder(layers, norm_layer=nn.LayerNorm(d_model))

    def forward(self, enc_tokens, tau, delta, attn_mask=None):
        enc_out, attns = self.encoder(
            enc_tokens,
            attn_mask=attn_mask,
            tau=tau,
            delta=delta,
        )
        return {
            'enc_out': enc_out,
            'attns': attns,
        }
