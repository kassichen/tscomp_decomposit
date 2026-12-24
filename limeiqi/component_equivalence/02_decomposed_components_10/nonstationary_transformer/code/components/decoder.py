import torch.nn as nn

from layers.SelfAttention_Family import AttentionLayer, DSAttention
from layers.Transformer_EncDec import Decoder, DecoderLayer


class DecoderComponent(nn.Module):
    """Explicit decoder used only by forecast tasks; otherwise a true identity no-op."""

    def __init__(self, d_model, n_heads, d_ff, dropout, activation, d_layers, factor, c_out, task_name):
        super().__init__()
        self.enabled = task_name in ('long_term_forecast', 'short_term_forecast')
        self.decoder = None
        if self.enabled:
            layers = []
            for _ in range(d_layers):
                layers.append(
                    DecoderLayer(
                        AttentionLayer(
                            DSAttention(
                                True,
                                factor,
                                attention_dropout=dropout,
                                output_attention=False,
                            ),
                            d_model,
                            n_heads,
                        ),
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
            self.decoder = Decoder(
                layers,
                norm_layer=nn.LayerNorm(d_model),
                projection=nn.Linear(d_model, c_out, bias=True),
            )

    def forward(self, dec_tokens, enc_out, tau, delta, x_mask=None, cross_mask=None):
        if not self.enabled:
            # The non-forecast path never calls a decoder in the reference model.
            # This explicit identity makes the component a valid no-op adapter.
            return {'dec_out': dec_tokens, 'attns': None}

        dec_out = self.decoder(
            dec_tokens,
            enc_out,
            x_mask=x_mask,
            cross_mask=cross_mask,
            tau=tau,
            delta=delta,
        )
        return {'dec_out': dec_out, 'attns': None}
