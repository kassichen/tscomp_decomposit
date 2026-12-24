import torch.nn as nn

from layers.AutoCorrelation import AutoCorrelationLayer
from layers.Autoformer_EncDec import (
    Encoder,
    EncoderLayer,
    my_Layernorm,
)
from layers.FourierCorrelation import FourierBlock
from layers.MultiWaveletCorrelation import MultiWaveletTransform


class EncoderSlot(nn.Module):
    """FEDformer encoder with Fourier or Wavelets correlation selected by version."""

    def __init__(
        self,
        configs,
        version="fourier",
        mode_select="random",
        modes=32,
    ):
        super().__init__()
        self.version = version
        self.mode_select = mode_select
        self.modes = modes
        self.seq_len = configs.seq_len

        if self.version == "Wavelets":
            encoder_self_att = MultiWaveletTransform(
                ich=configs.d_model,
                L=1,
                base="legendre",
            )
        else:
            encoder_self_att = FourierBlock(
                in_channels=configs.d_model,
                out_channels=configs.d_model,
                n_heads=configs.n_heads,
                seq_len=self.seq_len,
                modes=self.modes,
                mode_select_method=self.mode_select,
            )

        attention_layers = [
            EncoderLayer(
                AutoCorrelationLayer(
                    encoder_self_att,
                    configs.d_model,
                    configs.n_heads,
                ),
                configs.d_model,
                configs.d_ff,
                moving_avg=configs.moving_avg,
                dropout=configs.dropout,
                activation=configs.activation,
            )
            for _ in range(configs.e_layers)
        ]

        self.encoder = Encoder(
            attention_layers,
            norm_layer=my_Layernorm(configs.d_model),
        )

    def forward(self, encoded_enc, attn_mask=None):
        encoded_enc_out, attns = self.encoder(
            encoded_enc,
            attn_mask=attn_mask,
        )
        return encoded_enc_out, attns
