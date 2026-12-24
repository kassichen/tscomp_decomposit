import torch.nn as nn

from layers.AutoCorrelation import AutoCorrelationLayer
from layers.Autoformer_EncDec import (
    Decoder,
    DecoderLayer,
    my_Layernorm,
)
from layers.FourierCorrelation import (
    FourierBlock,
    FourierCrossAttention,
)
from layers.MultiWaveletCorrelation import (
    MultiWaveletCross,
    MultiWaveletTransform,
)


class DecoderSlot(nn.Module):
    """Explicit FEDformer seasonal decoder and cumulative trend branch."""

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
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        decoder_seq_len = self.seq_len // 2 + self.pred_len

        if self.version == "Wavelets":
            decoder_self_att = MultiWaveletTransform(
                ich=configs.d_model,
                L=1,
                base="legendre",
            )
            decoder_cross_att = MultiWaveletCross(
                in_channels=configs.d_model,
                out_channels=configs.d_model,
                seq_len_q=decoder_seq_len,
                seq_len_kv=self.seq_len,
                modes=self.modes,
                ich=configs.d_model,
                base="legendre",
                activation="tanh",
            )
        else:
            decoder_self_att = FourierBlock(
                in_channels=configs.d_model,
                out_channels=configs.d_model,
                n_heads=configs.n_heads,
                seq_len=decoder_seq_len,
                modes=self.modes,
                mode_select_method=self.mode_select,
            )
            decoder_cross_att = FourierCrossAttention(
                in_channels=configs.d_model,
                out_channels=configs.d_model,
                seq_len_q=decoder_seq_len,
                seq_len_kv=self.seq_len,
                modes=self.modes,
                mode_select_method=self.mode_select,
                num_heads=configs.n_heads,
            )

        decoder_layers = [
            DecoderLayer(
                AutoCorrelationLayer(
                    decoder_self_att,
                    configs.d_model,
                    configs.n_heads,
                ),
                AutoCorrelationLayer(
                    decoder_cross_att,
                    configs.d_model,
                    configs.n_heads,
                ),
                configs.d_model,
                configs.c_out,
                configs.d_ff,
                moving_avg=configs.moving_avg,
                dropout=configs.dropout,
                activation=configs.activation,
            )
            for _ in range(configs.d_layers)
        ]

        self.decoder = Decoder(
            decoder_layers,
            norm_layer=my_Layernorm(configs.d_model),
            projection=nn.Linear(
                configs.d_model,
                configs.c_out,
                bias=True,
            ),
        )

    def forward(
        self,
        decoded_init,
        encoded_enc_out,
        decoder_trend_init,
        x_mask=None,
        cross_mask=None,
    ):
        seasonal_part, trend_part = self.decoder(
            decoded_init,
            encoded_enc_out,
            x_mask=x_mask,
            cross_mask=cross_mask,
            trend=decoder_trend_init,
        )
        return seasonal_part, trend_part
