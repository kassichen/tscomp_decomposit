import torch
import torch.nn as nn

from layers.Autoformer_EncDec import series_decomp


class Preprocessing(nn.Module):
    """FEDformer forecast-path trend/seasonal initialization.

    This component is intentionally forecast-only. Non-forecast tasks bypass it
    and pass their original sequence directly to embedding_tokenization.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.decomp = series_decomp(configs.moving_avg)

    def forward(self, x_enc):
        if x_enc.dim() != 3:
            raise ValueError(
                f"Preprocessing expects [B, seq_len, D], got {tuple(x_enc.shape)}"
            )
        if x_enc.shape[1] < self.label_len:
            raise ValueError(
                "label_len must not exceed the encoder sequence length"
            )

        seasonal, trend = self.decomp(x_enc)

        mean = (
            torch.mean(x_enc, dim=1)
            .unsqueeze(1)
            .repeat(1, self.pred_len, 1)
        )

        trend_init = torch.cat(
            [trend[:, -self.label_len:, :], mean],
            dim=1,
        )

        seasonal_init = torch.cat(
            [
                seasonal[:, -self.label_len:, :],
                torch.zeros(
                    x_enc.shape[0],
                    self.pred_len,
                    x_enc.shape[2],
                    dtype=seasonal.dtype,
                    device=seasonal.device,
                ),
            ],
            dim=1,
        )

        return seasonal_init, trend_init
