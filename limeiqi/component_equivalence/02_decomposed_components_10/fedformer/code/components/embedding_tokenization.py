import torch.nn as nn

from layers.Embed import DataEmbedding


class EmbeddingTokenization(nn.Module):
    """Independent encoder and decoder DataEmbedding instances.

    The state_dict prefixes are deliberately kept as enc_embedding and
    dec_embedding so that composing the fixed slots reproduces the original
    Model state_dict key layout.
    """

    def __init__(self, configs):
        super().__init__()
        self.enc_embedding = DataEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.dec_embedding = DataEmbedding(
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )

    def forward(
        self,
        x_enc,
        x_mark_enc,
        decoder_seasonal_init=None,
        x_mark_dec=None,
    ):
        encoded_enc = self.enc_embedding(x_enc, x_mark_enc)

        if decoder_seasonal_init is None:
            decoded_init = None
        else:
            decoded_init = self.dec_embedding(
                decoder_seasonal_init,
                x_mark_dec,
            )

        return encoded_enc, decoded_init
