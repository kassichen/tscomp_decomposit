import torch.nn as nn

from preprocessing import Preprocessing
from embedding_tokenization import DataEmbedding
from encoder import EncoderComponent
from decoder import DecoderComponent, IdentityDecoder
from postprocessing import Postprocessing


class Model(nn.Module):
    """Assembly of the five fixed Informer component slots."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len

        self.preprocessing = Preprocessing()
        self.enc_embedding = DataEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )

        is_forecast = self.task_name in (
            'long_term_forecast',
            'short_term_forecast',
        )
        self.dec_embedding = (
            DataEmbedding(
                configs.dec_in,
                configs.d_model,
                configs.embed,
                configs.freq,
                configs.dropout,
            )
            if is_forecast
            else None
        )

        self.encoder = EncoderComponent(configs)
        self.decoder = (
            DecoderComponent(configs) if is_forecast else IdentityDecoder()
        )
        self.postprocessing = Postprocessing(configs)

    def forward(
        self,
        x_enc,
        x_mark_enc,
        x_dec,
        x_mark_dec,
        mask=None,
    ):
        x_enc, mean_enc, std_enc = self.preprocessing(
            x_enc, self.task_name
        )
        encoder_output, _ = self.encoder(
            self.enc_embedding(x_enc, x_mark_enc), attn_mask=None
        )

        decoder_output = None
        if self.task_name in (
            'long_term_forecast',
            'short_term_forecast',
        ):
            decoder_input = self.dec_embedding(x_dec, x_mark_dec)
            decoder_output = self.decoder(
                decoder_input,
                encoder_output,
                x_mask=None,
                cross_mask=None,
            )
        else:
            self.decoder(
                encoder_output,
                encoder_output,
                x_mask=None,
                cross_mask=None,
            )

        return self.postprocessing(
            task_name=self.task_name,
            encoder_output=encoder_output,
            decoder_output=decoder_output,
            x_mark_enc=x_mark_enc,
            mean_enc=mean_enc,
            std_enc=std_enc,
        )
