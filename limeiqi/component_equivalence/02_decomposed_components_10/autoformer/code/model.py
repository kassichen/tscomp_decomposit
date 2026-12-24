import torch.nn as nn

from preprocessing import NoOpPreprocessing, Preprocessing
from embedding_tokenization import EmbeddingTokenization
from encoder import EncoderComponent
from decoder import DecoderComponent, NoOpDecoder
from postprocessing import Postprocessing


class Model(nn.Module):
    """Autoformer assembled around the five fixed coarse-grained slots."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.is_forecast = self.task_name in (
            "long_term_forecast",
            "short_term_forecast",
        )

        if self.is_forecast:
            self.preprocessing = Preprocessing(
                configs.moving_avg, configs.pred_len, configs.label_len
            )
        else:
            self.preprocessing = NoOpPreprocessing()

        self.embedding_tokenization = EmbeddingTokenization(
            configs.enc_in,
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.encoder = EncoderComponent(
            configs.d_model,
            configs.n_heads,
            configs.d_ff,
            configs.e_layers,
            configs.moving_avg,
            configs.dropout,
            configs.activation,
            configs.factor,
        )

        if self.is_forecast:
            self.decoder = DecoderComponent(
                configs.d_model,
                configs.c_out,
                configs.n_heads,
                configs.d_ff,
                configs.d_layers,
                configs.moving_avg,
                configs.dropout,
                configs.activation,
                configs.factor,
            )
        else:
            self.decoder = NoOpDecoder()

        self.postprocessing = Postprocessing(
            self.task_name,
            configs.d_model,
            configs.c_out,
            configs.seq_len,
            configs.num_class,
            configs.dropout,
        )
        if self.is_forecast:
            self.postprocessing.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        prepared = self.preprocessing(x_enc, x_dec)
        enc_out, dec_out = self.embedding_tokenization(
            x_enc,
            x_mark_enc,
            prepared["seasonal_init"],
            x_mark_dec,
        )
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        seasonal_part, trend_part = self.decoder(
            dec_out,
            enc_out,
            trend=prepared["trend_init"],
            x_mask=None,
            cross_mask=None,
        )
        return self.postprocessing((seasonal_part, trend_part))

    def imputation(self, x_enc, x_mark_enc):
        enc_out, _ = self.embedding_tokenization(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return self.postprocessing(enc_out)

    def anomaly_detection(self, x_enc):
        enc_out, _ = self.embedding_tokenization(x_enc, None)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return self.postprocessing(enc_out)

    def classification(self, x_enc, x_mark_enc):
        enc_out, _ = self.embedding_tokenization(x_enc, None)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return self.postprocessing(enc_out, x_mark_enc)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.is_forecast:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        if self.task_name == "imputation":
            return self.imputation(x_enc, x_mark_enc)
        if self.task_name == "anomaly_detection":
            return self.anomaly_detection(x_enc)
        if self.task_name == "classification":
            return self.classification(x_enc, x_mark_enc)
        return None
