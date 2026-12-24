import torch
import torch.nn as nn

from layers.Embed import DataEmbedding


class EmbeddingTokenization(nn.Module):
    """Converts values, positions and optional temporal marks into d_model tokens."""

    def __init__(self, enc_in, dec_in, d_model, embed, freq, dropout, task_name):
        super().__init__()
        self.task_name = task_name
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = None
        if task_name in ('long_term_forecast', 'short_term_forecast'):
            self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)

    def forward(self, x_enc, x_mark_enc=None, x_dec_new=None, x_mark_dec=None):
        # Classification intentionally follows the original model and does not use x_mark_enc
        # in DataEmbedding; the mark is later used as a padding mask by postprocessing.
        if self.task_name == 'classification':
            enc_tokens = self.enc_embedding(x_enc, None)
        else:
            enc_tokens = self.enc_embedding(x_enc, x_mark_enc)

        dec_tokens = None
        if self.dec_embedding is not None:
            if x_dec_new is None:
                raise ValueError('x_dec_new is required when decoder embedding is enabled')
            dec_tokens = self.dec_embedding(x_dec_new, x_mark_dec)

        return {
            'enc_tokens': enc_tokens,
            'dec_tokens': dec_tokens,
        }
