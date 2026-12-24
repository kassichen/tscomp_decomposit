import torch
import torch.nn as nn

from preprocessing import Preprocessing
from embedding_tokenization import EmbeddingTokenization
from encoder import Encoder
from decoder import Decoder
from postprocessing import Postprocessing


def remap_original_state_dict(state_dict):
    '''Map the original Model state_dict keys into the five fixed slots.'''
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith('enc_embedding.'):
            new_key = 'embedding_tokenization.data_embedding.' + key[len('enc_embedding.'):]
        elif key.startswith('predict_linear.'):
            new_key = 'embedding_tokenization.' + key
        elif key.startswith('model.'):
            new_key = 'encoder.blocks.' + key[len('model.'):]
        elif key.startswith('layer_norm.'):
            new_key = 'encoder.' + key
        elif key.startswith('projection.'):
            new_key = 'postprocessing.' + key
        else:
            new_key = key
        remapped[new_key] = value
    return remapped


class TimesNetSlots(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.preprocessing = Preprocessing(configs.task_name)
        self.embedding_tokenization = EmbeddingTokenization(configs)
        self.encoder = Encoder(configs)
        self.decoder = Decoder()
        self.postprocessing = Postprocessing(configs)

    def load_original_state_dict(self, state_dict, strict=True):
        return self.load_state_dict(
            remap_original_state_dict(state_dict), strict=strict
        )

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_dec and x_mark_dec are accepted for source-compatible signatures
        # but are deliberately not consumed, matching the original model.
        if self.task_name == 'classification':
            normalized, means, stdev = self.preprocessing(x_enc, mask)
            tokens = self.embedding_tokenization(normalized, None)
        elif self.task_name == 'imputation':
            normalized, means, stdev = self.preprocessing(x_enc, mask)
            tokens = self.embedding_tokenization(normalized, x_mark_enc)
        else:
            normalized, means, stdev = self.preprocessing(x_enc, mask)
            tokens = self.embedding_tokenization(normalized, x_mark_enc)

        encoded = self.encoder(tokens)
        encoded = self.decoder(encoded)
        return self.postprocessing(
            encoded, means=means, stdev=stdev, x_mark_enc=x_mark_enc
        )
