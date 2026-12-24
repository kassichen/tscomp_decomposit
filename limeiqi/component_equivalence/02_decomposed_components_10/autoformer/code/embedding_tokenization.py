import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        return self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.embedding = nn.Embedding(c_in, d_model)
        self.embedding.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.embedding(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="fixed", freq="h"):
        super().__init__()
        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13
        embedding_class = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embedding = embedding_class(minute_size, d_model)
        self.hour_embedding = embedding_class(hour_size, d_model)
        self.weekday_embedding = embedding_class(weekday_size, d_model)
        self.day_embedding = embedding_class(day_size, d_model)
        self.month_embedding = embedding_class(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute = self.minute_embedding(x[:, :, 4]) if hasattr(self, "minute_embedding") else 0.0
        hour = self.hour_embedding(x[:, :, 3])
        weekday = self.weekday_embedding(x[:, :, 2])
        day = self.day_embedding(x[:, :, 1])
        month = self.month_embedding(x[:, :, 0])
        return hour + weekday + day + month + minute


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super().__init__()
        freq_map = {
            "h": 4,
            "t": 5,
            "s": 6,
            "m": 1,
            "a": 1,
            "w": 2,
            "d": 3,
            "b": 3,
        }
        self.embedding = nn.Linear(freq_map[freq], d_model, bias=False)

    def forward(self, x):
        return self.embedding(x)


class DataEmbeddingWithoutPosition(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.temporal_embedding = (
            TimeFeatureEmbedding(d_model, embed_type, freq)
            if embed_type == "timeF"
            else TemporalEmbedding(d_model, embed_type, freq)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mark=None):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class EmbeddingTokenization(nn.Module):
    def __init__(self, enc_in, dec_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super().__init__()
        self.enc_embedding = DataEmbeddingWithoutPosition(
            enc_in, d_model, embed_type, freq, dropout
        )
        self.dec_embedding = DataEmbeddingWithoutPosition(
            dec_in, d_model, embed_type, freq, dropout
        )

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        if x_dec is None:
            return enc_out, None
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        return enc_out, dec_out
