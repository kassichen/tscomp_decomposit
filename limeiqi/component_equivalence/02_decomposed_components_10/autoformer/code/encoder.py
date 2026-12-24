import math
import torch
import torch.nn as nn

from common import MyLayerNorm, SeriesDecomposition


class AutoCorrelation(nn.Module):
    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def time_delay_agg_training(self, values, corr):
        head, channel, length = values.shape[1], values.shape[2], values.shape[3]
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack(
            [mean_value[:, index[i]] for i in range(top_k)], dim=-1
        )
        tmp_corr = torch.softmax(weights, dim=-1)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            pattern = torch.roll(values, -int(index[i]), -1)
            weight = tmp_corr[:, i].view(-1, 1, 1, 1).expand(-1, head, channel, length)
            delays_agg = delays_agg + pattern * weight
        return delays_agg

    def time_delay_agg_inference(self, values, corr):
        batch, head, channel, length = values.shape
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        init_index = torch.arange(length, device=values.device)
        init_index = init_index.view(1, 1, 1, length).repeat(batch, head, channel, 1)
        doubled = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            offsets = delay[:, i].view(batch, 1, 1, 1).expand(batch, head, channel, length)
            pattern = torch.gather(doubled, dim=-1, index=init_index + offsets)
            weight = tmp_corr[:, i].view(batch, 1, 1, 1).expand(batch, head, channel, length)
            delays_agg = delays_agg + pattern * weight
        return delays_agg

    def forward(self, queries, keys, values, attn_mask=None):
        b, l, h, e = queries.shape
        s = values.shape[1]
        if l > s:
            zeros = torch.zeros_like(queries[:, : l - s, :]).float()
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :l, :, :]
            keys = keys[:, :l, :, :]
        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 3, 1).contiguous(), dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), dim=-1)
        if self.training:
            aggregated = self.time_delay_agg_training(
                values.permute(0, 2, 3, 1).contiguous(), corr
            )
        else:
            aggregated = self.time_delay_agg_inference(
                values.permute(0, 2, 3, 1).contiguous(), corr
            )
        output = aggregated.permute(0, 3, 1, 2).contiguous()
        if self.output_attention:
            return output, corr.permute(0, 3, 1, 2)
        return output, None


class AutoCorrelationLayer(nn.Module):
    def __init__(self, correlation, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_correlation = correlation
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        b, l, _ = queries.shape
        s = keys.shape[1]
        h = self.n_heads
        queries = self.query_projection(queries).view(b, l, h, -1)
        keys = self.key_projection(keys).view(b, s, h, -1)
        values = self.value_projection(values).view(b, s, h, -1)
        output, attention = self.inner_correlation(queries, keys, values, attn_mask)
        output = output.view(b, l, -1)
        return self.out_projection(output), attention


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, moving_avg=25, dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.functional.relu if activation == "relu" else nn.functional.gelu

    def forward(self, x, attn_mask=None):
        new_x, attention = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        result, _ = self.decomp2(x + y)
        return result, attention


class Encoder(nn.Module):
    def __init__(self, attention_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attention_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attentions = []
        for layer in self.attn_layers:
            x, attention = layer(x, attn_mask=attn_mask)
            attentions.append(attention)
        if self.norm is not None:
            x = self.norm(x)
        return x, attentions


class EncoderComponent(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, e_layers, moving_avg, dropout, activation, factor):
        super().__init__()
        layers = []
        for _ in range(e_layers):
            attention = AutoCorrelationLayer(
                AutoCorrelation(
                    False,
                    factor,
                    attention_dropout=dropout,
                    output_attention=False,
                ),
                d_model,
                n_heads,
            )
            layers.append(
                EncoderLayer(
                    attention,
                    d_model,
                    d_ff,
                    moving_avg,
                    dropout,
                    activation,
                )
            )
        self.encoder = Encoder(layers, norm_layer=MyLayerNorm(d_model))

    def forward(self, x, attn_mask=None):
        return self.encoder(x, attn_mask=attn_mask)
