"""Autoformer multi-head AutoCorrelation block.

Source: layers/AutoCorrelation.py, AutoCorrelation and AutoCorrelationLayer.
Input: queries (B,L,d_model), keys/values (B,S,d_model), attn_mask None.
Output: context (B,L,d_model) and correlation attention (B,H,L,S) or None.
No external adapter is required.
"""
import math
import torch
import torch.nn as nn


class AutoCorrelationBlock(nn.Module):
    def __init__(self, d_model, n_heads, factor=1, attention_dropout=0.1,
                 output_attention=False, **kwargs):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.n_heads = n_heads
        self.factor = factor
        self.mask_flag = kwargs.get('mask_flag', True)
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, _ = queries.shape
        _, S, _, _ = values.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        if L > S:
            zeros = torch.zeros_like(queries[:, :(L - S), :])
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 3, 1).contiguous(), dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), dim=-1)

        if self.training:
            V = self._training_aggregate(values.permute(0, 2, 3, 1).contiguous(), corr)
        else:
            V = self._inference_aggregate(values.permute(0, 2, 3, 1).contiguous(), corr)
        V = V.permute(0, 3, 1, 2).contiguous().view(B, L, -1)
        out = self.out_projection(V)
        attention = corr.permute(0, 3, 1, 2) if self.output_attention else None
        return out, attention

    def _training_aggregate(self, values, corr):
        head, channel, length = values.shape[1], values.shape[2], values.shape[3]
        top_k = max(1, int(self.factor * math.log(length)))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        delays_agg = torch.zeros_like(values).float()
        tmp_values = values
        for i in range(top_k):
            pattern = torch.roll(tmp_values, -int(index[i]), -1)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].unsqueeze(1).unsqueeze(1).unsqueeze(1)
                .repeat(1, head, channel, length)
            )
        return delays_agg

    def _inference_aggregate(self, values, corr):
        batch, head, channel, length = values.shape
        init_index = torch.arange(length, device=values.device).view(1, 1, 1, length)
        init_index = init_index.repeat(batch, head, channel, 1)
        top_k = max(1, int(self.factor * math.log(length)))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            tmp_delay = init_index + delay[:, i].view(batch, 1, 1, 1)
            pattern = torch.gather(tmp_values, dim=-1, index=tmp_delay)
            delays_agg = delays_agg + pattern * (
                tmp_corr[:, i].view(batch, 1, 1, 1)
            )
        return delays_agg
