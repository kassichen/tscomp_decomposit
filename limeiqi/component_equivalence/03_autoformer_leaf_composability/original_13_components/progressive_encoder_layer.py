"""Autoformer progressive encoder layer.

Source: layers/Autoformer_EncDec.py, EncoderLayer.forward.
Input: x (B,L,d_model), attn_mask None. Output: seasonal (B,L,d_model), attention.
Adapters: internal Conv1d layout changes and attention q/k/v heads.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProgressiveEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, moving_avg=25,
                 dropout=0.1, activation='relu', factor=1,
                 attention_dropout=0.1, **kwargs):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = _AutoCorrelationLayer(d_model, n_heads, factor, attention_dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = _SeriesDecomposition(moving_avg)
        self.decomp2 = _SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(x, x, x, attn_mask)
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res, attn


class _AutoCorrelationLayer(nn.Module):
    def __init__(self, d_model, n_heads, factor, attention_dropout):
        super().__init__()
        self.n_heads = n_heads
        self.factor = factor
        self.query_projection = nn.Linear(d_model, (d_model // n_heads) * n_heads)
        self.key_projection = nn.Linear(d_model, (d_model // n_heads) * n_heads)
        self.value_projection = nn.Linear(d_model, (d_model // n_heads) * n_heads)
        self.out_projection = nn.Linear((d_model // n_heads) * n_heads, d_model)
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        q = self.query_projection(queries).view(B, L, H, -1)
        k = self.key_projection(keys).view(B, S, H, -1)
        v = self.value_projection(values).view(B, S, H, -1)
        if L > S:
            zeros = torch.zeros_like(q[:, :(L-S), :])
            v = torch.cat([v, zeros], dim=1)
            k = torch.cat([k, zeros], dim=1)
        else:
            v = v[:, :L, :, :]
            k = k[:, :L, :, :]
        q_fft = torch.fft.rfft(q.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(k.permute(0, 2, 3, 1).contiguous(), dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), dim=-1)
        if self.training:
            out = _train_aggregate(v.permute(0, 2, 3, 1).contiguous(), corr, self.factor)
        else:
            out = _infer_aggregate(v.permute(0, 2, 3, 1).contiguous(), corr, self.factor)
        out = out.permute(0, 3, 1, 2).contiguous().view(B, L, -1)
        return self.out_projection(out), None


def _train_aggregate(values, corr, factor):
    head, channel, length = values.shape[1], values.shape[2], values.shape[3]
    top_k = max(1, int(factor * math.log(length)))
    mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
    index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
    weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
    tmp_corr = torch.softmax(weights, dim=-1)
    result = torch.zeros_like(values).float()
    for i in range(top_k):
        pattern = torch.roll(values, -int(index[i]), -1)
        result = result + pattern * tmp_corr[:, i].view(-1, 1, 1, 1)
    return result


def _infer_aggregate(values, corr, factor):
    batch, head, channel, length = values.shape
    top_k = max(1, int(factor * math.log(length)))
    mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
    weights, delay = torch.topk(mean_value, top_k, dim=-1)
    tmp_corr = torch.softmax(weights, dim=-1)
    tmp_values = values.repeat(1, 1, 1, 2)
    init = torch.arange(length, device=values.device).view(1, 1, 1, length).repeat(batch, head, channel, 1)
    result = torch.zeros_like(values).float()
    for i in range(top_k):
        index = init + delay[:, i].view(batch, 1, 1, 1)
        result = result + torch.gather(tmp_values, -1, index) * tmp_corr[:, i].view(batch, 1, 1, 1)
    return result


class _MovingAverage(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size, stride=stride, padding=0)
    def forward(self, x):
        front = x[:, 0:1].repeat(1, (self.kernel_size-1)//2, 1)
        end = x[:, -1:].repeat(1, (self.kernel_size-1)//2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class _SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = _MovingAverage(kernel_size)
    def forward(self, x):
        mean = self.moving_avg(x)
        return x - mean, mean
