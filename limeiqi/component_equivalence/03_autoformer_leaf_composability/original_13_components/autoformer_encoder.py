"""Autoformer encoder stack.

Source: layers/Autoformer_EncDec.py Encoder.forward and Autoformer.py encoder construction.
Input: x (B,L,d_model). Output: hidden (B,L,d_model), list of attentions.
No external adapter is used.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoformerEncoder(nn.Module):
    def __init__(self, e_layers, d_model, n_heads, d_ff=None, moving_avg=25,
                 dropout=0.1, activation='relu', factor=1,
                 attention_dropout=0.1, **kwargs):
        super().__init__()
        self.attn_layers = nn.ModuleList([
            _EncoderLayer(d_model, n_heads, d_ff, moving_avg, dropout,
                         activation, factor, attention_dropout)
            for _ in range(e_layers)
        ])
        self.norm = _SeasonalLayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        attns = []
        for layer in self.attn_layers:
            x, attn = layer(x, attn_mask)
            attns.append(attn)
        return self.norm(x), attns


class _EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, moving_avg, dropout, activation, factor, attention_dropout):
        super().__init__()
        d_ff = d_ff or 4*d_model
        self.attention = _AutoCorrelationLayer(d_model, n_heads, factor, attention_dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, 1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, 1, bias=False)
        self.decomp1 = _SeriesDecomposition(moving_avg)
        self.decomp2 = _SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(x, x, x, attn_mask)
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x+y)
        return res, attn

class _AutoCorrelationLayer(nn.Module):
    def __init__(self, d_model, n_heads, factor, attention_dropout):
        super().__init__()
        self.n_heads, self.factor = n_heads, factor
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(attention_dropout)
    def forward(self, q, k, v, attn_mask=None):
        B, L, _ = q.shape
        _, S, _ = k.shape
        H = self.n_heads
        q = self.query_projection(q).view(B, L, H, -1)
        k = self.key_projection(k).view(B, S, H, -1)
        v = self.value_projection(v).view(B, S, H, -1)
        if L > S:
            z = torch.zeros_like(q[:, :(L-S), :])
            k, v = torch.cat([k, z], 1), torch.cat([v, z], 1)
        else:
            k, v = k[:, :L], v[:, :L]
        qf = torch.fft.rfft(q.permute(0,2,3,1).contiguous(), dim=-1)
        kf = torch.fft.rfft(k.permute(0,2,3,1).contiguous(), dim=-1)
        corr = torch.fft.irfft(qf*torch.conj(kf), dim=-1)
        if self.training:
            out = _train(v.permute(0,2,3,1).contiguous(), corr, self.factor)
        else:
            out = _infer(v.permute(0,2,3,1).contiguous(), corr, self.factor)
        out = out.permute(0,3,1,2).contiguous().view(B,L,-1)
        return self.out_projection(out), None


def _train(values, corr, factor):
    h, c, n = values.shape[1:]
    topk = max(1, int(factor*math.log(n)))
    mean = torch.mean(torch.mean(corr, dim=1), dim=1)
    idx = torch.topk(torch.mean(mean, dim=0), topk, dim=-1)[1]
    weights = torch.stack([mean[:,idx[i]] for i in range(topk)], dim=-1)
    weights = torch.softmax(weights, dim=-1)
    result = torch.zeros_like(values).float()
    for i in range(topk):
        result += torch.roll(values, -int(idx[i]), -1)*weights[:,i].view(-1,1,1,1)
    return result


def _infer(values, corr, factor):
    b,h,c,n = values.shape
    topk = max(1, int(factor*math.log(n)))
    mean = torch.mean(torch.mean(corr, dim=1), dim=1)
    weights, delay = torch.topk(mean, topk, dim=-1)
    weights = torch.softmax(weights, dim=-1)
    repeated = values.repeat(1,1,1,2)
    init = torch.arange(n, device=values.device).view(1,1,1,n).repeat(b,h,c,1)
    result = torch.zeros_like(values).float()
    for i in range(topk):
        index = init + delay[:,i].view(b,1,1,1)
        result += torch.gather(repeated, -1, index)*weights[:,i].view(b,1,1,1)
    return result


class _MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=0)
    def forward(self, x):
        front=x[:,0:1].repeat(1,(self.kernel_size-1)//2,1)
        end=x[:,-1:].repeat(1,(self.kernel_size-1)//2,1)
        return self.avg(torch.cat([front,x,end],1).permute(0,2,1)).permute(0,2,1)


class _SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg=_MovingAverage(kernel_size)
    def forward(self,x):
        mean=self.moving_avg(x)
        return x-mean,mean


class _SeasonalLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layernorm=nn.LayerNorm(channels)
    def forward(self,x):
        x_hat=self.layernorm(x)
        bias=torch.mean(x_hat,dim=1).unsqueeze(1).repeat(1,x.shape[1],1)
        return x_hat-bias
