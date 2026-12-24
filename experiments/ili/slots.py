"""ILI 统一训练评估的 5 槽位组件池 + 颗粒度细化子槽位。

基线（粗粒度）：5 槽位，每槽位若干候选组件，全因子组合。
  preprocessing:          none | instance_norm | revin | series_decomp
  embedding_tokenization: linear_time | conv_pos | inverted_var
  encoder:                linear_mlp | transformer | autocorr
  decoder:                no_op | cross_attn
  postprocessing:         linear_head | mlp_head

颗粒度细化：每次把一个槽位分解为两个正交子槽位（各含候选），其余槽位保持粗粒度。
  preprocessing          -> pre_norm(none|instance_norm|revin) × pre_decomp(none|series_decomp)
  embedding_tokenization -> emb_proj(linear|conv|inverted)     × emb_pos(none|sinusoidal)
  encoder                -> enc_mix(linear_token|attn|autocorr)× enc_ffn(none|mlp)
  decoder                -> dec_query(memory|learned)          × dec_cross(none|cross_attn)
  postprocessing         -> post_head(linear|mlp)              × post_scale(none|learned)

组件实现沿用 limeiqi phase3 已验证的算子，保证数值口径一致。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "dataset" / "illness" / "national_illness.csv"

DIMS = ["preprocessing", "embedding_tokenization", "encoder", "decoder", "postprocessing"]

# 粗粒度候选池
COARSE_CHOICES = {
    "preprocessing": ["none", "instance_norm", "revin", "series_decomp"],
    "embedding_tokenization": ["linear_time", "conv_pos", "inverted_var"],
    "encoder": ["linear_mlp", "transformer", "autocorr"],
    "decoder": ["no_op", "cross_attn"],
    "postprocessing": ["linear_head", "mlp_head"],
}

# 细化：每个槽位 -> 两个子槽位及其候选
REFINE_CHOICES = {
    "preprocessing": {
        "pre_norm": ["none", "instance_norm", "revin"],
        "pre_decomp": ["none", "series_decomp"],
    },
    "embedding_tokenization": {
        "emb_proj": ["linear_time", "conv_pos", "inverted_var"],
        "emb_pos": ["none", "sinusoidal"],
    },
    "encoder": {
        "enc_mix": ["linear_token", "attn", "autocorr"],
        "enc_ffn": ["none", "mlp"],
    },
    "decoder": {
        "dec_query": ["memory", "learned"],
        "dec_cross": ["none", "cross_attn"],
    },
    "postprocessing": {
        "post_head": ["linear_head", "mlp_head"],
        "post_scale": ["none", "learned"],
    },
}


# ---------------------------------------------------------------------- 数据
def load_ili(csv_path: Path = CSV, seq_len: int = 36, pred_len: int = 24,
             batch_size: int = 64):
    df = pd.read_csv(csv_path)
    vals = df.iloc[:, 1:].values.astype(np.float32)  # (T, C)
    T, C = vals.shape
    n_train, n_test = int(T * 0.7), int(T * 0.2)
    n_val = T - n_train - n_test
    mean = vals[:n_train].mean(axis=0, keepdims=True)
    std = vals[:n_train].std(axis=0, keepdims=True) + 1e-6
    vals = (vals - mean) / std

    def windows(arr):
        xs, ys = [], []
        for i in range(len(arr) - seq_len - pred_len + 1):
            xs.append(arr[i:i + seq_len])
            ys.append(arr[i + seq_len:i + seq_len + pred_len])
        return (torch.tensor(np.array(xs), dtype=torch.float32),
                torch.tensor(np.array(ys), dtype=torch.float32))

    tr_x, tr_y = windows(vals[:n_train])
    va_x, va_y = windows(vals[n_train - seq_len:n_train + n_val])
    te_x, te_y = windows(vals[n_train + n_val - seq_len:])
    return (DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(va_x, va_y), batch_size=batch_size, shuffle=False),
            DataLoader(TensorDataset(te_x, te_y), batch_size=batch_size, shuffle=False), C)


# ---------------------------------------------------------------------- 算子
def _norm_stats(x):
    means = x.mean(dim=1, keepdim=True).detach()
    stdev = torch.sqrt(torch.var(x - means, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
    return means, stdev


class PreNorm(nn.Module):
    def __init__(self, mode, c_in):
        super().__init__()
        self.mode = mode
        if mode == "revin":
            self.affine_w = nn.Parameter(torch.ones(1, 1, c_in))
            self.affine_b = nn.Parameter(torch.zeros(1, 1, c_in))

    def forward(self, x, state):
        if self.mode == "none":
            return x
        means, stdev = _norm_stats(x)
        state["means"], state["stdev"] = means, stdev
        xn = (x - means) / stdev
        if self.mode == "revin":
            xn = xn * self.affine_w + self.affine_b
        return xn

    def inverse(self, y, state):
        if self.mode == "none":
            return y
        if self.mode == "instance_norm":
            return y * state["stdev"] + state["means"]
        return ((y - self.affine_b) / (self.affine_w + 1e-6)) * state["stdev"] + state["means"]


class PreDecomp(nn.Module):
    def __init__(self, mode, seq_len, pred_len):
        super().__init__()
        self.mode = mode
        self.c_in = None
        if mode == "series_decomp":
            self.avg = nn.AvgPool1d(kernel_size=7, stride=1, padding=0)
            self.trend_linear = nn.Linear(seq_len, pred_len)

    def forward(self, x, state):
        if self.mode == "none":
            return x
        front = x[:, :1, :].repeat(1, 3, 1)
        end = x[:, -1:, :].repeat(1, 3, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        trend = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        state["trend_pred"] = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return x - trend

    def inverse(self, y, state):
        if self.mode == "series_decomp" and "trend_pred" in state:
            return y + state["trend_pred"]
        return y


class EmbProj(nn.Module):
    def __init__(self, mode, seq_len, c_in, d_model):
        super().__init__()
        self.mode = mode
        self.n_tokens = seq_len if mode != "inverted_var" else c_in
        if mode == "linear_time":
            self.proj = nn.Linear(c_in, d_model)
        elif mode == "conv_pos":
            self.conv = nn.Conv1d(c_in, d_model, 3, padding=1, padding_mode="circular", bias=False)
        elif mode == "inverted_var":
            self.proj = nn.Linear(seq_len, d_model)
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode == "linear_time":
            return self.proj(x)
        if self.mode == "conv_pos":
            return self.conv(x.permute(0, 2, 1)).transpose(1, 2)
        return self.proj(x.permute(0, 2, 1))  # inverted_var


class EmbPos(nn.Module):
    def __init__(self, mode, n_tokens, d_model):
        super().__init__()
        self.mode = mode
        if mode == "sinusoidal":
            pe = torch.zeros(n_tokens, d_model)
            pos = torch.arange(0, n_tokens).float().unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe if self.mode == "sinusoidal" else x


class AutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads=4, factor=2, dropout=0.1):
        super().__init__()
        self.n_heads, self.factor = n_heads, factor
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        H = self.n_heads
        q = self.q(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        k = self.k(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        v = self.v(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        corr = torch.fft.irfft(torch.fft.rfft(q, dim=-1) * torch.conj(torch.fft.rfft(k, dim=-1)), n=L, dim=-1)
        mc = corr.mean(dim=(1, 2))
        tk = max(1, min(L, int(self.factor * math.log(L + 1))))
        w, idx = torch.topk(mc, tk, dim=-1)
        w = torch.softmax(w, dim=-1)
        agg = torch.zeros_like(v)
        for i in range(tk):
            shift = int(idx[:, i].float().mean().item())
            agg = agg + torch.roll(v, shifts=-shift, dims=-1) * w[:, i].view(B, 1, 1, 1)
        return self.o(self.dropout(agg.permute(0, 3, 1, 2).reshape(B, L, D)))


class EncMix(nn.Module):
    def __init__(self, mode, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.mode = mode
        if mode == "linear_token":
            self.token_mix = nn.Linear(n_tokens, n_tokens)
            self.norm = nn.LayerNorm(d_model)
        elif mode == "attn":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=1)
        elif mode == "autocorr":
            self.enc = AutoCorrelation(d_model, dropout=dropout)
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode == "linear_token":
            return self.norm(x + self.token_mix(x.transpose(1, 2)).transpose(1, 2))
        return self.enc(x)


class EncFFN(nn.Module):
    def __init__(self, mode, d_model, dropout=0.1):
        super().__init__()
        self.mode = mode
        if mode == "mlp":
            self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            self.norm = nn.LayerNorm(d_model)
        elif mode != "none":
            raise ValueError(mode)

    def forward(self, x):
        return self.norm(x + self.ffn(x)) if self.mode == "mlp" else x


class DecQuery(nn.Module):
    def __init__(self, mode, n_tokens, d_model):
        super().__init__()
        self.mode = mode
        if mode == "learned":
            self.queries = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

    def forward(self, enc_out):
        return self.queries.expand(enc_out.size(0), -1, -1) if self.mode == "learned" else enc_out


class DecCross(nn.Module):
    def __init__(self, mode, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.mode = mode
        if mode == "cross_attn":
            layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True)
            self.dec = nn.TransformerDecoder(layer, num_layers=1)

    def forward(self, q_or_enc, enc_out):
        if self.mode == "none":
            return q_or_enc
        q = q_or_enc if q_or_enc.shape == enc_out.shape else enc_out
        return self.dec(q, enc_out)


class PostHead(nn.Module):
    def __init__(self, mode, emb_mode, n_tokens, d_model, pred_len, c_out):
        super().__init__()
        self.mode, self.emb_mode = mode, emb_mode
        if emb_mode == "inverted_var":
            if mode == "linear_head":
                self.head = nn.Linear(d_model, pred_len)
            else:
                self.head = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                          nn.Linear(d_model * 2, pred_len))
        else:
            self.time_proj = nn.Linear(n_tokens, pred_len)
            if mode == "linear_head":
                self.chan_proj = nn.Linear(d_model, c_out)
            else:
                self.chan_proj = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                               nn.Linear(d_model * 2, c_out))

    def forward(self, h):
        if self.emb_mode == "inverted_var":
            return self.head(h).transpose(1, 2)
        h_t = self.time_proj(h.transpose(1, 2)).transpose(1, 2)
        return self.chan_proj(h_t)


# ---------------------------------------------------------------------- 统一装配
class SlotModel(nn.Module):
    """按 spec 装配的模型。spec: dict[dim -> choice]（粗）或 spec 带子槽位键（细化）。"""

    def __init__(self, spec, seq_len=36, pred_len=24, c_in=7, d_model=32):
        super().__init__()
        self.spec = spec
        self.seq_len, self.pred_len, self.d_model = seq_len, pred_len, d_model
        emb_mode = spec.get("emb_proj") or spec.get("embedding_tokenization") or "linear_time"
        n_tokens = c_in if emb_mode == "inverted_var" else seq_len
        self.emb_mode, self.n_tokens = emb_mode, n_tokens

        # preprocessing
        if "preprocessing" in spec:
            c = spec["preprocessing"]
            self.pre_norm = PreNorm("revin" if c == "revin" else
                                    ("instance_norm" if c == "instance_norm" else "none"), c_in)
            self.pre_decomp = PreDecomp("series_decomp" if c == "series_decomp" else "none",
                                        seq_len, pred_len)
        else:
            self.pre_norm = PreNorm(spec["pre_norm"], c_in)
            self.pre_decomp = PreDecomp(spec["pre_decomp"], seq_len, pred_len)

        # embedding
        if "embedding_tokenization" in spec:
            ec = spec["embedding_tokenization"]
            em = "conv_pos" if ec == "conv_pos" else ("inverted_var" if ec == "inverted_var" else "linear_time")
            self.emb_proj = EmbProj(em, seq_len, c_in, d_model)
            self.emb_pos = EmbPos("sinusoidal" if ec == "conv_pos" else "none", n_tokens, d_model)
        else:
            self.emb_proj = EmbProj(spec["emb_proj"], seq_len, c_in, d_model)
            self.emb_pos = EmbPos(spec["emb_pos"], n_tokens, d_model)

        # encoder
        if "encoder" in spec:
            c = spec["encoder"]
            self.enc_mix = EncMix("linear_token" if c == "linear_mlp" else
                                  ("attn" if c == "transformer" else "autocorr"), n_tokens, d_model)
            self.enc_ffn = EncFFN("none", d_model)  # 与 phase3 口径一致：粗粒度不再叠加 FFN
        else:
            self.enc_mix = EncMix(spec["enc_mix"], n_tokens, d_model)
            self.enc_ffn = EncFFN(spec["enc_ffn"], d_model)

        # decoder
        if "decoder" in spec:
            c = spec["decoder"]
            self.dec_query = DecQuery("learned" if c == "cross_attn" else "memory", n_tokens, d_model)
            self.dec_cross = DecCross("cross_attn" if c == "cross_attn" else "none", n_tokens, d_model)
        else:
            self.dec_query = DecQuery(spec["dec_query"], n_tokens, d_model)
            self.dec_cross = DecCross(spec["dec_cross"], n_tokens, d_model)

        # postprocessing
        if "postprocessing" in spec:
            self.post_head = PostHead(spec["postprocessing"], emb_mode, n_tokens, d_model, pred_len, c_in)
            self.post_scale_mode = "none"
        else:
            self.post_head = PostHead(spec["post_head"], emb_mode, n_tokens, d_model, pred_len, c_in)
            self.post_scale_mode = spec["post_scale"]
            if self.post_scale_mode == "learned":
                self.post_scale = nn.Parameter(torch.ones(1, 1, c_in))

    def forward(self, x):
        state = {}
        h = self.pre_decomp(self.pre_norm(x, state), state)
        h = self.emb_pos(self.emb_proj(h))
        h = self.enc_ffn(self.enc_mix(h))
        q = self.dec_query(h)
        h = self.dec_cross(q, h)
        y = self.post_head(h)
        y = self.pre_decomp.inverse(y, state)
        y = self.pre_norm.inverse(y, state)
        if self.post_scale_mode == "learned":
            y = y * self.post_scale
        return y


def make_spec(choices: dict) -> dict:
    return dict(choices)


def train_one(spec, loaders, seq_len=36, pred_len=24, c_in=7, d_model=32,
              epochs=15, seed=42):
    tr, va, te, _c_in = loaders
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SlotModel(spec, seq_len, pred_len, c_in, d_model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.MSELoss()
    best_val, best_sd, patience, bad = float("inf"), None, 5, 0
    for _ in range(epochs):
        model.train()
        for bx, by in tr:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bx, by in va:
                vl += crit(model(bx), by).item() * len(bx)
        v = vl / len(va.dataset)
        if v < best_val - 1e-5:
            best_val, best_sd, bad = v, {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    se, ae, n = 0.0, 0.0, 0
    with torch.no_grad():
        for bx, by in te:
            p = model(bx)
            se += float(((p - by) ** 2).sum())
            ae += float((p - by).abs().sum())
            n += by.numel()
    rec = dict(spec)
    rec.update({"val_mse": round(best_val, 5), "test_mse": round(se / n, 5),
                "test_mae": round(ae / n, 5),
                "params": sum(p.numel() for p in model.parameters())})
    return rec
