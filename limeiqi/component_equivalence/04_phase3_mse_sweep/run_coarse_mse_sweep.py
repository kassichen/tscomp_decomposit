"""Phase 3: 5-Slot Coarse Component Pool Full-Factorial MSE Sweep & Box-Plot Attribution.

Evaluates all 4 x 3 x 3 x 2 x 2 = 144 combinations of coarse slots on ILI (national_illness.csv):
  - preprocessing:          none | instance_norm | revin | series_decomp
  - embedding_tokenization: linear_time | conv_pos | inverted_var
  - encoder:                linear_mlp | transformer | autocorr
  - decoder:                no_op | cross_attn
  - postprocessing:         linear_head | mlp_head

Outputs (in phase3_sweep/):
  - sweep_results.csv / sweep_results.json
  - slot_attribution.json (per-dimension ANOVA eta^2, mean range, best-MSE gain)
  - fig_phase3_mse_boxplots.png (also copied to report/)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import itertools
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
AGY_ROOT = HERE.parent
REPO_ROOT = AGY_ROOT.parent
REPORT_DIR = AGY_ROOT / "report"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =====================================================================
# Data Loading (Standard chronological 70/10/20 split, train-only scaler)
# =====================================================================

def load_ili_dataloaders(csv_path: Path, seq_len: int = 36, pred_len: int = 24, batch_size: int = 32):
    df = pd.read_csv(csv_path)
    vals = df.iloc[:, 1:].values.astype(np.float32)  # drop date col -> (T, C)
    T, C = vals.shape
    n_train = int(T * 0.7)
    n_test = int(T * 0.2)
    n_val = T - n_train - n_test

    mean = vals[:n_train].mean(axis=0, keepdims=True)
    std = vals[:n_train].std(axis=0, keepdims=True) + 1e-6
    vals_norm = (vals - mean) / std

    def make_windows(arr: np.ndarray):
        xs, ys = [], []
        for i in range(len(arr) - seq_len - pred_len + 1):
            xs.append(arr[i : i + seq_len])
            ys.append(arr[i + seq_len : i + seq_len + pred_len])
        return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)

    train_x, train_y = make_windows(vals_norm[:n_train])
    val_x, val_y = make_windows(vals_norm[n_train - seq_len : n_train + n_val])
    test_x, test_y = make_windows(vals_norm[n_train + n_val - seq_len :])

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, C


# =====================================================================
# Slot 1: Preprocessing (4 coarse choices)
# =====================================================================

class CoarsePreprocessing(nn.Module):
    def __init__(self, mode: str, seq_len: int, pred_len: int, c_in: int, kernel_size: int = 7):
        super().__init__()
        self.mode = mode
        self.c_in = c_in
        if mode == "revin":
            self.affine_w = nn.Parameter(torch.ones(1, 1, c_in))
            self.affine_b = nn.Parameter(torch.zeros(1, 1, c_in))
        elif mode == "series_decomp":
            self.kernel_size = kernel_size
            self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
            self.trend_linear = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor):
        if self.mode == "none":
            return x, {}
        if self.mode == "instance_norm":
            means = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(x - means, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            return (x - means) / stdev, {"means": means, "stdev": stdev}
        if self.mode == "revin":
            means = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(x - means, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x_n = ((x - means) / stdev) * self.affine_w + self.affine_b
            return x_n, {"means": means, "stdev": stdev}
        if self.mode == "series_decomp":
            pad = (self.kernel_size - 1) // 2
            front = x[:, :1, :].repeat(1, pad, 1)
            end = x[:, -1:, :].repeat(1, pad, 1)
            x_pad = torch.cat([front, x, end], dim=1)
            trend = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
            seasonal = x - trend
            trend_pred = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)
            return seasonal, {"trend_pred": trend_pred}
        raise ValueError(self.mode)

    def inverse(self, y: torch.Tensor, state: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "none":
            return y
        if self.mode == "instance_norm":
            return y * state["stdev"] + state["means"]
        if self.mode == "revin":
            return ((y - self.affine_b) / (self.affine_w + 1e-6)) * state["stdev"] + state["means"]
        if self.mode == "series_decomp":
            return y + state["trend_pred"]
        return y


# =====================================================================
# Slot 2: Embedding / Tokenization (3 coarse choices)
# =====================================================================

class CoarseEmbedding(nn.Module):
    def __init__(self, mode: str, seq_len: int, c_in: int, d_model: int):
        super().__init__()
        self.mode = mode
        self.seq_len = seq_len
        self.c_in = c_in
        self.d_model = d_model
        if mode == "linear_time":
            self.proj = nn.Linear(c_in, d_model)
            self.n_tokens = seq_len
        elif mode == "conv_pos":
            self.conv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, padding_mode="circular", bias=False)
            pe = torch.zeros(seq_len, d_model)
            pos = torch.arange(0, seq_len).float().unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))
            self.n_tokens = seq_len
        elif mode == "inverted_var":
            self.proj = nn.Linear(seq_len, d_model)
            self.n_tokens = c_in
        else:
            raise ValueError(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> tokens: (B, N_tok, d_model)
        if self.mode == "linear_time":
            return self.proj(x)
        if self.mode == "conv_pos":
            return self.conv(x.permute(0, 2, 1)).transpose(1, 2) + self.pe
        if self.mode == "inverted_var":
            return self.proj(x.permute(0, 2, 1))
        raise ValueError(self.mode)


# =====================================================================
# Slot 3: Encoder (3 coarse choices)
# =====================================================================

class AutoCorrelationEncoderLayer(nn.Module):
    """Lightweight FFT AutoCorrelation encoder layer (Autoformer mechanism)."""
    def __init__(self, d_model: int, n_heads: int = 4, d_ff: int = 64, factor: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.factor = factor
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.n_heads
        q = self.q_proj(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        k = self.k_proj(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        v = self.v_proj(x).view(B, L, H, D // H).permute(0, 2, 3, 1)
        q_fft = torch.fft.rfft(q, dim=-1)
        k_fft = torch.fft.rfft(k, dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), n=L, dim=-1)
        mean_corr = corr.mean(dim=(1, 2))  # (B, L)
        top_k = max(1, min(L, int(self.factor * math.log(L + 1))))
        weights, indices = torch.topk(mean_corr, top_k, dim=-1)
        weights = torch.softmax(weights, dim=-1)
        agg = torch.zeros_like(v)
        for i in range(top_k):
            shift = int(indices[:, i].float().mean().item())
            rolled = torch.roll(v, shifts=-shift, dims=-1)
            agg = agg + rolled * weights[:, i].view(B, 1, 1, 1)
        out = self.o_proj(agg.permute(0, 3, 1, 2).reshape(B, L, D))
        x = self.norm1(x + out)
        x = self.norm2(x + self.ffn(x))
        return x


class CoarseEncoder(nn.Module):
    def __init__(self, mode: str, n_tokens: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.mode = mode
        if mode == "linear_mlp":
            self.token_mix = nn.Linear(n_tokens, n_tokens)
            self.chan_mix = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        elif mode == "transformer":
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=1)
        elif mode == "autocorr":
            self.enc = AutoCorrelationEncoderLayer(d_model=d_model, n_heads=4, d_ff=d_model * 2, dropout=dropout)
        else:
            raise ValueError(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear_mlp":
            h = self.norm1(x + self.token_mix(x.transpose(1, 2)).transpose(1, 2))
            return self.norm2(h + self.chan_mix(h))
        return self.enc(x)


# =====================================================================
# Slot 4: Decoder (2 coarse choices)
# =====================================================================

class CoarseDecoder(nn.Module):
    def __init__(self, mode: str, n_tokens: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.mode = mode
        if mode == "cross_attn":
            self.queries = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
            layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True)
            self.dec = nn.TransformerDecoder(layer, num_layers=1)

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:
        if self.mode == "no_op":
            return enc_out
        q = self.queries.expand(enc_out.size(0), -1, -1)
        return self.dec(q, enc_out)


# =====================================================================
# Slot 5: Postprocessing / Head (2 coarse choices)
# =====================================================================

class CoarsePostprocessing(nn.Module):
    def __init__(self, mode: str, emb_mode: str, n_tokens: int, d_model: int, pred_len: int, c_out: int):
        super().__init__()
        self.mode = mode
        self.emb_mode = emb_mode
        self.pred_len = pred_len
        self.c_out = c_out
        if emb_mode == "inverted_var":
            # tokens: (B, C, d_model) -> (B, C, pred_len) -> (B, pred_len, C)
            if mode == "linear_head":
                self.head = nn.Linear(d_model, pred_len)
            else:
                self.head = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, pred_len))
        else:
            # tokens: (B, L, d_model) -> pool/project time & channel to (B, pred_len, C)
            self.time_proj = nn.Linear(n_tokens, pred_len)
            if mode == "linear_head":
                self.chan_proj = nn.Linear(d_model, c_out)
            else:
                self.chan_proj = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, c_out))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.emb_mode == "inverted_var":
            return self.head(h).transpose(1, 2)
        h_t = self.time_proj(h.transpose(1, 2)).transpose(1, 2)  # (B, pred_len, d_model)
        return self.chan_proj(h_t)


# =====================================================================
# Unified 5-Slot Assembled Model
# =====================================================================

class FiveSlotModel(nn.Module):
    def __init__(self, pre_mode: str, emb_mode: str, enc_mode: str, dec_mode: str, post_mode: str,
                 seq_len: int = 36, pred_len: int = 24, c_in: int = 7, d_model: int = 32):
        super().__init__()
        self.pre = CoarsePreprocessing(pre_mode, seq_len, pred_len, c_in)
        self.emb = CoarseEmbedding(emb_mode, seq_len, c_in, d_model)
        self.enc = CoarseEncoder(enc_mode, self.emb.n_tokens, d_model)
        self.dec = CoarseDecoder(dec_mode, self.emb.n_tokens, d_model)
        self.post = CoarsePostprocessing(post_mode, emb_mode, self.emb.n_tokens, d_model, pred_len, c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_p, state = self.pre(x)
        tok = self.emb(x_p)
        h = self.enc(tok)
        h = self.dec(h)
        y = self.post(h)
        return self.pre.inverse(y, state)


def train_and_eval(cfg: tuple[str, str, str, str, str], train_loader, val_loader, test_loader,
                   seq_len: int, pred_len: int, c_in: int, d_model: int = 32, epochs: int = 25, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FiveSlotModel(*cfg, seq_len=seq_len, pred_len=pred_len, c_in=c_in, d_model=d_model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.MSELoss()

    best_val = float("inf")
    best_sd = None
    patience = 5
    bad = 0

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_losses = []
        with torch.no_grad():
            for bx, by in val_loader:
                v_losses.append(crit(model(bx), by).item() * len(bx))
        val_mse = sum(v_losses) / len(val_loader.dataset)
        if val_mse < best_val - 1e-5:
            best_val = val_mse
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    se, ae, n = 0.0, 0.0, 0
    with torch.no_grad():
        for bx, by in test_loader:
            pred = model(bx)
            se += float(((pred - by) ** 2).sum())
            ae += float((pred - by).abs().sum())
            n += by.numel()
    test_mse = se / n
    test_mae = ae / n
    return {
        "preprocessing": cfg[0],
        "embedding_tokenization": cfg[1],
        "encoder": cfg[2],
        "decoder": cfg[3],
        "postprocessing": cfg[4],
        "val_mse": round(best_val, 5),
        "test_mse": round(test_mse, 5),
        "test_mae": round(test_mae, 5),
        "params": sum(p.numel() for p in model.parameters()),
    }


def analyze_attribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dims = ["preprocessing", "embedding_tokenization", "encoder", "decoder", "postprocessing"]
    all_mse = np.array([r["test_mse"] for r in rows], dtype=np.float64)
    grand_mean = float(all_mse.mean())
    ss_total = float(((all_mse - grand_mean) ** 2).sum())

    attr: dict[str, Any] = {}
    for d in dims:
        groups: dict[str, list[float]] = {}
        for r in rows:
            groups.setdefault(r[d], []).append(r["test_mse"])
        ss_between = 0.0
        g_stats = {}
        for opt_name, vals in groups.items():
            arr = np.array(vals, dtype=np.float64)
            ss_between += len(arr) * (float(arr.mean()) - grand_mean) ** 2
            g_stats[opt_name] = {
                "count": len(arr),
                "mean": round(float(arr.mean()), 4),
                "median": round(float(np.median(arr)), 4),
                "std": round(float(arr.std()), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
            }
        eta2 = ss_between / ss_total if ss_total > 0 else 0.0
        means = [v["mean"] for v in g_stats.values()]
        mins = [v["min"] for v in g_stats.values()]
        best_opt = min(g_stats.items(), key=lambda kv: kv[1]["mean"])[0]
        attr[d] = {
            "eta2": round(eta2, 4),
            "mean_range": round(max(means) - min(means), 4),
            "best_mse_range": round(max(mins) - min(mins), 4),
            "best_option_by_mean": best_opt,
            "groups": g_stats,
        }
    return attr


def plot_boxplots(rows: list[dict[str, Any]], attr: dict[str, Any]) -> Path:
    dims = [
        ("preprocessing", "1. 预处理 (Preprocessing)"),
        ("embedding_tokenization", "2. 嵌入/Token (Embedding)"),
        ("encoder", "3. 编码器 (Encoder)"),
        ("decoder", "4. 解码器 (Decoder)"),
        ("postprocessing", "5. 后处理/头 (Postprocessing)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=180, facecolor="white")
    axes_flat = axes.flatten()

    palette = ["#1d6fd0", "#0f7b3d", "#7c3aed", "#c2571a"]

    for idx, (d, title) in enumerate(dims):
        ax = axes_flat[idx]
        g_stats = attr[d]["groups"]
        ordered_opts = sorted(g_stats.keys(), key=lambda k: g_stats[k]["median"])
        data = [[r["test_mse"] for r in rows if r[d] == o] for o in ordered_opts]

        bp = ax.boxplot(
            data,
            labels=ordered_opts,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="#c2571a", markeredgecolor="#c2571a", markersize=5.5),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#64748B", linewidth=1.1),
            capprops=dict(color="#64748B", linewidth=1.1),
            flierprops=dict(marker="o", markersize=3.5, markerfacecolor="#94A3B8", alpha=0.5),
        )
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(palette[i % len(palette)])
            patch.set_alpha(0.28)
            patch.set_edgecolor(palette[i % len(palette)])
            patch.set_linewidth(1.5)

        # Overlay jittered points + annotate best (min) MSE
        rng = np.random.default_rng(42)
        for i, vals in enumerate(data, start=1):
            xs = rng.normal(i, 0.06, size=len(vals))
            ax.scatter(xs, vals, s=12, alpha=0.45, color=palette[(i - 1) % len(palette)], zorder=3)
            ax.text(i, min(vals) - 0.06, f"min={min(vals):.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#0f7b3d")

        eta_pct = attr[d]["eta2"] * 100
        ax.set_title(f"{title}\n方差解释度 η² = {eta_pct:.1f}% · 均值极差 = {attr[d]['mean_range']:.2f}", fontsize=10.2, fontweight="bold", color="#0F172A", pad=8)
        ax.set_ylabel("Test MSE（越低越好）", fontsize=8.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8.5)

    # Panel 6: Dimension Importance Ranking (ANOVA eta^2)
    ax6 = axes_flat[5]
    ranked = sorted(dims, key=lambda kv: attr[kv[0]]["eta2"], reverse=True)
    labels = [kv[1].split(". ")[1].split(" (")[0] for kv in ranked]
    eta_vals = [attr[kv[0]]["eta2"] * 100 for kv in ranked]
    colors = ["#c2571a" if v >= 15 else ("#1d6fd0" if v >= 5 else "#94A3B8") for v in eta_vals]
    bars = ax6.barh(labels[::-1], eta_vals[::-1], color=colors[::-1], height=0.55)
    for b, val in zip(bars, eta_vals[::-1]):
        ax6.text(val + 0.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax6.set_xlim(0, max(eta_vals) * 1.25 + 5)
    ax6.set_xlabel("Test MSE 方差解释度 η² (%)", fontsize=9.0)
    ax6.set_title("6. 各槽位维度对 MSE 的影响力排序\n（橙色 = 优先细粒度拆解维度）", fontsize=10.2, fontweight="bold", color="#0F172A", pad=8)
    ax6.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("阶段三：5 固定槽位粗粒度组件池全因子遍历（144 组合 · ILI 数据集 seq36→pred24）MSE 箱线图归因", fontsize=13.0, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = HERE / "fig_phase3_mse_boxplots.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, REPORT_DIR / "fig_phase3_mse_boxplots.png")
    print(f"Saved boxplot -> {out_png}")
    return out_png


_WORKER_DATA: dict[str, Any] = {}


def _init_worker(csv_path_str: str, seq_len: int, pred_len: int, batch_size: int) -> None:
    torch.set_num_threads(1)
    tr, va, te, c_in = load_ili_dataloaders(Path(csv_path_str), seq_len, pred_len, batch_size=batch_size)
    _WORKER_DATA["train"] = tr
    _WORKER_DATA["val"] = va
    _WORKER_DATA["test"] = te
    _WORKER_DATA["c_in"] = c_in
    _WORKER_DATA["seq_len"] = seq_len
    _WORKER_DATA["pred_len"] = pred_len


def _run_one(job: tuple[tuple[str, str, str, str, str], int]) -> dict[str, Any]:
    cfg, epochs = job
    return train_and_eval(
        cfg,
        _WORKER_DATA["train"],
        _WORKER_DATA["val"],
        _WORKER_DATA["test"],
        _WORKER_DATA["seq_len"],
        _WORKER_DATA["pred_len"],
        _WORKER_DATA["c_in"],
        epochs=epochs,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=str(REPO_ROOT / "dataset" / "illness" / "national_illness.csv"))
    parser.add_argument("--seq-len", type=int, default=36)
    parser.add_argument("--pred-len", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    space = list(itertools.product(
        ["none", "instance_norm", "revin", "series_decomp"],
        ["linear_time", "conv_pos", "inverted_var"],
        ["linear_mlp", "transformer", "autocorr"],
        ["no_op", "cross_attn"],
        ["linear_head", "mlp_head"],
    ))
    print(f"[phase3] Starting 6-worker parallel sweep: {len(space)} combinations on ILI (seq={args.seq_len}, pred={args.pred_len}, bs={args.batch_size})", flush=True)

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.csv, args.seq_len, args.pred_len, args.batch_size),
    ) as ex:
        futs = [ex.submit(_run_one, (cfg, args.epochs)) for cfg in space]
        for idx, fut in enumerate(as_completed(futs), start=1):
            rows.append(fut.result())
            if idx % 12 == 0 or idx == len(space):
                best_so_far = min(rows, key=lambda r: r["test_mse"])
                print(
                    f"[phase3] {idx:3d}/{len(space)} ({time.perf_counter()-t0:.0f}s) | "
                    f"best Test MSE={best_so_far['test_mse']:.4f} "
                    f"({best_so_far['preprocessing']}/{best_so_far['embedding_tokenization']}/{best_so_far['encoder']}/{best_so_far['decoder']}/{best_so_far['postprocessing']})",
                    flush=True,
                )

    rows_sorted = sorted(rows, key=lambda r: r["test_mse"])
    attr = analyze_attribution(rows)

    with open(HERE / "sweep_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        w.writeheader()
        w.writerows(rows_sorted)
    (HERE / "sweep_results.json").write_text(json.dumps(rows_sorted, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "slot_attribution.json").write_text(json.dumps(attr, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_boxplots(rows, attr)
    print(f"[phase3] DONE in {time.perf_counter()-t0:.1f}s. Top-3 Test MSE:")
    for r in rows_sorted[:3]:
        print(" ", r)
    print("[phase3] Dimension attribution (eta^2):")
    for k, v in sorted(attr.items(), key=lambda kv: kv[1]["eta2"], reverse=True):
        print(f"  {k:24s} eta2={v['eta2']*100:5.1f}%  mean_range={v['mean_range']:.4f}  best={v['best_option_by_mean']}")


if __name__ == "__main__":
    main()
