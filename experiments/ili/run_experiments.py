"""ILI 统一训练评估 + 槽位归因 + 颗粒度细化效果箱线图。

实验分两部分：
  1. 基线：5 粗槽位全因子遍历（144 组合）→ 各槽位维度 ANOVA η²（方差解释度）、
     均值极差、最优下界增益，以及每槽位各组件 MSE 箱线图。
  2. 拓展拆解（颗粒度细化）：依次把 5 个槽位各自分解为两个正交子槽位，
     重复训练评估，输出每个细化槽位的子槽位 MSE 箱线图，以及粗 vs 细的效果对比。

用法：
  python -m experiments.ili.run_experiments --workers 6 --epochs 15
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.ili import slots as S

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = ["#1d6fd0", "#0f7b3d", "#7c3aed", "#c2571a", "#0e7490", "#be185d"]

_DATA = {}


def _init(csv_path, seq_len, pred_len, batch_size):
    torch_set_threads()
    S_rows = S.load_ili(Path(csv_path), seq_len, pred_len, batch_size)
    _DATA["loaders"] = S_rows
    _DATA["c_in"] = S_rows[3]
    _DATA["seq_len"], _DATA["pred_len"] = seq_len, pred_len


def torch_set_threads():
    import torch
    torch.set_num_threads(1)


def _run(job):
    spec, epochs = job
    return S.train_one(spec, _DATA["loaders"], _DATA["seq_len"], _DATA["pred_len"],
                       _DATA["c_in"], epochs=epochs)


def sweep(specs, epochs, workers, csv_path, seq_len, pred_len, batch_size, label):
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(csv_path, seq_len, pred_len, batch_size)) as ex:
        futs = [ex.submit(_run, (sp, epochs)) for sp in specs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 40 == 0 or i == len(specs):
                best = min(rows, key=lambda r: r["test_mse"])
                print(f"[{label}] {i}/{len(specs)} ({time.time()-t0:.0f}s) "
                      f"best Test MSE={best['test_mse']:.4f}", flush=True)
    return rows


def dims_of(rows):
    return [k for k in rows[0] if k not in ("val_mse", "test_mse", "test_mae", "params")]


def attribution(rows):
    dims = dims_of(rows)
    mse = np.array([r["test_mse"] for r in rows], dtype=np.float64)
    gm = float(mse.mean())
    ss_tot = float(((mse - gm) ** 2).sum())
    out = {}
    for d in dims:
        groups = {}
        for r in rows:
            groups.setdefault(r[d], []).append(r["test_mse"])
        ss_b = 0.0
        gstat = {}
        for opt, vals in groups.items():
            a = np.array(vals, dtype=np.float64)
            ss_b += len(a) * (float(a.mean()) - gm) ** 2
            gstat[opt] = {
                "count": len(a), "mean": round(float(a.mean()), 4),
                "median": round(float(np.median(a)), 4),
                "std": round(float(a.std()), 4),
                "min": round(float(a.min()), 4), "max": round(float(a.max()), 4),
            }
        eta2 = ss_b / ss_tot if ss_tot > 0 else 0.0
        means = [v["mean"] for v in gstat.values()]
        mins = [v["min"] for v in gstat.values()]
        # 最优下界增益：最差槽位选项的最优可达 MSE - 最好槽位选项的最优可达 MSE
        best_opt = min(gstat.items(), key=lambda kv: kv[1]["mean"])[0]
        out[d] = {
            "eta2": round(eta2, 4),
            "eta2_pct": round(eta2 * 100, 2),
            "mean_range": round(max(means) - min(means), 4),
            "best_lower_bound_gain": round(max(mins) - min(mins), 4),
            "best_option_by_mean": best_opt,
            "groups": gstat,
        }
    return out


def boxplot(rows, attr, dim_order, title, subtitle, out_png, suptitle_size=12.5):
    n = len(dim_order)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 4.6 * nrows), dpi=160, facecolor="white")
    axes = np.array(axes).reshape(-1)
    for idx, d in enumerate(dim_order):
        ax = axes[idx]
        gstat = attr[d]["groups"]
        ordered = sorted(gstat.keys(), key=lambda k: gstat[k]["median"])
        data = [[r["test_mse"] for r in rows if r[d] == o] for o in ordered]
        bp = ax.boxplot(data, labels=ordered, patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="#c2571a", markeredgecolor="#c2571a", markersize=5),
                        medianprops=dict(color="#0F172A", linewidth=1.7),
                        whiskerprops=dict(color="#64748B", linewidth=1.0),
                        capprops=dict(color="#64748B", linewidth=1.0),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor="#94A3B8", alpha=0.5))
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(PALETTE[i % len(PALETTE)])
            patch.set_alpha(0.28)
            patch.set_edgecolor(PALETTE[i % len(PALETTE)])
            patch.set_linewidth(1.4)
        rng = np.random.default_rng(42)
        for i, vals in enumerate(data, start=1):
            xs = rng.normal(i, 0.05, size=len(vals))
            ax.scatter(xs, vals, s=10, alpha=0.4, color=PALETTE[(i - 1) % len(PALETTE)], zorder=3)
            ax.text(i, min(vals) - 0.04, f"min={min(vals):.2f}", ha="center", va="top",
                    fontsize=7.2, fontweight="bold", color="#0f7b3d")
        ax.set_title(f"{d}\nη²={attr[d]['eta2_pct']:.1f}% · 均值极差={attr[d]['mean_range']:.2f} · "
                     f"最优下界增益={attr[d]['best_lower_bound_gain']:.2f}",
                     fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
        ax.set_ylabel("Test MSE（越低越好）", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8.0)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{title}\n{subtitle}", fontsize=suptitle_size, fontweight="bold", y=0.995, color="#0F172A")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_png.name}", flush=True)


def ranking_bar(attr, dim_order, title, out_png):
    ranked = sorted(dim_order, key=lambda d: attr[d]["eta2"], reverse=True)
    vals = [attr[d]["eta2_pct"] for d in ranked]
    colors = ["#c2571a" if v >= 15 else ("#1d6fd0" if v >= 5 else "#94A3B8") for v in vals]
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=160, facecolor="white")
    bars = ax.barh(ranked[::-1], vals[::-1], color=colors[::-1], height=0.58)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
                fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max(vals) * 1.25 + 5)
    ax.set_xlabel("Test MSE 方差解释度 η² (%)", fontsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_png.name}", flush=True)


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seq-len", type=int, default=36)
    ap.add_argument("--pred-len", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--csv", type=str, default=str(S.CSV))
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    summary = {"baseline": None, "refinements": {}}

    # ---------------- 1. 基线 5 粗槽位 ----------------
    coarse_specs = [dict(zip(S.DIMS, c)) for c in itertools.product(*[S.COARSE_CHOICES[d] for d in S.DIMS])]
    base_rows = sweep(coarse_specs, args.epochs, args.workers, args.csv,
                      args.seq_len, args.pred_len, args.batch_size, "baseline")
    base_rows.sort(key=lambda r: r["test_mse"])
    save_csv(base_rows, RES / "baseline_sweep.csv")
    base_attr = attribution(base_rows)
    (RES / "baseline_attribution.json").write_text(json.dumps(base_attr, ensure_ascii=False, indent=2), encoding="utf-8")
    boxplot(base_rows, base_attr, S.DIMS,
            "基线：5 固定粗槽位全因子遍历的 MSE 箱线图归因",
            f"{len(base_rows)} 组合 · ILI 数据集 seq{args.seq_len}→pred{args.pred_len} · 每槽位各候选组件 MSE 分布",
            FIG / "fig1_baseline_boxplots.png")
    ranking_bar(base_attr, S.DIMS, "基线：各粗槽位维度对 Test MSE 的影响力排序（η²）",
                FIG / "fig2_baseline_ranking.png")
    summary["baseline"] = {
        "n_combos": len(base_rows),
        "best_test_mse": base_rows[0]["test_mse"],
        "best_spec": {k: base_rows[0][k] for k in S.DIMS},
        "attribution": base_attr,
    }
    print(f"[baseline] best={base_rows[0]['test_mse']:.4f} "
          f"η²排序={sorted(((d, base_attr[d]['eta2_pct']) for d in S.DIMS), key=lambda x: -x[1])}", flush=True)

    # ---------------- 2. 逐槽位颗粒度细化 ----------------
    for target in S.DIMS:
        rc = S.REFINE_CHOICES[target]
        sub_dims = list(rc.keys())
        other_dims = [d for d in S.DIMS if d != target]
        specs = []
        for others in itertools.product(*[S.COARSE_CHOICES[d] for d in other_dims]):
            for subs in itertools.product(*[rc[k] for k in sub_dims]):
                sp = dict(zip(other_dims, others))
                sp.update(dict(zip(sub_dims, subs)))
                specs.append(sp)
        rows = sweep(specs, args.epochs, args.workers, args.csv,
                     args.seq_len, args.pred_len, args.batch_size, f"refine:{target}")
        rows.sort(key=lambda r: r["test_mse"])
        tag = target.replace("embedding_tokenization", "embedding").replace("postprocessing", "post")
        save_csv(rows, RES / f"refine_{tag}.csv")
        attr = attribution(rows)
        (RES / f"attribution_refine_{tag}.json").write_text(json.dumps(attr, ensure_ascii=False, indent=2), encoding="utf-8")
        boxplot(rows, attr, sub_dims,
                f"颗粒度细化：{target} 分解为 {len(sub_dims)} 个子槽位",
                f"{len(rows)} 组合 · ILI seq{args.seq_len}→pred{args.pred_len} · "
                f"子槽位 {' × '.join(sub_dims)} 的 MSE 分布",
                FIG / f"fig_refine_{tag}.png", suptitle_size=11.8)
        summary["refinements"][target] = {
            "sub_dims": sub_dims,
            "n_combos": len(rows),
            "best_test_mse": rows[0]["test_mse"],
            "best_spec": {k: rows[0][k] for k in dims_of(rows)},
            "attribution": attr,
        }
        print(f"[refine:{target}] best={rows[0]['test_mse']:.4f}", flush=True)

    # ---------------- 3. 细化效果对比箱线图 ----------------
    comparison( summary, FIG / "fig_refinement_comparison.png")
    (RES / "experiment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] all results saved", flush=True)


def comparison(summary, out_png):
    """粗基线 vs 5 次细化的最优 Test MSE 与维度影响力对比。"""
    labels = ["基线(5粗槽)"] + [f"细化:{d.replace('embedding_tokenization','embedding').replace('postprocessing','post')}"
                             for d in S.DIMS]
    bests = [summary["baseline"]["best_test_mse"]] + [summary["refinements"][d]["best_test_mse"] for d in S.DIMS]
    # 每配置全部组合的 MSE 分布，用于箱线图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8), dpi=160, facecolor="white")
    colors = ["#64748B"] + ["#1d6fd0", "#0f7b3d", "#7c3aed", "#c2571a", "#0e7490"]
    bars = ax1.barh(labels[::-1], bests[::-1], color=colors[::-1], height=0.6)
    for b, v in zip(bars, bests[::-1]):
        ax1.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center",
                 fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("最优 Test MSE（越低越好）", fontsize=9.5)
    ax1.set_title("粗槽位基线 vs 逐槽位颗粒度细化的最优性能", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # 各细化配置中被细化槽位的总 η²（子槽位 η² 之和）对比基线对应槽位 η²
    base_attr = summary["baseline"]["attribution"]
    x = np.arange(len(S.DIMS))
    w = 0.35
    coarse_eta = [base_attr[d]["eta2_pct"] for d in S.DIMS]
    fine_eta = [sum(v["eta2_pct"] for v in summary["refinements"][d]["attribution"].values()) for d in S.DIMS]
    b1 = ax2.bar(x - w / 2, coarse_eta, w, label="粗槽位 η²", color="#94A3B8")
    b2 = ax2.bar(x + w / 2, fine_eta, w, label="细化后子槽位 η² 之和", color="#1d6fd0")
    short = [d.replace("embedding_tokenization", "embedding").replace("postprocessing", "post") for d in S.DIMS]
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("MSE 方差解释度 η² (%)", fontsize=9.5)
    ax2.set_title("细化前后：该槽位维度的方差解释度", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("槽位颗粒度细化的整体效果（ILI 数据集）", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_png.name}", flush=True)


if __name__ == "__main__":
    main()
