"""Phase 3 Deep Statistical Attribution on 144 Full-Factorial Coarse Combinations.

Computes:
  1. Per-dimension & per-option full distribution metrics:
     mean, median, std, variance, IQR, P10 (upper-bound performance), min (best), P90, max.
  2. Outlier detection (global & per-group IQR rule):
     identifies positive outlier combinations (unusually strong) and negative outlier combinations (unusually bad).
  3. Fixed-other-dimensions (ceteris paribus) paired replacement analysis:
     holding the other 4 slots strictly identical, computes paired ΔMSE = MSE(opt) - MSE(baseline),
     win rate (%), median ΔMSE, mean ΔMSE, std of ΔMSE, and paired Wilcoxon signed-rank p-value.
  4. Two-way interaction ANOVA (all 10 pairs of slots):
     exact balanced full-factorial decomposition into main effects SS_A + SS_B and interaction SS_{AxB},
     reporting eta^2_{AxB} and synergy/antagonism tables.
  5. Generates `fig_phase3_deep_attribution.png` (also copied to report/) and `deep_attribution.json`.
"""

from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE.parent / "report"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIMS = [
    "preprocessing",
    "embedding_tokenization",
    "encoder",
    "decoder",
    "postprocessing",
]
DIM_CN = {
    "preprocessing": "预处理",
    "embedding_tokenization": "嵌入/Token",
    "encoder": "编码器",
    "decoder": "解码器",
    "postprocessing": "后处理",
}


def compute_distribution_stats(df: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for d in DIMS:
        grp_stats = {}
        for opt, sub in df.groupby(d):
            vals = sub["test_mse"].values
            q1, q3 = np.percentile(vals, [25, 75])
            p10, p90 = np.percentile(vals, [10, 90])
            iqr = q3 - q1
            hi_fence = q3 + 1.5 * iqr
            lo_fence = q1 - 1.5 * iqr
            hi_out = sub[sub["test_mse"] > hi_fence]
            lo_out = sub[sub["test_mse"] < lo_fence]
            grp_stats[opt] = {
                "count": int(len(vals)),
                "mean": round(float(vals.mean()), 4),
                "median": round(float(np.median(vals)), 4),
                "std": round(float(vals.std(ddof=1)), 4),
                "var": round(float(vals.var(ddof=1)), 4),
                "iqr": round(float(iqr), 4),
                "p10_upper_bound": round(float(p10), 4),  # lower MSE = higher upper bound
                "min_best": round(float(vals.min()), 4),
                "p90_worst": round(float(p90), 4),
                "max_worst": round(float(vals.max()), 4),
                "n_high_outliers": int(len(hi_out)),
                "n_low_outliers": int(len(lo_out)),
            }
        # Dimension-level impact on mean, std, upper bound (P10), best (min)
        means = [v["mean"] for v in grp_stats.values()]
        stds = [v["std"] for v in grp_stats.values()]
        p10s = [v["p10_upper_bound"] for v in grp_stats.values()]
        mins = [v["min_best"] for v in grp_stats.values()]
        out[d] = {
            "mean_span": round(max(means) - min(means), 4),
            "std_span": round(max(stds) - min(stds), 4),
            "p10_span": round(max(p10s) - min(p10s), 4),
            "best_span": round(max(mins) - min(mins), 4),
            "lowest_var_option": min(grp_stats.items(), key=lambda kv: kv[1]["std"])[0],
            "highest_var_option": max(grp_stats.items(), key=lambda kv: kv[1]["std"])[0],
            "best_p10_option": min(grp_stats.items(), key=lambda kv: kv[1]["p10_upper_bound"])[0],
            "best_min_option": min(grp_stats.items(), key=lambda kv: kv[1]["min_best"])[0],
            "options": grp_stats,
        }
    return out


def detect_outliers(df: pd.DataFrame) -> dict[str, Any]:
    # 1. Global IQR & Z-score
    vals = df["test_mse"].values
    q1, q3 = np.percentile(vals, [25, 75])
    iqr = q3 - q1
    global_hi = df[df["test_mse"] > q3 + 1.5 * iqr].sort_values("test_mse", ascending=False)

    # 2. Within-preprocessing-group outliers (more informative since preprocessing explains 81.4% variance!)
    within_hi = []
    within_lo = []
    for pre_opt, sub in df.groupby("preprocessing"):
        v = sub["test_mse"].values
        pq1, pq3 = np.percentile(v, [25, 75])
        piqr = pq3 - pq1
        for _, row in sub[sub["test_mse"] > pq3 + 1.5 * piqr].sort_values("test_mse", ascending=False).iterrows():
            within_hi.append({
                "combo": f"{row['preprocessing']}/{row['embedding_tokenization']}/{row['encoder']}/{row['decoder']}/{row['postprocessing']}",
                "test_mse": round(float(row["test_mse"]), 4),
                "group": pre_opt,
                "group_median": round(float(np.median(v)), 4),
                "excess_over_fence": round(float(row["test_mse"] - (pq3 + 1.5 * piqr)), 4),
            })
        for _, row in sub[sub["test_mse"] < pq1 - 1.5 * piqr].sort_values("test_mse").iterrows():
            within_lo.append({
                "combo": f"{row['preprocessing']}/{row['embedding_tokenization']}/{row['encoder']}/{row['decoder']}/{row['postprocessing']}",
                "test_mse": round(float(row["test_mse"]), 4),
                "group": pre_opt,
                "group_median": round(float(np.median(v)), 4),
                "gain_below_fence": round(float((pq1 - 1.5 * piqr) - row["test_mse"]), 4),
            })

    return {
        "global_high_outliers": [
            {
                "combo": f"{r['preprocessing']}/{r['embedding_tokenization']}/{r['encoder']}/{r['decoder']}/{r['postprocessing']}",
                "test_mse": round(float(r["test_mse"]), 4),
            }
            for _, r in global_hi.iterrows()
        ],
        "within_preproc_bad_outliers": within_hi[:8],
        "within_preproc_good_outliers": within_lo[:8],
    }


def paired_ceteris_paribus(df: pd.DataFrame) -> dict[str, Any]:
    """Fix the other 4 dimensions identically and compare option B vs baseline A."""
    baselines = {
        "preprocessing": "none",
        "embedding_tokenization": "linear_time",
        "encoder": "linear_mlp",
        "decoder": "no_op",
        "postprocessing": "linear_head",
    }
    results: dict[str, Any] = {}
    for d in DIMS:
        other_dims = [x for x in DIMS if x != d]
        base_opt = baselines[d]
        base_df = df[df[d] == base_opt].set_index(other_dims)["test_mse"]
        comp_list = []
        for opt in sorted(df[d].unique()):
            if opt == base_opt:
                continue
            opt_df = df[df[d] == opt].set_index(other_dims)["test_mse"]
            aligned = pd.concat([base_df.rename("base"), opt_df.rename("opt")], axis=1).dropna()
            delta = (aligned["opt"] - aligned["base"]).values  # negative = improvement!
            win_rate = float((delta < 0).mean() * 100.0)
            try:
                _, pval = stats.wilcoxon(delta)
                pval = float(pval)
            except Exception:
                pval = 1.0
            # Classify effect direction
            mean_d = float(delta.mean())
            if pval < 0.05 and mean_d < -0.5:
                verdict = "强正向"
            elif pval < 0.05 and mean_d < -0.1:
                verdict = "显著正向"
            elif pval < 0.05 and mean_d > 0.1:
                verdict = "显著负向"
            else:
                verdict = "中性/弱影响"
            comp_list.append({
                "from": base_opt,
                "to": opt,
                "n_pairs": int(len(delta)),
                "mean_delta_mse": round(mean_d, 4),
                "median_delta_mse": round(float(np.median(delta)), 4),
                "std_delta_mse": round(float(delta.std(ddof=1)), 4),
                "best_delta_mse": round(float(delta.min()), 4),
                "worst_delta_mse": round(float(delta.max()), 4),
                "win_rate_pct": round(win_rate, 1),
                "wilcoxon_p": float(f"{pval:.2e}"),
                "verdict": verdict,
            })
        results[d] = {"baseline": base_opt, "comparisons": comp_list}
    return results


def two_way_interactions(df: pd.DataFrame) -> dict[str, Any]:
    """Exact balanced full-factorial ANOVA decomposition: main effects + all 10 two-way interactions."""
    y = df["test_mse"].values
    grand_mean = float(y.mean())
    ss_total = float(((y - grand_mean) ** 2).sum())

    main_ss = {}
    for d in DIMS:
        ss = 0.0
        for _, sub in df.groupby(d):
            ss += len(sub) * (float(sub["test_mse"].mean()) - grand_mean) ** 2
        main_ss[d] = ss

    inter_list = []
    for d1, d2 in itertools.combinations(DIMS, 2):
        # Cell means
        m1 = df.groupby(d1)["test_mse"].mean()
        m2 = df.groupby(d2)["test_mse"].mean()
        ss_int = 0.0
        cell_table = {}
        for (k1, k2), sub in df.groupby([d1, d2]):
            cm = float(sub["test_mse"].mean())
            expected_add = float(m1[k1] + m2[k2] - grand_mean)
            ss_int += len(sub) * (cm - expected_add) ** 2
            cell_table.setdefault(k1, {})[k2] = {
                "mean": round(cm, 4),
                "min": round(float(sub["test_mse"].min()), 4),
                "std": round(float(sub["test_mse"].std(ddof=1)), 4),
                "synergy": round(cm - expected_add, 4),  # negative = positive synergy!
            }
        eta2_int = ss_int / ss_total if ss_total > 0 else 0.0
        inter_list.append({
            "pair": f"{d1} × {d2}",
            "dim1": d1,
            "dim2": d2,
            "eta2_interaction": round(eta2_int, 4),
            "eta2_pct": round(eta2_int * 100.0, 2),
            "cells": cell_table,
        })
    inter_list.sort(key=lambda x: x["eta2_interaction"], reverse=True)
    return {
        "main_effects_eta2_pct": {d: round(main_ss[d] / ss_total * 100.0, 2) for d in DIMS},
        "total_main_pct": round(sum(main_ss.values()) / ss_total * 100.0, 2),
        "total_2way_pct": round(sum(x["eta2_pct"] for x in inter_list), 2),
        "residual_higher_order_pct": round(100.0 - sum(main_ss.values()) / ss_total * 100.0 - sum(x["eta2_pct"] for x in inter_list), 2),
        "pairs": inter_list,
    }


def plot_deep_attribution(df: pd.DataFrame, paired: dict, inter: dict) -> Path:
    fig = plt.figure(figsize=(17.0, 9.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], wspace=0.26, hspace=0.34)

    # ------------------------------------------------------------------
    # Panel A: Ceteris-Paribus Paired ΔMSE & Win Rate (Fixed Other 4 Dims)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    labels, means, meds, wins, cols = [], [], [], [], []
    for d in DIMS:
        for c in paired[d]["comparisons"]:
            labels.append(f"{DIM_CN[d]}: {c['from']}→{c['to']}")
            means.append(c["mean_delta_mse"])
            meds.append(c["median_delta_mse"])
            wins.append(c["win_rate_pct"])
            if c["mean_delta_mse"] < -0.5:
                cols.append("#A78BFA")  # soft lavender-purple (strong positive)
            elif c["mean_delta_mse"] < -0.1:
                cols.append("#C4B5FD")  # lighter lavender (moderate positive)
            elif c["mean_delta_mse"] > 0.1:
                cols.append("#F5B8C8")  # soft pastel rose (negative)
            else:
                cols.append("#E2E8F0")  # soft cool gray (neutral)

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, means, color=cols, edgecolor="#7C3AED", linewidth=0.6, height=0.62, alpha=0.92)
    ax1.axvline(0, color="#0F172A", linewidth=1.2)
    for idx, (b, m, w) in enumerate(zip(bars, means, wins)):
        x_txt = m - 0.08 if m < 0 else m + 0.08
        ha = "right" if m < 0 else "left"
        ax1.text(x_txt, idx, f"{m:+.2f} (胜率{w:.0f}%)", va="center", ha=ha, fontsize=7.6, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(min(means) - 1.35, max(means) + 1.15)
    ax1.set_xlabel("固定其余 4 维后的配对 ΔMSE（负值 = 替换后更优）", fontsize=8.8)
    ax1.set_title("A. 控制变量配对替换效应（均值 ΔMSE 与配对胜率）", fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Main Effects vs Two-Way Interaction Effects (ANOVA η²)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    top_inter = inter["pairs"][:6]
    bar_labels = [f"[主效应] {DIM_CN[d]}" for d in ["preprocessing", "embedding_tokenization", "encoder"]] + [
        f"[交互] {DIM_CN[p['dim1']]}×{DIM_CN[p['dim2']]}" for p in top_inter
    ]
    bar_vals = [inter["main_effects_eta2_pct"][d] for d in ["preprocessing", "embedding_tokenization", "encoder"]] + [
        p["eta2_pct"] for p in top_inter
    ]
    bar_cols = ["#9F7AEA", "#B794F4", "#D6BCFA"] + ["#C4B5FD" if p["eta2_pct"] >= 2.0 else "#E9D8FD" for p in top_inter]
    yp2 = np.arange(len(bar_labels))
    b2 = ax2.barh(yp2, bar_vals, color=bar_cols, edgecolor="#7C3AED", linewidth=0.6, height=0.6)
    for idx, val in enumerate(bar_vals):
        ax2.text(val + 0.8, idx, f"{val:.2f}%", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax2.set_yticks(yp2)
    ax2.set_yticklabels(bar_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(bar_vals) * 1.18)
    ax2.set_xlabel("方差解释度 η² (%)", fontsize=8.8)
    ax2.set_title(f"B. 主效应 vs 二阶交互效应分解（主效应 {inter['total_main_pct']:.1f}% · 二阶交互 {inter['total_2way_pct']:.1f}%）", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel C & D: Top-2 Strongest Interaction Heatmaps (Soft Lavender Palette)
    # ------------------------------------------------------------------
    pastel_purple_cmap = LinearSegmentedColormap.from_list(
        "pastel_lavender",
        ["#F5F3FF", "#EDE9FE", "#DDD6FE", "#C4B5FD", "#A78BFA"],
    )
    for panel_idx, ax in enumerate([fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]):
        p = inter["pairs"][panel_idx]
        d1, d2 = p["dim1"], p["dim2"]
        k1s = sorted(p["cells"].keys())
        k2s = sorted(p["cells"][k1s[0]].keys())
        mat = np.array([[p["cells"][r][c]["mean"] for c in k2s] for r in k1s])
        im = ax.imshow(mat, cmap=pastel_purple_cmap, aspect="auto")
        for r_i, r_k in enumerate(k1s):
            for c_i, c_k in enumerate(k2s):
                cell = p["cells"][r_k][c_k]
                syn = cell["synergy"]
                txt = f"μ={cell['mean']:.2f}\nmin={cell['min']:.2f}\n(协同{syn:+.2f})"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E1B4B")
        # Subtle white gridlines between heatmap cells
        ax.set_xticks(np.arange(-0.5, len(k2s), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(k1s), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks(range(len(k2s)))
        ax.set_xticklabels(k2s, fontsize=8.5, fontweight="bold")
        ax.set_yticks(range(len(k1s)))
        ax.set_yticklabels(k1s, fontsize=8.5, fontweight="bold")
        ax.set_xlabel(DIM_CN[d2], fontsize=9.0, fontweight="bold")
        ax.set_ylabel(DIM_CN[d1], fontsize=9.0, fontweight="bold")
        letter = "C" if panel_idx == 0 else "D"
        ax.set_title(f"{letter}. Top-{panel_idx+1} 强交互热力图：{DIM_CN[d1]} × {DIM_CN[d2]}（交互 η² = {p['eta2_pct']:.2f}%）", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Mean Test MSE")

    fig.suptitle("阶段三深度归因：控制变量配对替换 + 二阶交互效应 + 协同热力图（144 组合 · ILI）", fontsize=13.0, fontweight="bold", y=0.99, color="#0F172A")
    out_png = HERE / "fig_phase3_deep_attribution.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, REPORT_DIR / "fig_phase3_deep_attribution.png")
    print(f"Saved deep attribution figure -> {out_png}")
    return out_png


def main() -> None:
    df = pd.read_csv(HERE / "sweep_results.csv")
    dist = compute_distribution_stats(df)
    outliers = detect_outliers(df)
    paired = paired_ceteris_paribus(df)
    inter = two_way_interactions(df)

    payload = {
        "distribution_stats": dist,
        "outliers": outliers,
        "paired_ceteris_paribus": paired,
        "two_way_interactions": inter,
    }
    out_json = HERE / "deep_attribution.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_deep_attribution(df, paired, inter)

    print("\n=== 1. Paired Ceteris-Paribus Summary ===")
    for d in DIMS:
        for c in paired[d]["comparisons"]:
            print(f"  {d:22s} {c['from']:14s}->{c['to']:14s} meanΔ={c['mean_delta_mse']:+.4f} medΔ={c['median_delta_mse']:+.4f} win={c['win_rate_pct']:5.1f}% p={c['wilcoxon_p']:.2e} [{c['verdict']}]")

    print("\n=== 2. Two-Way Interaction Top-5 (eta^2 %) ===")
    print(f"  Main effects total = {inter['total_main_pct']:.2f}%, 2-way total = {inter['total_2way_pct']:.2f}%, Higher-order residual = {inter['residual_higher_order_pct']:.2f}%")
    for p in inter["pairs"][:5]:
        print(f"  {p['pair']:44s} eta2={p['eta2_pct']:5.2f}%")

    print("\n=== 3. Within-Preproc Outliers ===")
    print("  Good outliers:", outliers["within_preproc_good_outliers"][:4])
    print("  Bad  outliers:", outliers["within_preproc_bad_outliers"][:4])


if __name__ == "__main__":
    main()
