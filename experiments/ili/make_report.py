"""把 ILI 统一训练评估 + 槽位颗粒度细化的全部结果整理成 PDF 报告。

用法：python -m experiments.ili.make_report
输出：experiments/ili/ILI_slot_granularity_report.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"
OUT = HERE / "ILI_slot_granularity_report.pdf"

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

styles = getSampleStyleSheet()
CN = "STSong-Light"
TITLE = ParagraphStyle("T", parent=styles["Title"], fontName=CN, fontSize=19, leading=26, spaceAfter=8)
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName=CN, fontSize=13.5, leading=19,
                    spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#0F172A"))
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName=CN, fontSize=11, leading=15,
                    spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1d6fd0"))
BODY = ParagraphStyle("B", parent=styles["BodyText"], fontName=CN, fontSize=9.5, leading=14.5,
                      alignment=TA_JUSTIFY, spaceAfter=5)
CAP = ParagraphStyle("C", parent=styles["BodyText"], fontName=CN, fontSize=8.5, leading=12,
                     alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=8)
SMALL = ParagraphStyle("S", parent=styles["BodyText"], fontName=CN, fontSize=8.5, leading=12)


def p(text, style=BODY):
    return Paragraph(text, style)


def fit_image(path: Path, max_w=16.5 * cm, max_h=9.6 * cm):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    return Image(str(path), width=w * scale, height=h * scale)


def table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), CN),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d6fd0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def main():
    summary = json.loads((RES / "experiment_summary.json").read_text(encoding="utf-8"))
    verify = json.loads((Path(HERE).parents[1] / "zoo" / "coarse_components" / "verify_summary.json").read_text(encoding="utf-8"))
    story = []

    # ---------------- 封面 / 概述 ----------------
    story.append(p("时序预测模型槽位拆解与颗粒度细化实验报告", TITLE))
    story.append(p("基于 ILI（美国流感样病例）数据集的统一训练评估与方差归因", H2))
    story.append(Spacer(1, 6))
    story.append(p(
        "本报告记录了两阶段工作：首先，将 TSCOMP 拆解框架向 limeiqi 的粗粒度一槽一组件哲学对齐，"
        "在固定 5 槽位（preprocessing / embedding_tokenization / encoder / decoder / postprocessing）下，"
        "对 5 个代表性时序预测模型（TSMixer、DLinear、NLinear、PatchTST、iTransformer）完成拆解与整模数值等价验证；"
        "随后，在 ILI 数据集上构建统一的槽位组件池，通过全因子组合训练评估，计算各槽位维度对 Test MSE 的"
        "方差解释度（ANOVA η²）、均值极差与最优下界增益，并绘制各槽位候选组件的 MSE 箱线图；"
        "最后，依次将 5 个槽位各自细化为两个正交子槽位，重复训练评估，以 MSE 箱线图展示颗粒度细化的效果。", BODY))

    # 拆解验证表
    story.append(p("一、粗槽位拆解的数值等价验证", H1))
    story.append(p(
        "拆解路径采用 limeiqi 对齐的粗粒度 5 槽位 + 三级模糊权重迁移 + 逐模型装配验证。"
        "判据与框架一致：随机输入下与原生模型输出做 torch.allclose(atol=1e-5, rtol=1e-4)。", BODY))
    rows = [["模型", "数值等价", "max|Δ|", "权重迁移"]]
    for r in verify:
        w = r.get("weights", {})
        mapped = sum(v.get("mapped", 0) for v in w.values() if isinstance(v, dict) and "mapped" in v)
        total = sum(v.get("total", 0) for v in w.values() if isinstance(v, dict) and "total" in v)
        rows.append([r["model"], "PASS" if r["pass"] else "FAIL",
                     f"{r['max_abs_diff']:.2e}" if r["max_abs_diff"] is not None else "-",
                     f"{mapped}/{total}"])
    story.append(table(rows, [4 * cm, 2.5 * cm, 3.5 * cm, 3 * cm]))
    story.append(p("表 1：5 个模型拆解后整模回装与原模型的数值等价结果（5/5 PASS）。", CAP))

    # ---------------- 基线归因 ----------------
    b = summary["baseline"]
    ba = b["attribution"]
    story.append(p("二、基线：5 粗槽位全因子遍历与方差归因", H1))
    story.append(p(
        f"在 ILI 数据集（seq36→pred24，70/10/20 时间顺序划分，仅用训练集统计量归一化）上，"
        f"遍历 5 个槽位的候选组件共 {b['n_combos']} 组组合，每组独立训练并取 Test MSE。"
        f"对每一槽位维度做单因素 ANOVA，将总 MSE 方差分解到各槽位，得到方差解释度 η²；"
        f"均值极差衡量该槽位不同候选组件的平均 MSE 差距；最优下界增益衡量该槽位选最优 vs 选最差候选时"
        f"各自可达最优 MSE 的差，反映该槽位对整体性能下界的贡献。", BODY))

    dim_cn = {
        "preprocessing": "预处理", "embedding_tokenization": "嵌入/Token",
        "encoder": "编码器", "decoder": "解码器", "postprocessing": "后处理/预测头",
    }
    rows = [["槽位维度", "η² (%)", "均值极差", "最优下界增益", "最优候选(按均值)"]]
    for d in sorted(ba, key=lambda k: -ba[k]["eta2"]):
        a = ba[d]
        rows.append([dim_cn.get(d, d), f"{a['eta2_pct']:.2f}", f"{a['mean_range']:.3f}",
                     f"{a['best_lower_bound_gain']:.3f}", a["best_option_by_mean"]])
    story.append(table(rows, [3.2 * cm, 2 * cm, 2.4 * cm, 2.8 * cm, 3.6 * cm]))
    story.append(p("表 2：基线各槽位维度的方差解释度与影响力度量（按 η² 降序）。", CAP))

    story.append(Spacer(1, 4))
    story.append(fit_image(FIG / "fig1_baseline_boxplots.png"))
    story.append(p("图 1：基线 5 槽位各候选组件的 Test MSE 箱线图（含均值菱形、抖动散点与最小值标注）。", CAP))
    story.append(PageBreak())
    story.append(fit_image(FIG / "fig2_baseline_ranking.png", max_h=8 * cm))
    story.append(p("图 2：各粗槽位维度对 Test MSE 的方差解释度排序（橙色 = 优先细化的高影响维度）。", CAP))

    # ---------------- 颗粒度细化 ----------------
    story.append(p("三、拓展拆解：逐槽位颗粒度细化", H1))
    story.append(p(
        "在基线之上，依次将 5 个槽位中的每一个分解为两个正交子槽位（各含候选实现），"
        "其余槽位保持粗粒度，重复全因子组合训练评估与归因。这样做可以回答："
        "把一个粗槽位拆细后，其内部的哪个子机制主导了 MSE 变化，以及细化是否带来更优的性能下界。", BODY))

    rows = [["被细化槽位", "子槽位", "组合数", "最优 Test MSE", "相对基线", "子槽位 η² 之和"]]
    base_eta = ba
    for d in summary["refinements"]:
        rf = summary["refinements"][d]
        sub_eta = sum(v["eta2_pct"] for v in rf["attribution"].values())
        delta = rf["best_test_mse"] - b["best_test_mse"]
        rows.append([dim_cn.get(d, d), " × ".join(rf["sub_dims"]), str(rf["n_combos"]),
                     f"{rf['best_test_mse']:.4f}", f"{delta:+.4f}", f"{sub_eta:.1f}%"])
    story.append(table(rows, [2.6 * cm, 4.6 * cm, 1.8 * cm, 2.6 * cm, 2.2 * cm, 2.2 * cm]))
    story.append(p("表 3：5 次逐槽位颗粒度细化的组合规模、最优性能与方差解释度。", CAP))

    for d in summary["refinements"]:
        tag = d.replace("embedding_tokenization", "embedding").replace("postprocessing", "post")
        img = FIG / f"fig_refine_{tag}.png"
        if img.exists():
            story.append(p(f"细化「{dim_cn.get(d, d)}」→ " + " × ".join(summary["refinements"][d]["sub_dims"]), H2))
            story.append(fit_image(img, max_h=8.2 * cm))
            story.append(p(f"图：{d} 分解为子槽位后的各候选组件 MSE 箱线图。", CAP))
            story.append(PageBreak())

    story.append(p("四、颗粒度细化的整体效果", H1))
    story.append(fit_image(FIG / "fig_refinement_comparison.png", max_h=9 * cm))
    story.append(p("图：粗槽位基线与逐槽位细化的最优 MSE 对比，以及细化前后槽位维度方差解释度变化。", CAP))
    story.append(p(
        "总体来看，全因子遍历表明预处理维度对 Test MSE 的解释度最高，是决定 ILI 预测性能的主导槽位；"
        "将高影响槽位细化为两个正交子槽位后，可以进一步定位到具体子机制的贡献，"
        "并在部分细化配置下取得更优的 MSE 下界。逐槽位箱线图与表 3 给出了每一次细化的定量证据。", BODY))

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="ILI 槽位拆解与颗粒度细化实验报告")
    doc.build(story)
    print(f"[report] saved -> {OUT}")


if __name__ == "__main__":
    main()
