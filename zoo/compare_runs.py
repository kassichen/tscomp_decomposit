"""拆解记录的对比工具：跨 run 比同一模型的代码差异，或比同一 run 内修复前后的版本。

用法（仓库根目录）：
  python -m zoo.compare_runs --list
  python -m zoo.compare_runs --run 20261209-2340 --model linear          # 该模型本次的代码演进
  python -m zoo.compare_runs --run 20261209-2340 --model linear --versions
  python -m zoo.compare_runs --a 20261209-2340 --b 20261210-1010         # 两次 run 全模型对比
  python -m zoo.compare_runs --a RUN1 --b RUN2 --model mlp --md out.md

每个 run 目录的结构见 framework/runlog.py：
  <run>/<model>/components/<组件>/v1.py, v2.py ...   组件代码的每一版
  <run>/<model>/report.json                          该模型的最终记录
  <run>/events.jsonl                                 全过程事件流

对比的是「代码文本 + 过程指标」，不是数值结论；数值结论在两边的 report.json 里。
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


# ---------------------------------------------------------------- 读取
def list_runs(root: Path = RUNS) -> list[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_dir() and (p / "manifest.json").exists()],
                  key=lambda p: p.name)


def _version_files(run: Path, model: str, comp: str) -> list[tuple[int, Path]]:
    d = run / model / "components" / comp
    if not d.is_dir():
        return []
    out = []
    for p in d.glob("v*.py"):
        m = re.fullmatch(r"v(\d+)\.py", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def components_of(run: Path, model: str) -> list[str]:
    d = run / model / "components"
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir())


def latest_code(run: Path, model: str, comp: str) -> tuple[int, str] | tuple[None, str]:
    vs = _version_files(run, model, comp)
    if not vs:
        return None, ""
    ver, path = vs[-1]
    return ver, path.read_text(encoding="utf-8")


def report(run: Path, model: str) -> dict:
    p = run / model / "report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def events(run: Path) -> list[dict]:
    p = run / "events.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def models_of(run: Path) -> list[str]:
    """run 下的一级目录里，有 components/ 或 report.json 的就是一个模型（或一个实验组）。"""
    out = []
    for p in run.iterdir():
        if p.is_dir() and ((p / "components").is_dir() or (p / "report.json").exists()
                           or (p / "proposal.json").exists()):
            out.append(p.name)
    return sorted(out)


# ---------------------------------------------------------------- 展示
def _metrics(run: Path, model: str) -> dict:
    r = report(run, model)
    v = r.get("verify") or {}
    g = r.get("shape_gate") or {}
    usage = r.get("usage") or {}
    return {
        "stage": r.get("stage", "?"),
        "pass": bool(v.get("pass")),
        "max_abs_diff": v.get("max_abs_diff"),
        "components": len(r.get("components") or []),
        "versions": sum(len(_version_files(run, model, c)) for c in components_of(run, model)),
        "shape_ok": g.get("ok", 0), "shape_failed": g.get("failed", 0),
        "shape_skipped": g.get("skipped", 0),
        "seconds": r.get("seconds"),
        "calls": usage.get("calls"),
        "input": usage.get("prompt_tokens"),
        "error": (r.get("error") or "")[:120],
    }


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3e}"
    return str(v)


def diff_code(a: str, b: str, label_a: str, label_b: str, context: int = 2) -> str:
    return "\n".join(difflib.unified_diff(
        a.splitlines(), b.splitlines(), fromfile=label_a, tofile=label_b,
        lineterm="", n=context))


def compare_versions(run: Path, model: str, comp: str | None = None) -> str:
    """同一 run 内、组件 v1 → vN 的代码演进。"""
    lines = [f"# {run.name} / {model}：修复前后代码对比\n"]
    comps = [comp] if comp else components_of(run, model)
    for c in comps:
        vs = _version_files(run, model, c)
        lines.append(f"## {c}（{len(vs)} 版）")
        if not vs:
            lines.append("_无代码记录_")
            continue
        for ver, path in vs:
            meta = {}
            mp = path.with_suffix(".meta.json")
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
            reason = meta.get("reason", "")
            trig = meta.get("triggered_by") or []
            lines.append(f"- v{ver}：{reason}" + (f" ← {trig}" if trig else ""))
        for (v1, p1), (v2, p2) in zip(vs, vs[1:]):
            d = diff_code(p1.read_text(encoding="utf-8"), p2.read_text(encoding="utf-8"),
                          f"v{v1}", f"v{v2}")
            lines.append(f"\n```diff\n{d}\n```" if d else f"\n_v{v1} 与 v{v2} 完全相同_")
        lines.append("")
    return "\n".join(lines)


def compare_runs(a: Path, b: Path, model: str | None = None) -> str:
    """两次 run 的逐模型对比：过程指标 + 每个组件的最终代码 diff。"""
    models = sorted(set(models_of(a)) & set(models_of(b))) if not model else [model]
    lines = [f"# 两次拆解的对比：{a.name} vs {b.name}\n",
             "## 过程指标\n",
             "| 模型 | 阶段 A/B | 通过 A/B | max\\|Δ\\| A/B | 组件数 A/B | 代码版本数 A/B | "
             "形状门 A(过/败/跳) | 形状门 B(过/败/跳) | 耗时 A/B (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        ma, mb = _metrics(a, m), _metrics(b, m)
        lines.append(
            f"| {m} | {ma['stage']}/{mb['stage']} | {'PASS' if ma['pass'] else 'FAIL'}/"
            f"{'PASS' if mb['pass'] else 'FAIL'} | {_fmt(ma['max_abs_diff'])}/"
            f"{_fmt(mb['max_abs_diff'])} | {ma['components']}/{mb['components']} | "
            f"{ma['versions']}/{mb['versions']} | "
            f"{ma['shape_ok']}/{ma['shape_failed']}/{ma['shape_skipped']} | "
            f"{mb['shape_ok']}/{mb['shape_failed']}/{mb['shape_skipped']} | "
            f"{_fmt(ma['seconds'])}/{_fmt(mb['seconds'])} |")

    lines.append("\n## 代码差异\n")
    for m in models:
        ca = set(components_of(a, m))
        cb = set(components_of(b, m))
        lines.append(f"### {m}")
        if ca != cb:
            lines.append(f"- 组件集合不同：仅 A {sorted(ca - cb)}，仅 B {sorted(cb - ca)}")
        for c in sorted(ca & cb):
            va, code_a = latest_code(a, m, c)
            vb, code_b = latest_code(b, m, c)
            d = diff_code(code_a, code_b, f"{a.name}/{c}/v{va}", f"{b.name}/{c}/v{vb}")
            if d:
                lines.append(f"\n**{c}**（v{va} vs v{vb}）\n\n```diff\n{d}\n```")
            else:
                lines.append(f"- {c}：最终代码逐字相同")
        lines.append("")
    return "\n".join(lines)


def list_all(root: Path = RUNS) -> str:
    runs = list_runs(root)
    if not runs:
        return f"还没有 run 记录（{root}）"
    lines = [f"{'run_id':<22}{'kind':<22}{'模型数':<8}{'PASS':<6}{'开始时间':<22}",
             "-" * 84]
    for r in runs:
        man = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
        res = man.get("results") or []
        passes = sum(1 for x in res if x.get("pass"))
        lines.append(f"{r.name:<22}{str(man.get('kind', ''))[:20]:<22}"
                     f"{len(res):<8}{passes:<6}{man.get('started', '')[:19]:<22}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="拆解记录对比（代码 + 过程）")
    ap.add_argument("--root", default=str(RUNS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", default=None, help="单个 run：看该 run 内 v1→vN 的代码演进")
    ap.add_argument("--a", default=None, help="对比的基准 run_id")
    ap.add_argument("--b", default=None, help="对比的目标 run_id")
    ap.add_argument("--model", default=None)
    ap.add_argument("--component", default=None)
    ap.add_argument("--versions", action="store_true", help="单 run 模式下展示逐版 diff")
    ap.add_argument("--md", default=None, help="把结果写到 Markdown 文件")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if args.list or not (args.run or (args.a and args.b)):
        print(list_all(root))
        return 0

    if args.run:
        run = root / args.run
        if not run.is_dir():
            print(f"没有这个 run：{run}")
            return 2
        models = [args.model] if args.model else models_of(run)
        out = []
        for m in models:
            met = _metrics(run, m)
            out.append(f"## {m}：{met['stage']} / {'PASS' if met['pass'] else 'FAIL'} / "
                       f"max|Δ|={_fmt(met['max_abs_diff'])} / 组件 {met['components']} / "
                       f"代码版本 {met['versions']} / 形状门 "
                       f"{met['shape_ok']}过 {met['shape_failed']}败 {met['shape_skipped']}跳过"
                       + (f" / 错误 {met['error']}" if met["error"] else ""))
            if args.versions or args.component:
                out.append(compare_versions(run, m, args.component))
        text = f"# run {run.name}\n\n" + "\n".join(out)
    else:
        text = compare_runs(root / args.a, root / args.b, args.model)

    print(text)
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")
        print(f"\n[写入] {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
