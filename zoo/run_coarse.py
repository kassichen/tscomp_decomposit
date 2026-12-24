"""limeiqi-aligned 粗粒度拆解路径（新分支框架的一等公民入口）。

与默认细粒度 DAG 路径（zoo/run_llm.py）并列，本路径向 limeiqi 的哲学靠近：
  - 固定 5 粗槽位：preprocessing / embedding_tokenization / encoder / decoder / postprocessing
  - 一槽一组件，permute/reshape 吸收进组件内部，装配表为语义说明而非形式化可执行 DAG
  - 三级模糊权重迁移（transfer_weights_smart）：精确 → 后缀 → 归一化
  - 逐模型装配/验证兜底（每模型一份装配函数，验证数值等价）

用法（仓库根目录）：
  python -m zoo.run_coarse            # 对已归档产物做整模数值验证，输出 5/5 汇总
  python -m zoo.run_coarse --regen    # 重新用 LLM 三步生成 5 模型产物，再验证

产物：
  zoo/coarse_components/<model>/      5 槽位组件代码 + decomposition.json
  zoo/coarse_components/verify_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "limeiqi_repro")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_limeiqi_repro as gen  # noqa: E402
import verify_limeiqi_repro as ver  # noqa: E402

MODELS = gen.MODELS
ARCHIVE = ROOT / "zoo" / "coarse_components"


def regenerate(selected: list[str]) -> None:
    """用 limeiqi 三步 coarse prompt 重新生成所选模型产物，并同步归档。"""
    from framework.llm import LLMClient
    client = LLMClient()
    print(f"[coarse] LLM={client.model} provider={client.provider} temp={client.temperature}", flush=True)
    for name in selected:
        r = gen.run_one(name, client)
        dec = r["dec"] or {}
        print(f"[{name:<13}] stage={r['stage']} files={len(dec.get('files', []))} "
              f"comps={len(dec.get('components', []))} {r['seconds']}s"
              + (f" ERR={r['error']}" if r["error"] else ""), flush=True)
        # 同步到归档目录
        src = gen.OUT / name
        dst = ARCHIVE / name
        dst.mkdir(parents=True, exist_ok=True)
        if (src / "code").exists():
            import shutil
            shutil.rmtree(dst / "code", ignore_errors=True)
            shutil.copytree(src / "code", dst / "code")
        if (src / "03_decomposition.json").exists():
            (dst / "decomposition.json").write_bytes((src / "03_decomposition.json").read_bytes())


def verify(selected: list[str]) -> list[dict]:
    """对归档产物做整模数值验证（与我们的框架完全一致的判据）。"""
    import importlib
    import torch
    from zoo.configs import build as build_configs

    # 让 verify 脚本从归档目录加载组件
    ver.RUNS = ARCHIVE
    rows = []
    for name in selected:
        cfg = build_configs()
        torch.manual_seed(0)
        model = importlib.import_module(f"zoo.models.{name}").Model(cfg)
        model.eval()
        orig_sd = model.state_dict()
        g = torch.Generator().manual_seed(1)
        x = torch.randn(4, cfg.seq_len, cfg.enc_in, generator=g)
        rec = {"model": name, "pass": False, "max_abs_diff": None, "error": "", "weights": {}}
        try:
            with torch.no_grad():
                y0 = ver._forward_model(model, x)
            classes = ver.load_classes(name)
            f, wr = ver.build_assembled(name, classes, cfg, orig_sd)
            rec["weights"] = wr
            if f is None:
                rec["error"] = "未能完成装配"
            else:
                with torch.no_grad():
                    y1 = f(x)
                rec["max_abs_diff"] = (y0 - y1).abs().max().item()
                rec["shape_ok"] = tuple(y1.shape) == tuple(y0.shape)
                rec["pass"] = bool(torch.allclose(y0, y1, atol=1e-5, rtol=1e-4))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
        print(f"[{name:<13}] {'PASS' if rec['pass'] else 'FAIL':<5} "
              f"max|Δ|={rec['max_abs_diff']}  "
              + (f"err={rec['error']}" if rec["error"] else ""), flush=True)
    (ARCHIVE / "verify_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true", help="重新用 LLM 生成产物")
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    args = ap.parse_args()
    if args.regen:
        regenerate(args.models)
    rows = verify(args.models)
    passed = sum(1 for r in rows if r["pass"])
    print(f"[coarse] 拆解数值等价：{passed}/{len(rows)} PASS")


if __name__ == "__main__":
    main()
