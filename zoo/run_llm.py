"""对 zoo 里的任意模型跑真实 LLM 三阶段拆解（阶段一提案 + 阶段二实现 + 数值检验）。

用法（仓库根目录）：
  python -m zoo.run_llm --models dlinear linear
  python -m zoo.run_llm --models all --workers 4

每个模型的产物：
  zoo/generated/<model>/*.py            阶段二 LLM 生成的组件代码
  zoo/results/llm_<model>.json          proposal / 组件检查 / 装配分段表 / 数值结果 / token 用量

失败不抛异常，按「走到哪一步 + 失败原因」记录，本身作为实验数据。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import inspect
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework import LLMClient, to_json  # noqa: E402
from framework.llm_stage1 import LLMDecompositionProposal  # noqa: E402
from framework.llm_stage2 import LLMComponentImplementation  # noqa: E402
from framework.runlog import RecordingLLM, RunRecorder  # noqa: E402
from framework.shape_probe import ShapeProbe  # noqa: E402
from framework.slots import SLOT_BY_NAME  # noqa: E402
from zoo.configs import build as build_configs  # noqa: E402
from zoo.runner import Assembled, Seg, _forward_model  # noqa: E402

GEN = HERE / "generated"
RESULTS = HERE / "results"
RUNS = HERE / "runs"
PATCHTST_SRC = REPO / "decompositions" / "patchtst" / "source_model"


def source_files_for(name: str) -> tuple[dict, str]:
    """返回 (源码文件字典, 模型名)。PatchTST 读原仓库 4 个文件，其余读 zoo 单文件。"""
    if name == "patchtst":
        files = {
            "decompositions/patchtst/source_model/models/PatchTST.py":
                (PATCHTST_SRC / "models" / "PatchTST.py").read_text(encoding="utf-8"),
            "decompositions/patchtst/source_model/layers/Embed.py":
                (PATCHTST_SRC / "layers" / "Embed.py").read_text(encoding="utf-8"),
            "decompositions/patchtst/source_model/layers/Transformer_EncDec.py":
                (PATCHTST_SRC / "layers" / "Transformer_EncDec.py").read_text(encoding="utf-8"),
            "decompositions/patchtst/source_model/layers/SelfAttention_Family.py":
                (PATCHTST_SRC / "layers" / "SelfAttention_Family.py").read_text(encoding="utf-8"),
        }
        return files, "PatchTST"
    path = HERE / "models" / f"{name}.py"
    return {f"zoo/models/{name}.py": path.read_text(encoding="utf-8")}, name.upper()


def reference_impls_for(name: str) -> dict[str, str]:
    """把参考拆解的组件源码按槽位/组件名索引，作为阶段二的「同槽位参考实现」。"""
    entry = importlib.import_module(f"zoo.decomp.{name}")
    refs = {}
    segs = {s.component: s for s in entry.SEGMENTS if s.component}
    for comp, cls in entry.COMPONENTS.items():
        try:
            code = inspect.getsource(cls)
        except Exception:  # noqa: BLE001
            continue
        refs[comp] = code
        if comp in segs:
            refs[segs[comp].slot] = code
    return refs


def load_llm_components(classes: dict, weight_maps: dict, model_sd: dict, cfg) -> tuple[dict, dict]:
    """实例化 LLM 组件并灌原权重（严格 key/shape 校验）。"""
    instances, report = {}, {}
    for name, cls in classes.items():
        rec = {"instantiated": False, "loaded": False, "error": "", "n_keys": 0}
        report[name] = rec
        try:
            inst = cls(cfg)
            inst.eval()
            instances[name] = inst
            rec["instantiated"] = True
        except Exception as e:  # noqa: BLE001
            instances[name] = None
            rec["error"] = f"实例化失败: {e}"
            continue
        want = set(inst.state_dict().keys())
        if not want:
            rec["loaded"] = True
            continue
        wmap = weight_maps.get(name, {}) or {}
        mapped, ok = {}, True
        for src, dst in wmap.items():
            if src not in model_sd:
                rec["error"] = f"原模型无 key {src}"
                ok = False
                break
            if dst not in want:
                rec["error"] = f"组件无内部 key {dst}"
                ok = False
                break
            if tuple(model_sd[src].shape) != tuple(inst.state_dict()[dst].shape):
                rec["error"] = (f"shape 不匹配 {src}{tuple(model_sd[src].shape)} "
                                f"-> {dst}{tuple(inst.state_dict()[dst].shape)}")
                ok = False
                break
            mapped[dst] = model_sd[src]
        if ok and set(mapped) != want:
            rec["error"] = f"内部 key 未覆盖: {sorted(want - set(mapped))}"
            ok = False
        if ok:
            try:
                inst.load_state_dict(mapped, strict=True)
                rec["loaded"] = True
                rec["n_keys"] = len(mapped)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"load_state_dict 失败: {e}"
    return instances, report


def run_one(name: str, llm_factory, workers: int, recorder=None,
            save_prompts: bool = False) -> dict:
    t0 = time.time()
    entry = importlib.import_module(f"zoo.decomp.{name}")
    model_mod = importlib.import_module(entry.MODEL_MODULE)
    cfg = build_configs()
    torch.manual_seed(0)
    model = (model_mod.build_model(cfg) if hasattr(model_mod, "build_model")
             else model_mod.Model(cfg))
    model.eval()
    model_sd = model.state_dict()
    shapes = {k: tuple(v.shape) for k, v in model_sd.items()}
    source_files, model_name = source_files_for(name)
    ctx = {"model": entry.NAME, "model_key": name}

    out = {"model": entry.NAME, "key": name, "stage": "init", "error": "",
           "proposal": None, "components": [], "fwm": [], "checks": [],
           "verify": None, "usage": {}, "run_id": recorder.run_id if recorder else None}

    llm = llm_factory()
    if recorder is not None:
        llm = RecordingLLM(llm, recorder, ctx=ctx, save_prompt=save_prompts)
        recorder.event("model.start", **ctx, source=list(source_files),
                       params=sum(p.numel() for p in model.parameters()))
    # 形状门的符号取值：B 用装配/检验时的 batch，其余取自统一 configs
    symbols = {"B": 4, "C": cfg.enc_in, "L": cfg.seq_len, "H": cfg.pred_len,
               "d": cfg.d_model, "Np": int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)}
    probe = ShapeProbe(symbols, build_configs)
    try:
        out["stage"] = "stage1"
        stage1 = LLMDecompositionProposal(
            llm=llm, source_files=source_files, model_name=model_name, rp=2,
            use_weight_structure=True, state_dict_shapes=shapes)
        proposal = stage1.run(model=None, pool={})
        out["proposal"] = {
            "components": [
                {"name": c.name, "slot": c.slot, "role": c.role, "contract": c.contract,
                 "mechanism": c.mechanism, "weight_keys": c.weight_keys,
                 "source_module": c.source_module}
                for c in proposal.components],
            "glue": proposal.glue,
            "notes": proposal.granularity_notes,
            "weight_coverage": sum(len(c.weight_keys) for c in proposal.components),
            "weight_total": len(shapes),
        }
        if recorder is not None:
            recorder.save_json(f"{name}/proposal.json", out["proposal"])

        out["stage"] = "stage2"
        gen_dir = GEN / name
        gen_dir.mkdir(parents=True, exist_ok=True)
        # 不整目录删除：组件文件按名覆盖即可；装配只认本次 workspace 里的类，旧文件不参与
        stage2 = LLMComponentImplementation(
            llm=llm, source_files=source_files, model_name=model_name,
            use_weight_structure=True, state_dict_shapes=shapes,
            reference_impls=reference_impls_for(name),
            output_dir=gen_dir, prompt_layout="cached", max_workers=workers,
            shape_probe=probe, recorder=recorder, record_ctx=ctx)
        workspace: dict = {}
        cands = stage2.run(proposal, workspace)
        # 本次真正生效的最终代码快照。zoo/generated/<model>/ 是覆盖式缓存，
        # 历次运行会残留旧组件文件，做代码对比时以 run 目录里的 vN.py / final/ 为准。
        if recorder is not None:
            for c in cands:
                src = gen_dir / f"{c.registry_name}.py"
                if src.exists():
                    recorder.save_text(f"{name}/final/{c.registry_name}.py",
                                       src.read_text(encoding="utf-8"))
        out["components"] = [
            {"name": c.registry_name, "params": c.params,
             "checks": [{"name": ck.name, "passed": ck.passed, "detail": ck.detail,
                         "skipped": ck.skipped}
                        for ck in c.checks],
             "n_weight_map": len(c.weight_map)} for c in cands]
        # 形状门汇总：过 / 失败 / 跳过各多少，逐条留原因
        gate = {"ok": 0, "failed": 0, "skipped": 0, "details": []}
        for c in out["components"]:
            for ck in c["checks"]:
                if ck["name"] != "shape_run":
                    continue
                if ck["skipped"]:
                    gate["skipped"] += 1
                elif ck["passed"]:
                    gate["ok"] += 1
                else:
                    gate["failed"] += 1
                gate["details"].append({"component": c["name"], "passed": ck["passed"],
                                        "skipped": ck["skipped"], "detail": ck["detail"]})
        out["shape_gate"] = gate

        out["stage"] = "forward_mappings"
        fwm = stage2.generate_forward_mappings(proposal)
        out["checks"] = [{"name": ck.name, "passed": ck.passed, "detail": ck.detail}
                         for ck in stage2.check_forward_mappings(proposal)]
        out["fwm"] = [{"segment": m.segment, "slot": m.slot, "component": m.component,
                       "contract": m.contract, "op": m.op, "inputs": m.inputs,
                       "provides": m.provides, "consumes": m.consumes} for m in fwm]
        if recorder is not None:
            recorder.save_json(f"{name}/fwm/final.json", out["fwm"])

        out["stage"] = "instantiate"
        classes = {c.registry_name: workspace[c.registry_name] for c in cands}
        weight_maps = {c.registry_name: c.weight_map for c in cands}
        instances, load_report = load_llm_components(classes, weight_maps, model_sd, cfg)
        for c in out["components"]:
            c.update(load_report.get(c["name"], {}))
        bad = [(n, r["error"]) for n, r in load_report.items() if not r["instantiated"]]
        if bad:
            raise RuntimeError("组件无法实例化（类名/构造签名与接口不符）: " + "; ".join(
                f"{n}: {e}" for n, e in bad))

        out["stage"] = "assemble"
        segs = [Seg(m.segment, m.slot, m.component, m.contract, m.op,
                    m.provides, m.consumes, m.inputs) for m in fwm]
        f_c = Assembled({k: v for k, v in instances.items() if v is not None}, segs, cfg)
        f_c.eval()

        out["stage"] = "verify"
        g = torch.Generator().manual_seed(1)  # 独立 RNG，避免多模型并行时全局种子互相干扰
        x = torch.randn(4, cfg.seq_len, cfg.enc_in, generator=g)
        with torch.no_grad():
            y0 = _forward_model(model, x)
            y1 = f_c(x)
        delta = (y0 - y1).abs()
        out["verify"] = {
            "max_abs_diff": delta.max().item(),
            "max_rel_err": (delta / (y0.abs() + 1e-8)).max().item(),
            "shape_ok": tuple(y1.shape) == tuple(y0.shape),
            "pass": bool(torch.allclose(y0, y1, atol=1e-5, rtol=1e-4)),
            "params_components": sum(p.numel() for i in instances.values() if i is not None
                                     for p in i.parameters()),
            "params_model": sum(p.numel() for p in model.parameters()),
            "weights_loaded": sum(1 for r in load_report.values() if r["loaded"]),
            "weights_total": len(load_report),
        }
        out["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-2000:]
        if recorder is not None:
            recorder.event("model.error", **ctx, stage=out["stage"],
                           error=out["error"], traceback=out["traceback"][-800:])
    finally:
        out["usage"] = dict(getattr(llm, "usage_totals", {}))
        out["seconds"] = round(time.time() - t0, 1)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"llm_{name}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if recorder is not None:
        recorder.save_json(f"{name}/verify.json", out.get("verify") or {})
        recorder.save_json(f"{name}/report.json", out)
        recorder.event("model.done", **ctx, stage=out["stage"],
                       passed=bool((out.get("verify") or {}).get("pass")),
                       max_abs_diff=(out.get("verify") or {}).get("max_abs_diff"),
                       seconds=out["seconds"], usage=out["usage"])

    v = out.get("verify") or {}
    status = "PASS" if v.get("pass") else "FAIL"
    print(f"[{out['model']}] stage={out['stage']} {status} "
          f"max|Δ|={v.get('max_abs_diff')} 用时={out['seconds']}s"
          + (f"  错误: {out['error']}" if out["error"] else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", dest="llm_model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--run-id", default=None, help="本次 run 的目录名（默认时间戳）")
    ap.add_argument("--save-prompts", action="store_true",
                    help="把每次 LLM 的 prompt 也落盘（体积约 ×10，复现时才需要）")
    ap.add_argument("--no-record", action="store_true", help="不写 run 目录（只产出 results/*.json）")
    args = ap.parse_args()

    names = args.models
    if args.all or not names:
        names = [p.stem for p in (HERE / "decomp").glob("*.py") if not p.stem.startswith("_")]

    recorder = None
    if not args.no_record:
        recorder = RunRecorder(
            RUNS, run_id=args.run_id,
            manifest={"kind": "zoo_llm", "models": names, "workers": args.workers,
                      "prompt_layout": "cached", "shape_gate": True,
                      "llm": {"provider": args.provider, "model": args.llm_model,
                              "base_url": args.base_url,
                              "api_key": "***" if args.api_key else "(from config)"}})

    def factory():
        client = LLMClient(base_url=args.base_url, api_key=args.api_key,
                           model=args.llm_model, provider=args.provider)
        return client

    results = []
    try:
        model_workers = max(1, min(args.workers, len(names)))
        if model_workers == 1:
            for name in names:
                if recorder is not None:
                    recorder.event("model.enter", model_key=name)
                results.append(run_one(name, factory, args.workers, recorder, args.save_prompts))
        else:
            print(f"[并行] {len(names)} 个模型，模型级并发度 {model_workers}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=model_workers) as pool:
                futs = {}
                for name in names:
                    if recorder is not None:
                        recorder.event("model.enter", model_key=name)
                    futs[pool.submit(run_one, name, factory, args.workers,
                                     recorder, args.save_prompts)] = name
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        results.append(fut.result())
                    except Exception as e:  # noqa: BLE001
                        print(f"[{futs[fut]}] 顶层异常: {e}", flush=True)
            # 按命令行顺序输出汇总，避免并行完成顺序不定
            order = {n: i for i, n in enumerate(names)}
            results.sort(key=lambda r: order.get(r["key"], 999))
    finally:
        if recorder is not None:
            recorder.write_manifest(
                results=[{"model": r["model"], "stage": r["stage"],
                          "pass": bool((r.get("verify") or {}).get("pass")),
                          "max_abs_diff": (r.get("verify") or {}).get("max_abs_diff"),
                          "seconds": r["seconds"], "error": r["error"]} for r in results],
                prompt_tokens=sum((r.get("usage") or {}).get("prompt_tokens", 0)
                                  for r in results),
                completion_tokens=sum((r.get("usage") or {}).get("completion_tokens", 0)
                                      for r in results))
            recorder.close()
            print(f"\n[记录] {recorder.dir}")

    print("\n" + "=" * 72)
    for r in results:
        v = r.get("verify") or {}
        g = r.get("shape_gate") or {}
        print(f"{r['model']:<14} {r['stage']:<18} "
              f"{'PASS' if v.get('pass') else 'FAIL':<5} "
              f"max|Δ|={v.get('max_abs_diff')}  形状门 {g.get('ok', 0)}过/"
              f"{g.get('failed', 0)}败/{g.get('skipped', 0)}跳过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
