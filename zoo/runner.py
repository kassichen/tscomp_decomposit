"""zoo 通用装配 + 数值等价检验（与 patchtst/stage3.py 同一套判据）。

每个模型只需提供三样东西（放在 zoo/decomp/<name>.py）：
  COMPONENTS : {组件名: 组件类}
  SEGMENTS   : [Seg(...)]   装配分段表（组件段 / glue 段）
  WEIGHT_MAP : {组件名: {原模型 key: 组件内部 key}}

这里负责：实例化 → 灌原权重（严格 key/shape 校验）→ 按分段表装配 → 端到端 allclose。
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from zoo.configs import build as build_configs

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = HERE / "results"


@dataclass
class Seg:
    """装配分段表的一行（支持 DAG：inputs 声明本段从哪些上游段取张量）。"""
    segment: str
    slot: str
    component: str | None
    contract: str
    op: list[dict] | None = None
    provides: list[str] = field(default_factory=list)
    consumes: list[str] = field(default_factory=list)
    # DAG 边：每个元素是一个张量来源名，按顺序传给组件 forward 或 glue 操作。
    #   "output"      : 上一个执行段的主输出（线性链默认，完全向后兼容）
    #   "x"           : 原始模型输入
    #   "state.<key>" : 从 provides/consumes 状态总线取
    #   "<segment>"   : 取该段名对应的张量（并行分支的分叉/汇合）
    inputs: list[str] = field(default_factory=lambda: ["output"])


def _resolve_shape(symbols, x, cfg, npatch, batch) -> list[int]:
    known = {"C": cfg.enc_in, "L": cfg.seq_len, "H": cfg.pred_len,
             "d": cfg.d_model, "Np": npatch}
    out = []
    for s in symbols:
        if isinstance(s, int):
            out.append(s)
        elif isinstance(s, str) and s.lstrip("-").isdigit():
            out.append(int(s))
        elif s == "B":
            out.append(batch)                 # 逻辑 batch（折叠后仍按原 B 还原）
        elif s == "B*C":
            out.append(batch * cfg.enc_in)
        elif s in known:
            out.append(known[s])
        else:
            raise ValueError(f"未知 reshape 符号: {s}")
    return out


def _apply_glue_ops(ops: list[dict] | None, args: list, cfg, npatch, batch, state: dict):
    """在真实张量上依次执行 glue 操作，返回主输出张量。

    args[0] 是主张量；二元操作（add/cat/stack/mul）取 args[1] 为第二输入。
    与 framework/llm_stage2.py 的 _concrete_apply_op 保持同一套算子语义。
    """
    cur = args[0]
    for op in ops or []:
        kind = op["op"]
        if kind == "permute":
            cur = cur.permute(*op["dims"])
        elif kind == "transpose":
            cur = cur.transpose(op["dim0"], op["dim1"])
        elif kind == "reshape":
            cur = cur.reshape(*_resolve_shape(op["shape"], cur, cfg, npatch, batch))
        elif kind == "view":
            cur = cur.view(*_resolve_shape(op["shape"], cur, cfg, npatch, batch))
        elif kind == "unsqueeze":
            cur = cur.unsqueeze(op["dim"])
        elif kind == "squeeze":
            cur = cur.squeeze(op.get("dim"))
        elif kind == "expand":
            cur = cur.expand(*_resolve_shape(op["shape"], cur, cfg, npatch, batch))
        elif kind == "contiguous":
            cur = cur.contiguous()
        elif kind == "flatten":
            cur = cur.flatten(start_dim=op.get("start_dim", 0),
                              end_dim=op.get("end_dim", -1))
        elif kind == "unflatten":
            cur = cur.unflatten(op["dim"], _resolve_shape(op["shape"], cur, cfg, npatch, batch))
        elif kind == "select":
            cur = cur.select(dim=op["dim"], index=op["index"])
        elif kind == "indexing":
            slices = [slice(None)] * cur.ndim
            for i, idx in enumerate(op["indices"]):
                slices[i] = slice(0, idx + 1) if isinstance(idx, int) else idx
            cur = cur[tuple(slices)]
        elif kind == "repeat":
            cur = cur.repeat(*op["times"])
        elif kind == "chunk":
            cur = cur.chunk(op["chunks"], dim=op.get("dim", -1))[op.get("index", 0)]
        elif kind == "split":
            cur = cur.split(op["split_size"], dim=op.get("dim", -1))[op.get("index", 0)]
        elif kind in ("cat", "stack", "add", "mul"):
            other = args[1] if len(args) > 1 else cur
            if kind == "cat":
                cur = torch.cat([cur, other], dim=op.get("dim", 0))
            elif kind == "stack":
                cur = torch.stack([cur, other], dim=op.get("dim", 0))
            elif kind == "add":
                cur = cur + other
            else:
                cur = cur * other
        elif kind in ("add_by_state", "mul_by_state"):
            key = op.get("state")
            if key not in state:
                raise RuntimeError(f"glue 操作 {kind} 需要状态 '{key}'，但无人提供")
            cur = cur + state[key] if kind == "add_by_state" else cur * state[key]
        else:
            raise ValueError(f"未知 glue 操作: {op}")
    return cur


class Assembled(nn.Module):
    """按分段表把组件实例装配成一张有向无环图（DAG）。

    线性链是 DAG 的特例（每段 inputs=["output"]，行为与旧版逐字节一致）。
    并行分支通过 inputs 引用上游段名实现分叉，通过 glue 的 add/cat 等操作实现汇合。
    段列表必须是拓扑序（被引用的段先于引用它的段出现）。
    跨段状态仍按 provides/consumes 交接。
    """

    def __init__(self, instances: dict, segments: list[Seg], cfg):
        super().__init__()
        self.cfg = cfg
        self.segments = segments
        self._npatch = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
        self._state: dict = {}
        for name, inst in instances.items():
            setattr(self, name, inst)      # 子模块注册，便于 .parameters() 统计

    def forward(self, x):
        self._state = {}
        self._batch = x.shape[0]
        pool: dict[str, object] = {"x": x}  # 段名 → 该段输出的张量（DAG 张量池）
        last_out = x                        # "output" 的语义：上一个执行段的主输出
        for m in self.segments:
            args = [self._get_input(ref, pool, last_out) for ref in (m.inputs or ["output"])]
            # inputs 中允许 "state.<key>" 直接从状态总线取张量
            if m.component:
                inst = getattr(self, m.component)
                for key in m.consumes:
                    if key not in self._state:
                        raise RuntimeError(f"段 {m.segment} 需要状态 {key}，但无人提供")
                    setattr(inst, key, self._state[key])
                # 汇合组件的两种合法约定：forward(self, a, b) 接收多个位置参数，
                # 或 forward(self, x) 接收一个 tuple。按 forward 形参个数确定性分派。
                import inspect
                sig = inspect.signature(inst.forward)
                n_pos = sum(1 for p in sig.parameters.values()
                            if p.name != "self" and p.kind in (
                                inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD))
                if len(args) == n_pos:
                    out = inst(*args)
                elif len(args) > 1 and n_pos == 1:
                    out = inst(tuple(args))   # 组件把多路输入作为单个 tuple 接收
                else:
                    out = inst(*args) if len(args) != 1 else inst(args[0])
                main = out[0] if isinstance(out, tuple) else out
                for key in m.provides:
                    if not hasattr(inst, key):
                        raise RuntimeError(f"段 {m.segment} 声明提供 {key}，实例上没有")
                    self._state[key] = getattr(inst, key)
                # pool 存完整输出（可能是 tuple，供 inputs 用 "段名#idx" 取分路）
                pool[m.segment] = out
            else:
                main = _apply_glue_ops(m.op, args, self.cfg, self._npatch,
                                       self._batch, self._state)
                pool[m.segment] = main
            last_out = main
        return last_out

    def _get_input(self, ref: str, pool: dict, last_out):
        if ref == "output":
            return last_out
        if ref == "x":
            return pool["x"]
        if ref.startswith("state."):
            key = ref[len("state."):]
            if key not in self._state:
                raise RuntimeError(f"段引用了状态 '{key}'，但无人提供")
            return self._state[key]
        if "#" in ref:  # 引用某段 tuple 输出的第 idx 路，如 "decomp#0"
            base, _, idx = ref.partition("#")
            if base not in pool:
                raise RuntimeError(f"段引用了未知输入 '{ref}'（可用的段/输入: {sorted(pool)}）")
            val = pool[base]
            if not isinstance(val, tuple):
                raise RuntimeError(f"段 '{base}' 的输出不是 tuple，无法用 '{ref}' 取分路")
            return val[int(idx)]
        if ref in pool:
            return pool[ref]
        raise RuntimeError(f"段引用了未知输入 '{ref}'（可用的段/输入: {sorted(pool)}）")


# ---------------------------------------------------------------- 契约解析（组件级 hook 用）
def _parse_contract(text: str):
    if not text or "->" not in text:
        return None, None
    left, right = text.split("->", 1)
    def dims(s):
        return tuple(t.strip() for t in s.strip("() ").split(",") if t.strip())
    return dims(left), dims(right)


def _eval_dims(dims, cfg, npatch, batch):
    vals = {"B": batch, "C": cfg.enc_in, "L": cfg.seq_len,
            "H": cfg.pred_len, "d": cfg.d_model, "Np": npatch}
    out = []
    for d in dims:
        prod = 1
        for tok in d.split("*"):
            if tok not in vals:
                return None
            prod *= vals[tok]
        out.append(prod)
    return tuple(out)


# ---------------------------------------------------------------- 加载 / 校验
def _forward_model(model, x):
    """统一前向签名：zoo 模型是 forward(x)；原仓库模型是 forward(x, x_mark_enc, x_dec, x_mark_dec)。"""
    try:
        return model(x)
    except TypeError:
        return model(x, None, None, None)


def _load_entry(name: str):
    return importlib.import_module(f"zoo.decomp.{name}")


def _build_model(entry, cfg):
    mod = importlib.import_module(entry.MODEL_MODULE)
    if hasattr(mod, "build_model"):
        return mod.build_model(cfg)
    return mod.Model(cfg)


def _load_weights(model_sd: dict, instances: dict, entry, cfg) -> dict:
    """按 WEIGHT_MAP 严格灌权重，返回 {组件: {loaded, error, n_keys}}。"""
    report = {}
    for comp_name, inst in instances.items():
        wmap = entry.WEIGHT_MAP.get(comp_name, {})
        rec = {"loaded": False, "error": "", "n_keys": 0}
        report[comp_name] = rec
        if inst is None:
            rec["error"] = "实例化失败"
            continue
        want = set(inst.state_dict().keys())
        if wmap == "*":                      # 内部命名与原模型完全一致：恒等映射
            wmap = {k: k for k in want}
        mapped = {}
        ok = True
        for src, dst in wmap.items():
            if src not in model_sd:
                rec["error"] = f"原模型没有 key: {src}"
                ok = False
                break
            if dst not in want:
                rec["error"] = f"组件没有内部 key: {dst}"
                ok = False
                break
            if tuple(model_sd[src].shape) != tuple(inst.state_dict()[dst].shape):
                rec["error"] = (f"shape 不匹配 {src}{tuple(model_sd[src].shape)} "
                                f"-> {dst}{tuple(inst.state_dict()[dst].shape)}")
                ok = False
                break
            mapped[dst] = model_sd[src]
        if ok and set(mapped) != want:
            rec["error"] = f"内部 key 未被映射覆盖: {sorted(want - set(mapped))}"
            ok = False
        if ok:
            inst.load_state_dict(mapped, strict=True)
            rec["loaded"] = True
            rec["n_keys"] = len(mapped)
    return report


# ---------------------------------------------------------------- 组件级漂移（best-effort）
def _component_drift(model, instances, entry, cfg, x):
    """在原模型子模块上挂 hook，拿参考输入/输出；仅当布局与声明一致时比较。"""
    batch = x.shape[0]
    npatch = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
    rows = []
    hooks = getattr(entry, "HOOKS", {})
    for comp_name, path in hooks.items():
        inst = instances.get(comp_name)
        seg = next((s for s in entry.SEGMENTS if s.component == comp_name), None)
        if inst is None or seg is None or not path:
            continue
        try:
            sm = model
            for part in path.split("."):
                sm = getattr(sm, part)
        except AttributeError:
            continue
        box = {}
        def pre(m, inp, box=box):
            box["in"] = inp[0].detach().clone()
        def post(m, args, out, box=box):
            box["out"] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        h1 = sm.register_forward_pre_hook(pre)
        h2 = sm.register_forward_hook(post)
        try:
            with torch.no_grad():
                _forward_model(model, x)
        finally:
            h1.remove()
            h2.remove()
        decl_in, _ = _parse_contract(seg.contract)
        want = _eval_dims(decl_in, cfg, npatch, batch) if decl_in else None
        if want is None or tuple(box["in"].shape) != want:
            rows.append({"component": comp_name, "max_abs_diff": None, "pass": None,
                         "skip": f"参考输入 {tuple(box['in'].shape)} 与声明 {want} 不同布局"})
            continue
        try:
            with torch.no_grad():
                out = inst(box["in"].clone())
            if isinstance(out, tuple):
                out = out[0]
            ref = box["out"]
            if out.shape != ref.shape:
                rows.append({"component": comp_name, "max_abs_diff": None, "pass": None,
                             "skip": f"输出形状 {tuple(out.shape)} vs 参考 {tuple(ref.shape)}"})
                continue
            d = (out - ref).abs().max().item()
            rows.append({"component": comp_name, "max_abs_diff": d,
                         "pass": bool(torch.allclose(out, ref, atol=1e-5, rtol=1e-4))})
        except Exception as e:  # noqa: BLE001
            rows.append({"component": comp_name, "max_abs_diff": None,
                         "pass": False, "error": str(e)[:200]})
    return rows


# ---------------------------------------------------------------- 主检验
def verify(name: str, seed: int = 0, batch: int = 4):
    entry = _load_entry(name)
    cfg = build_configs()
    torch.manual_seed(seed)
    model = _build_model(entry, cfg)
    model.eval()
    model_sd = model.state_dict()

    instances = {}
    inst_report = {}
    for comp_name, cls in entry.COMPONENTS.items():
        try:
            inst = cls(cfg)
            inst.eval()
            instances[comp_name] = inst
        except Exception as e:  # noqa: BLE001
            instances[comp_name] = None
            inst_report[comp_name] = str(e)

    load_report = _load_weights(model_sd, instances, entry, cfg)
    f_c = Assembled(instances, entry.SEGMENTS, cfg).eval()

    torch.manual_seed(seed + 1)
    x = torch.randn(batch, cfg.seq_len, cfg.enc_in)
    with torch.no_grad():
        y0 = _forward_model(model, x)
    try:
        with torch.no_grad():
            y1 = f_c(x)
        delta = (y0 - y1).abs()
        max_abs = delta.max().item()
        max_rel = (delta / (y0.abs() + 1e-8)).max().item()
        close = bool(torch.allclose(y0, y1, atol=1e-5, rtol=1e-4))
        err = ""
        shape_ok = tuple(y1.shape) == tuple(y0.shape)
    except Exception as e:  # noqa: BLE001
        max_abs = max_rel = None
        close, shape_ok = False, False
        err = str(e)[:300]

    params_model = sum(p.numel() for p in model.parameters())
    params_comp = sum(p.numel() for i in instances.values() if i is not None
                      for p in i.parameters())
    n_loaded = sum(1 for r in load_report.values() if r["loaded"])

    drift = _component_drift(model, instances, entry, cfg, x)

    result = {
        "model": entry.NAME,
        "key": name,
        "source": getattr(entry, "SOURCE", ""),
        "config": {"seq_len": cfg.seq_len, "pred_len": cfg.pred_len, "enc_in": cfg.enc_in,
                   "d_model": cfg.d_model},
        "n_components": len(entry.COMPONENTS),
        "n_glue": sum(1 for s in entry.SEGMENTS if not s.component),
        "components": [
            {"name": s.component, "slot": s.slot, "contract": s.contract,
             "params": sum(p.numel() for p in instances[s.component].parameters())
             if instances.get(s.component) is not None else 0,
             "loaded": load_report[s.component]["loaded"],
             "error": load_report[s.component]["error"]}
            for s in entry.SEGMENTS if s.component
        ],
        "glue": [{"segment": s.segment, "contract": s.contract} for s in entry.SEGMENTS
                 if not s.component],
        "params": {"components": params_comp, "model": params_model,
                   "match": params_comp == params_model},
        "weights": {"loaded": n_loaded, "total": len(load_report),
                    "all": n_loaded == len(load_report)},
        "end2end": {"max_abs_diff": max_abs, "max_rel_err": max_rel,
                    "shape_ok": shape_ok, "pass": close, "error": err},
        "component_drift": drift,
    }
    result["pass"] = bool(close and result["params"]["match"] and result["weights"]["all"])
    return result


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3e}"
    return str(v)


def to_row(r: dict) -> str:
    e = r["end2end"]
    return (f"| {r['model']} | {r['n_components']} | {r['n_glue']} | "
            f"{r['params']['components']}/{r['params']['model']} | "
            f"{r['weights']['loaded']}/{r['weights']['total']} | "
            f"{_fmt(e['max_abs_diff'])} | {'PASS' if r['pass'] else 'FAIL'} |")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = args.models or [p.stem for p in (HERE / "decomp").glob("*.py")
                            if not p.stem.startswith("_")]
    results = []
    for name in names:
        r = verify(name, seed=args.seed)
        results.append(r)
        print(f"[{r['model']}] 组件 {r['n_components']} / glue {r['n_glue']}  "
              f"params {r['params']['components']}/{r['params']['model']}  "
              f"权重 {r['weights']['loaded']}/{r['weights']['total']}  "
              f"max|Δ|={_fmt(r['end2end']['max_abs_diff'])}  "
              f"{'PASS' if r['pass'] else 'FAIL'}")
        if r["end2end"]["error"]:
            print("   error:", r["end2end"]["error"])
        for c in r["components"]:
            if not c["loaded"]:
                print(f"   [权重失败] {c['name']}: {c['error']}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "reference_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(results)} 个模型，PASS {sum(1 for r in results if r['pass'])}，"
          f"FAIL {sum(1 for r in results if not r['pass'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
