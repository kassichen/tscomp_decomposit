"""阶段三：实例化 LLM 组件 + 通用装配 + 加载权重 + 数值验证。

用法：python stage3.py --group exp [--checkpoint PATH] [--seed N]

流程：
  instantiate_components → assemble → load_weights_into_components
  → run_end2end_generic（端到端 allclose）→ run_component_golden_generic（组件级参考，挂钩子）
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (str(ROOT), str(HERE), str(HERE / "source_model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework import to_json, write_json  # noqa: E402
from framework.artifacts import Proposal, ProposedComponent, ForwardMapping  # noqa: E402
from config import build_config  # noqa: E402
from models.PatchTST import Model  # noqa: E402
from assemble import assemble  # noqa: E402

FIXTURES = HERE / "fixtures"
GEN_DIR = HERE / "generated_components"


# ---------------------------------------------------------------- 加载产物
# 阶段三不重新调 LLM，而是读阶段一二写入 fixtures 的产物（可反复跑、省成本）


def load_proposal(group: str) -> Proposal:
    """读 fixtures/llm_proposal_{group}.json → 还原 Proposal 对象。

    每个组件 dict → ProposedComponent（含 weight_keys、source_module）。
    """
    data = json.loads((FIXTURES / f"llm_proposal_{group}.json").read_text(encoding="utf-8"))
    comps = []
    for c in data["components"]:
        comps.append(ProposedComponent(
            name=c.get("name", ""), slot=c.get("slot", ""), role=c.get("role", ""),
            source=c.get("source", ""), contract=c.get("contract", ""),
            mechanism=c.get("mechanism", ""),
            weight_keys=c.get("weight_keys", []),
            source_module=c.get("source_module"),
        ))
    return Proposal(model=data["model"], components=comps, glue=data.get("glue", []))


def load_weight_maps(group: str) -> dict:
    """读 fixtures/llm_weight_map_{group}.json → {组件名: {原 key: 内部 key}}。

    阶段二 LLM 显式产出的权重映射；缺失时返回空 dict（加载权重会报"结构不一致"）。
    """
    p = FIXTURES / f"llm_weight_map_{group}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_forward_mappings(group: str) -> list[ForwardMapping]:
    """读 fixtures/llm_forward_mappings_{group}.json → 还原 ForwardMapping 列表。

    字段必须逐一还原，包括跨段状态的 provides/consumes——漏掉它们会让装配器
    拿不到组件间要交接的状态（如 norm 的 means/stdev），反归一化会静默用默认值。
    """
    data = json.loads((FIXTURES / f"llm_forward_mappings_{group}.json").read_text(encoding="utf-8"))
    return [ForwardMapping(segment=m.get("segment", ""), slot=m.get("slot", "glue"),
                           component=m.get("component"), contract=m.get("contract", ""),
                           op=m.get("op"),
                           provides=[str(k) for k in (m.get("provides") or [])],
                           consumes=[str(k) for k in (m.get("consumes") or [])])
            for m in data["mappings"]]


def load_component_classes(group: str) -> dict:
    """从 generated_components/{group}/*.py 重新加载组件类（importlib）。

    阶段二只把代码写成 .py 文件，阶段三这里把它们 import 回来，取同名类。
    """
    classes = {}
    for py in sorted((GEN_DIR / group).glob("*.py")):
        name = py.stem
        spec = importlib.util.spec_from_file_location(f"_gen_{name}", py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, name):
            classes[name] = getattr(mod, name)
    return classes


# ---------------------------------------------------------------- item 1 实例化
def instantiate_components(workspace: dict, configs):
    """把组件「类」实例化成「实例」：cls(configs)，统计参数。

    返回 (instances, report)：
      instances = {组件名: 实例或 None}（构造失败为 None，不崩流水线）
      report    = {组件名: {params, ok, error}}（实例化结果，供报告）
    """
    instances, report = {}, {}   # instances: 组件名→实例; report: 组件名→{params,ok,error}
    for name, cls in workspace.items():   # name: 组件名; cls: 组件类
        try:
            inst = cls(configs)   # inst: 组件实例（构造成功）
            instances[name] = inst
            report[name] = {"params": sum(p.numel() for p in inst.parameters()),  # params: 参数总数
                            "ok": True, "error": ""}   # ok: 是否构造成功; error: 失败原因
        except Exception as e:  # noqa: BLE001  # 组件 __init__ 有 bug → 记失败，不崩
            instances[name] = None
            report[name] = {"params": 0, "ok": False, "error": str(e)}
    return instances, report


# ---------------------------------------------------------------- item 3 加载权重
def load_weights_into_components(checkpoint_path: str, instances: dict, proposal: Proposal,
                                 weight_maps: dict) -> dict:
    """用阶段二 LLM 显式产出的 weight_map 加载权重（不再反推）。

    weight_map = {组件名: {原模型 key: 组件内部 key}}；加 shape 校验 + 严格 key 校验兜底。
    """
    full_sd = torch.load(checkpoint_path, map_location="cpu")   # 原模型完整 state_dict
    result = {}   # result: 组件名 → {aligned,missing,unexpected,loaded,error}
    for comp in proposal.components:   # comp: 组件声明
        name, wkeys = comp.name, comp.weight_keys   # wkeys: 该组件拥有的原模型 key
        inst = instances.get(name)   # inst: 组件实例
        rec = {"aligned": False, "missing": [], "unexpected": [], "loaded": False, "error": ""}
        result[name] = rec
        if inst is None:
            rec["error"] = "实例化失败"
            continue
        if not wkeys:  # 无权重组件（norm/denorm inline）
            rec["aligned"], rec["loaded"] = True, True
            continue
        inst_sd = inst.state_dict()   # 组件实例的 state_dict
        wmap = weight_maps.get(name, {})   # 该组件的 weight_map（原 key→内部 key）
        partial, shape_ok = {}, True   # partial: 待加载的部分权重; shape_ok: 形状是否都对上
        for wk in wkeys:   # wk: 原模型 key
            ik = wmap.get(wk)   # ik: 组件内部 key
            if ik is None or ik not in inst_sd:
                shape_ok = False
                rec["error"] = f"weight_map 缺失或内部 key 不存在: {wk} -> {ik}"
                rec["missing"].append(wk)
                continue
            if tuple(full_sd[wk].shape) != tuple(inst_sd[ik].shape):
                shape_ok = False
                rec["error"] = f"shape 不匹配: {wk} {tuple(full_sd[wk].shape)} vs {tuple(inst_sd[ik].shape)}"
                break
            partial[ik] = full_sd[wk]
        if not shape_ok:
            continue
        # 严格校验：组件内部 key 应恰好被 weight_map 覆盖（无多余/遗漏）
        expected = {wmap[wk] for wk in wkeys if wk in wmap}   # 期望覆盖的组件内部 key 集合
        if expected != set(inst_sd.keys()):
            rec["error"] = "组件内部 key 与 weight_map 覆盖不一致（结构不一致）"
            rec["unexpected"] = sorted(set(inst_sd.keys()) - expected)   # 多余/未覆盖的内部 key
            continue
        inst.load_state_dict(partial)
        rec["aligned"], rec["loaded"] = True, True
    return result


# ---------------------------------------------------------------- item 4 验证
def run_end2end_generic(original_model, assembled_model, x, atol=1e-5, rtol=1e-4) -> dict:
    """Step 1 端到端重组等价：同一输入比输出 allclose。

    original_model: 原模型 M（已载入 checkpoint）；assembled_model: 装配模型 f_c；
    x: 输入张量；atol/rtol: allclose 容差。
    """
    original_model.eval()
    assembled_model.eval()
    try:
        with torch.no_grad():
            y_orig = original_model(x, None, None, None)   # 原模型输出
            y_asm = assembled_model(x)                     # 装配模型输出
        delta = (y_orig - y_asm).abs()                     # 逐元素误差
        max_abs = delta.max().item()                       # 最大绝对误差 max|Δ|
        max_rel = (delta / (y_orig.abs() + 1e-8)).max().item()  # 最大相对误差
        passed = bool(torch.allclose(y_orig, y_asm, atol=atol, rtol=rtol))  # 是否通过等价判据
        return {"max_abs_diff": max_abs, "max_rel_err": max_rel, "pass": passed}
    except Exception as e:  # noqa: BLE001  装配失败/接口失配也记成 FAIL，不崩
        return {"max_abs_diff": None, "max_rel_err": None,
                "pass": False, "error": str(e)[:200]}


def structural_report(model, f_c, instances, configs, x) -> dict:
    """对照组（无权重结构）的验证：数值等价不适用，只判可装配性与参数结构对齐。

    对照组阶段一不划分 weight_keys，因此没有 key→key 的映射，训练权重无法加载，
    端到端数值比较没有意义（两边权重不同）。这里改为可判定的客观量：
      1) 装配模型能否前向跑通、输出形状是否正确；
      2) 组件参数总量 vs 原模型参数总量；
      3) 参数「形状多重集」与原模型的自动对齐率（验证侧统计，agent 从未见过）。
    """
    from collections import Counter

    rep = {"mode": "structural",
           "numeric_equivalence": "N/A（对照组未声明权重结构，无法加载训练权重）"}
    total = sum(p.numel() for inst in instances.values() if inst is not None
                for p in inst.parameters())
    orig_total = sum(p.numel() for p in model.parameters())
    rep["params"] = {"components": total, "original": orig_total, "match": total == orig_total}

    orig_shapes = Counter(tuple(v.shape) for v in model.state_dict().values() if v.numel() > 0)
    comp_shapes = Counter()
    for inst in instances.values():
        if inst is None:
            continue
        for v in inst.state_dict().values():
            if v.numel() > 0:
                comp_shapes[tuple(v.shape)] += 1
    matched = sum(min(n, comp_shapes.get(shape, 0)) for shape, n in orig_shapes.items())
    rep["shape_alignment"] = {
        "matched": matched,
        "original": sum(orig_shapes.values()),
        "component": sum(comp_shapes.values()),
        "ratio": round(matched / max(1, sum(orig_shapes.values())), 4),
    }

    try:
        with torch.no_grad():
            y = f_c(x)
        want = [x.shape[0], configs.pred_len, configs.enc_in]
        rep["forward"] = {"ok": True, "shape": list(y.shape), "expected": want,
                          "shape_ok": list(y.shape) == want}
    except Exception as e:  # noqa: BLE001  装配失败本身是结论，不崩流水线
        rep["forward"] = {"ok": False, "shape_ok": False, "error": str(e)[:200]}
    rep["pass"] = bool(rep["forward"].get("shape_ok"))
    return rep


def determine_hook_points(proposal: Proposal) -> dict:
    """用阶段一 LLM 显式产出的 source_module 作 hook 点（不再从 weight_keys 反推）。"""
    return {comp.name: comp.source_module for comp in proposal.components}


def capture_golden(model, hook_points: dict, x):
    """在原模型子模块上挂 forward_hook，捕参考中间张量。

    model: 原模型；hook_points: {组件名: 子模块路径}；x: 输入；
    返回 (goldens, y)：goldens = {子模块名_in/out: 张量}，y = 原模型最终输出。
    """
    goldens, handles = {}, []   # goldens: 捕获的中间张量; handles: hook 句柄（用后移除）

    def pre(name):
        def fn(m, inp):
            goldens[f"{name}_in"] = inp[0].detach().clone()   # 该子模块的输入张量
        return fn

    def post(name):
        def fn(m, args, out):
            goldens[f"{name}_out"] = (out[0] if isinstance(out, tuple) else out).detach().clone()  # 输出张量
        return fn

    for comp_name, sub in hook_points.items():   # comp_name: 组件名; sub: 子模块路径
        if sub is None:   # inline 组件无子模块，跳过
            continue
        sm = model   # sm: 逐级定位到的子模块
        for part in sub.split("."):
            sm = getattr(sm, part)
        handles.append(sm.register_forward_pre_hook(pre(comp_name)))   # 前向 hook（捕输入）
        handles.append(sm.register_forward_hook(post(comp_name)))      # 后向 hook（捕输出）
    model.eval()
    with torch.no_grad():
        y = model(x, None, None, None)   # 加载权重重跑一遍原模型
    for h in handles:
        h.remove()
    return goldens, y


def _declared_input(contract: str):
    """'(B,C,L)->(B*C,P,d)' -> ('B','C','L')；解析不了返回 None。"""
    if not contract or "->" not in contract:
        return None
    left = contract.split("->", 1)[0]
    dims = tuple(t.strip() for t in left.strip("() ").split(",") if t.strip())
    return dims or None


def _adapt_input(tensor, decl_dims, enc_in):
    """把参考输入改写成组件声明的布局。

    拆解会把原模型的一步拆成两步（如 permute + 通道折叠），组件的输入输出形状
    因此可能和原模型同一个子模块不同。这里只做「通道维折进/拆出 batch」这一种
    无损改写；改写不了就返回 None（由端到端覆盖，不当成组件缺陷）。
    """
    if not decl_dims or tensor.dim() == len(decl_dims):
        return tensor
    if len(decl_dims) == 2 and tensor.dim() == 3:      # (B,C,L) -> (B*C,L)
        return tensor.reshape(tensor.shape[0] * tensor.shape[1], tensor.shape[2])
    if len(decl_dims) == 3 and tensor.dim() == 2:      # (B*C,L) -> (B,C,L)
        if enc_in and tensor.shape[0] % enc_in == 0:
            return tensor.reshape(tensor.shape[0] // enc_in, enc_in, tensor.shape[1])
    if len(decl_dims) == 3 and tensor.dim() == 4 and decl_dims[0].replace(" ", "") == "B*C":
        # (B,C,X,Y) -> (B*C,X,Y)：原模型把通道维留在中间，组件把它折进 batch
        return tensor.reshape(tensor.shape[0] * tensor.shape[1], tensor.shape[2], tensor.shape[3])
    return None


def run_component_golden_generic(model, instances, proposal, x, enc_in: int = None) -> list[dict]:
    """Step 2 组件级参考：每组件以参考输入跑，输出 vs参考，产漂移表。"""
    hook_points = determine_hook_points(proposal)
    goldens, _ = capture_golden(model, hook_points, x)
    enc_in = enc_in or (x.shape[-1] if x.dim() == 3 else None)
    table = []
    for comp in proposal.components:
        name = comp.name
        sub = hook_points.get(name)
        if sub is None or name not in instances or instances[name] is None:
            continue  # inline 组件 / 实例化失败，跳过组件级（由端到端覆盖）
        try:
            inst = instances[name].eval()
            ref_in = goldens[f"{name}_in"]
            fed = _adapt_input(ref_in, _declared_input(comp.contract), enc_in)
            if fed is None:
                table.append({"component": name, "max_abs_diff": None, "pass": None,
                              "skip": True,
                              "error": f"参考输入 {tuple(ref_in.shape)} 与该组件声明布局不同，"
                                       f"组件级不直接可比（由端到端覆盖）"})
                continue
            with torch.no_grad():
                out = inst(fed)   # 以参考输入单独跑该组件
            if isinstance(out, tuple):
                out = out[0]   # 组件返回 tuple（如 (x, attns)）取首个张量
            ref_out = goldens[f"{name}_out"]
            if out.shape != ref_out.shape and out.numel() == ref_out.numel():
                out = out.reshape(ref_out.shape)   # 仅布局变化，不改语义
            d = (out - ref_out).abs().max().item()   # 该组件漂移 max|Δ|
            table.append({"component": name, "max_abs_diff": d,
                          "pass": bool(torch.allclose(out, ref_out, atol=1e-5, rtol=1e-4))})
        except Exception as e:  # noqa: BLE001  组件接口失配/运行失败也记录进漂移表
            table.append({"component": name, "max_abs_diff": None,
                          "pass": False, "error": str(e)[:200]})
    return table


# ---------------------------------------------------------------- 驱动
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["exp", "ctrl"], default="exp")
    parser.add_argument("--checkpoint", type=str,
                        default=str(HERE / "checkpoints" / "patchtst_etth1.pt"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    configs = build_config()                        # 实验配置（与训练/拆解同一份）
    proposal = load_proposal(args.group)            # 阶段一产物：拆解方案
    forward_mappings = load_forward_mappings(args.group)   # 阶段二产物：装配分段表（forward 每段 → 组件 / glue）
    classes = load_component_classes(args.group)    # 阶段二产物：组件类
    print(f"[阶段三] group={args.group}, 组件类 {len(classes)} 个")

    # ① 实例化
    instances, report = instantiate_components(classes, configs)
    for name, r in report.items():
        print(f"  + {name:<22} params={r['params']:<8} {'OK' if r['ok'] else 'XX ' + r['error']}")
    write_json(FIXTURES / f"stage3_instantiate_{args.group}.json", report)

    # ② 装配
    f_c = assemble(instances, forward_mappings, configs)   # f_c: 装配好的完整模型
    print(f"  装配 f_c 完成（{len(forward_mappings)} 段）")

    # 对照组：提案没有声明权重结构 → 走结构验证（数值等价不适用）
    if sum(len(c.weight_keys) for c in proposal.components) == 0:
        print("  [模式] 结构验证（提案未声明权重结构，训练权重无法加载）")
        torch.manual_seed(args.seed)
        x = torch.randn(2, configs.seq_len, configs.enc_in)
        model = Model(configs)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        rep = structural_report(model, f_c, instances, configs, x)
        fwd = rep["forward"]
        if fwd["ok"]:
            print(f"\n[结构验证] 前向 {'PASS' if fwd['shape_ok'] else 'FAIL'}  "
                  f"输出 {tuple(fwd['shape'])}（期望 {tuple(fwd['expected'])}）")
        else:
            print(f"\n[结构验证] 前向 FAIL  {fwd['error']}")
        p = rep["params"]
        print(f"[结构验证] 参数量 组件 {p['components']} vs 原模型 {p['original']}"
              f"  ({'一致' if p['match'] else '不一致'})")
        a = rep["shape_alignment"]
        print(f"[结构验证] 参数形状对齐率 {a['ratio']:.1%}（{a['matched']}/{a['original']}）")
        print("[结构验证] 数值等价 N/A —— " + rep["numeric_equivalence"])
        write_json(FIXTURES / f"stage3_verify_{args.group}.json", rep)
        return 0

    # ③ 加载权重（用阶段二显式产出的 weight_map）
    weight_maps = load_weight_maps(args.group)
    load_report = load_weights_into_components(args.checkpoint, instances, proposal, weight_maps)
    for name, r in load_report.items():
        status = "OK" if r["loaded"] else ("XX " + r["error"])
        print(f"  * {name:<22} loaded={r['loaded']} aligned={r['aligned']} {status}")
    write_json(FIXTURES / f"stage3_load_{args.group}.json", load_report)

    # ④ 数值验证
    torch.manual_seed(args.seed)
    x = torch.randn(2, configs.seq_len, configs.enc_in)   # x: 固定 seed 的测试输入
    model = Model(configs)                                # model: 原模型 M
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))  # 加载同一份训练权重

    e2e = run_end2end_generic(model, f_c, x)   # e2e: 端到端等价结果
    if e2e.get("error"):
        print(f"\n[Step1 端到端] FAIL  装配失败: {e2e['error']}")
    else:
        print(f"\n[Step1 端到端] allclose={'PASS' if e2e['pass'] else 'FAIL'}  "
              f"max|Δ|={e2e['max_abs_diff']:.3e}  相对误差={e2e['max_rel_err']:.3e}")

    comp_table = run_component_golden_generic(model, instances, proposal, x,
                                              enc_in=configs.enc_in)   # 组件级漂移表
    print("[Step2 组件级参考]")
    for row in comp_table:
        if row.get("skip"):
            print(f"  {row['component']:<22} SKIP  {row['error']}")
        elif row.get("error"):
            print(f"  {row['component']:<22} FAIL  {row['error']}")
        else:
            print(f"  {row['component']:<22} max|Δ|={row['max_abs_diff']:.3e}  "
                  f"{'PASS' if row['pass'] else 'FAIL'}")
    write_json(FIXTURES / f"stage3_verify_{args.group}.json",
               {"end2end": e2e, "components": comp_table})
    return 0


if __name__ == "__main__":
    sys.exit(main())
