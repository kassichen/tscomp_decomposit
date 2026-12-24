"""用 LLM 驱动阶段二（Component Implementation，Eq. 4）。

- implement()               : 对每个组件，LLM 读源码 + spec（实验组再附 weight_keys/shapes）
                             生成组件代码，写到 output_dir，importlib 加载，注册进 workspace。
- generate_forward_mappings(): LLM 产出 forwardMappings（覆盖原 forward 每段 → 组件/reuse/glue）。
- contract_checks()         : 确定性验证门（语法/导入/注册）。

LLM 只负责生成 code + forwardMappings；能否加载、语法对不对由确定性检查校验。
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .artifacts import Candidate, ContractCheck, ForwardMapping, Proposal
from .checks import check_import, check_registry, check_syntax
from .contracts import canon_dim as _canon_dim          # 与阶段一共享同一套维度符号归一
from .contracts import parse_contract as _parse_contract
from .contracts import single_contract_concerns
from .llm import LLMClient, MockClient, extract_json
from .pipeline import ComponentImplementation
from .slots import SLOTS


def _parse_segment(obj: dict, idx: int) -> ForwardMapping:
    """解析单个 ForwardMapping 段对象，带默认值。"""
    return ForwardMapping(
        segment=obj.get("segment", f"seg_{idx}"),
        slot=obj.get("slot", "glue"),
        component=obj.get("component"),
        contract=obj.get("contract", ""),
        op=obj.get("op"),
        inputs=obj.get("inputs", ["output"]),
        provides=[str(k) for k in (obj.get("provides") or [])],
        consumes=[str(k) for k in (obj.get("consumes") or [])],
    )


def _parse_forward_mappings(obj) -> list[ForwardMapping]:
    items = obj.get("mappings", []) if isinstance(obj, dict) else obj
    out = []
    for i, m in enumerate(items):
        if not isinstance(m, dict):
            continue
        out.append(_parse_segment(m, i))
    return out


def _is_literal_dim(t: str) -> bool:
    return t.lstrip("-").isdigit()


def _file_digest(path) -> str:
    """代码文件指纹：判断修复轮是否真的改了东西。"""
    import hashlib
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        return ""


def _expand_dims(dims):
    """把 B*C 展开成 B,C，便于比较「合并/拆分」两种写法。"""
    out = []
    for d in dims:
        out.extend(["B", "C"]) if d == "B*C" else out.append(d)
    return out


def _apply_reshape(dims, target):
    """按 reshape 的语义把符号维重组；不能由「连续合并/拆分」得到就返回 None。

    允许的唯一合并是 B,C -> B*C，唯一拆分为 B*C -> B,C；
    其余换序（例如 (B,L,C) -> (B,C,L)）用 reshape 实现会打乱数据，必须走 permute。
    """
    out, i, ti = [], 0, 0
    while ti < len(target):
        t = target[ti]
        if _is_literal_dim(t):
            return None                      # 数字维无法符号推演，本段不做判定
        if (i < len(dims) and dims[i] == "B*C" and t == "B"
                and ti + 1 < len(target) and target[ti + 1] == "C"):
            out += ["B", "C"]
            i += 1
            ti += 2
            continue
        if i < len(dims) and t == dims[i]:
            out.append(t)
            i += 1
            ti += 1
            continue
        if (t == "B*C" and i + 1 < len(dims)
                and dims[i] == "B" and dims[i + 1] == "C"):
            out.append("B*C")
            i += 2
            ti += 1
            continue
        return None
    if i != len(dims):
        return None
    return out


def _dag_contract_shapes(contract: str):
    """解析 DAG 版 contract，返回 (输入形状列表, 输出形状列表)。

    兼容线性链与并行分支的两种写法：
      - 单路  '(B,L,C)->(B,C,L)'                 → [('B','L','C')], [('B','C','L')]
      - 多路相加 '(B,C,H)+(B,C,H)->(B,C,H)'      → [('B','C','H'),('B','C','H')], [('B','C','H')]
      - tuple 输出 '(B,L,C)->((B,L,C),(B,L,C))'  → [('B','L','C')], [('B','L','C'),('B','L','C')]
    规则：去掉括号与加号后按逗号切分维度符号；嵌套括号分组对应 tuple 的多路输出。
    """
    import re
    if not contract or "->" not in contract:
        return None, None

    def _side(s: str) -> list[tuple]:
        s = s.strip()
        # 去掉最外层括号（若有），得到内部表达式
        # 匹配所有形如 ( ... ) 的括号组（允许嵌套）
        # 先按顶层 '+' 拆成多路，每路再解析括号内维度
        parts = []
        depth = 0
        cur = []
        for ch in s:
            if ch == "(":
                depth += 1
                cur.append(ch)
            elif ch == ")":
                depth -= 1
                cur.append(ch)
            elif ch == "+" and depth == 0:
                parts.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        parts.append("".join(cur))
        # 每个 part 可能是 "(B,L,C)" 或 "((B,L,C),(B,L,C))"（tuple 多路）
        out = []
        for p in parts:
            p = p.strip()
            # 若是嵌套 tuple（含多个括号组），拆成多路
            inner_groups = re.findall(r"\(([^()]*)\)", p)
            if len(inner_groups) > 1:
                for g in inner_groups:
                    dims = tuple(_canon_dim(t.strip()) for t in g.split(",") if t.strip())
                    if dims:
                        out.append(dims)
            else:
                body = p.strip("() ")
                dims = tuple(_canon_dim(t.strip()) for t in body.split(",") if t.strip())
                if dims:
                    out.append(dims)
        return out

    left, right = contract.split("->", 1)
    in_shapes, out_shapes = _side(left), _side(right)
    if not in_shapes or not out_shapes:
        return None, None
    return in_shapes, out_shapes


def _glue_shape_issue(m, symbols: dict = None) -> str | None:
    """验证 glue 段的形状正确性：统一用量化推演（真张量执行），无 symbols 时兜底用符号推演。

    量化推演：把契约的符号维解析成具体数字 → 造真张量 → 按 op 执行 → 比对输出形状。
    符号推演（兜底）：无 symbols 或不认识符号时，在标签层面对齐维数做推演。
    """
    in_shapes, out_shapes = _dag_contract_shapes(m.contract)
    if in_shapes is None or out_shapes is None:
        return None
    # 多路输入/输出时取首路做形状推演（DAG 里多路汇合用 inputs/op 表达）
    src, dst = in_shapes[0], out_shapes[0]

    # 有 symbols 且能解析 → 统一走量化推演（真张量执行），
    # 不区分有没有数字维 / -1，统一处理
    err = _glue_shape_issue_concrete(m, src, dst, symbols)
    if err is not None:
        # 返回具体的错误字符串或 None（None 表示无法判定，降级到符号推演）
        pass  # err 可能有真错误，也可能是 None（无法判定）
    if err is not None:
        return err

    # 兜底：符号推演（无 symbols 或量化推演无法判定时）
    if not m.op:
        return (None if _expand_dims(list(src)) == _expand_dims(list(dst))
                else f"{m.segment}: 声明 {m.contract} 变了形状，但没有给 op")
    dims = list(src)
    has_multi_input_op = False
    for op in m.op:
        if not isinstance(op, dict):
            return None          # op 不是对象，由 fwm_glue_op 报错
        kind = op.get("op")
        if kind in ("cat", "stack", "chunk", "split"):
            has_multi_input_op = True
        try:
            dims = _symbolic_apply_op(kind, op, dims, m.segment)
        except ValueError as e:
            return str(e)
    # cat/stack/chunk/split 的符号推演无法精确推演拼接/拆分维的标签，
    # 且量化推演已在上方验证过（有 symbols 时），
    # 此处跳过输出形状比对，仅验证 op 本身无异常。
    if not has_multi_input_op and _expand_dims(dims) != _expand_dims(list(dst)):
        return f"{m.segment}: op 推演结果 {tuple(dims)} ≠ 声明输出 {tuple(dst)}"
    return None


# 所有支持 glue 操作的符号推演（不依赖具体数值，只跟踪维度标签变化）
_GLUE_SYMBOLIC_OPS = {
    "permute", "transpose", "reshape", "unsqueeze", "squeeze",
    "expand", "flatten", "unflatten", "view",
    # cat/stack → 符号层放行（仅验证维数不变，不精确推演拼接维标签），
    #              量化层用造 2 路输入真张量验证形状正确性。
    # chunk/split/select/indexing/repeat → 需要数值依赖，降级到量化推演
    # add/mul/mul_by_state/add_by_state → 形状不变
}


def _symbolic_apply_op(kind: str, op: dict, dims: list, seg_name: str) -> list:
    """符号推演：在维度标签层面跟踪一种 op 的形状变化。返回新的 dims 列表。

    对于需要具体数值的 op（cat/chunk/split 等），抛出 ValueError 调用方降级到量化推演。
    """
    if kind == "permute":
        d = op.get("dims") or []
        if sorted(d) != list(range(len(dims))):
            raise ValueError(f"{seg_name}: permute {d} 与当前维数 {len(dims)} 不匹配")
        return [dims[i] for i in d]

    if kind == "transpose":
        d0, d1 = op["dim0"], op["dim1"]
        out = list(dims)
        out[d0], out[d1] = out[d1], out[d0]
        return out

    if kind == "reshape":
        target = [str(t).replace(" ", "") for t in (op.get("shape") or [])]
        if any(_is_literal_dim(t) for t in target):
            raise ValueError(f"{seg_name}: reshape 含数字维 {target}，降级到量化推演")
        new = _apply_reshape(dims, target)
        if new is None:
            raise ValueError(f"{seg_name}: reshape {target} 不能由 {tuple(dims)} "
                             f"连续合并/拆分得到（若要换维序，请改用 permute/transpose）")
        return new

    if kind == "view":
        target = [str(t).replace(" ", "") for t in (op.get("shape") or [])]
        if any(_is_literal_dim(t) for t in target):
            raise ValueError(f"{seg_name}: view 含数字维 {target}，降级到量化推演")
        new = _apply_reshape(dims, target)
        if new is None:
            raise ValueError(f"{seg_name}: view {target} 不能由 {tuple(dims)} 连续合并/拆分得到")
        return new

    if kind == "unsqueeze":
        dim = op.get("dim", -1)
        ndim = len(dims)
        dim = dim if dim >= 0 else ndim + 1  # unsqueeze 可以插在末尾+1
        out = list(dims)
        out.insert(dim, "1")
        return out

    if kind == "squeeze":
        dim = op.get("dim", None)
        if dim is None:
            return [d for d in dims if d != "1"]
        ndim = len(dims)
        dim = dim if dim >= 0 else ndim + dim
        if dim < len(dims) and dims[dim] == "1":
            out = list(dims)
            out.pop(dim)
            return out
        return list(dims)  # squeeze 非 1 的维无效，形状不变

    if kind == "expand":
        # expand 不改变操作数的维数，只是把 1 扩展成 n
        target = [str(t).replace(" ", "") for t in (op.get("shape") or [])]
        if len(target) != len(dims):
            raise ValueError(f"{seg_name}: expand {target} 维数 {len(target)} ≠ 当前 {len(dims)}")
        # 符号推演：expand 的维数标签和 dims 相同（只是"数值"变了，标签不变）
        return list(dims)

    if kind == "flatten":
        s = op.get("start_dim", 0)
        e = op.get("end_dim", -1)
        ndim = len(dims)
        s = s if s >= 0 else ndim + s
        e = e if e >= 0 else ndim + e
        if s >= ndim or e >= ndim or s > e:
            raise ValueError(f"{seg_name}: flatten start={s} end={e} 越界 (ndim={ndim})")
        merged = "*".join(dims[s:e + 1])
        out = dims[:s] + [merged] + dims[e + 1:]
        return out

    if kind == "unflatten":
        s = op.get("dim", 0)
        ndim = len(dims)
        s = s if s >= 0 else ndim + s
        target = [str(t).replace(" ", "") for t in (op.get("shape") or [])]
        if s >= ndim:
            raise ValueError(f"{seg_name}: unflatten dim={op.get('dim')} 越界 (ndim={ndim})")
        out = dims[:s] + target + dims[s + 1:]
        return out

    if kind in ("contiguous",):
        return list(dims)

    # 形状不变的操作
    if kind in ("add", "mul", "add_by_state", "mul_by_state"):
        return list(dims)

    # cat / stack / chunk / split：多输入或多输出操作。
    # glue 段本质是单输入单输出的形状变换段，但 LLM 可能用它做简单拼接/拆分。
    # 符号层无法精确推演（需要知道 n_inputs/n_chunks），直接信任放行。
    # 量化推演时 cat/stack 用 extra_input 模拟多输入，chunk/split 已取第一个分支，
    # 但形状验证不准确，因此直接信任放行，由装配器运行时保证正确性。
    if kind in ("cat", "stack", "chunk", "split"):
        return list(dims)

    # 需要数值计算的操作，符号推演无能力处理，抛给量化推演
    raise ValueError(f"{seg_name}: {kind} 需要量化推演，降级到真张量执行")


def _glue_shape_issue_concrete(m, src, dst, symbols: dict = None) -> str | None:
    """用量化推演（造真张量执行 op）验证 glue 段的形状正确性。

    符号推演无法处理数字维 / -1，量化推演用真实数字执行，准确拦截语义错误。
    返回 str 表示错误，None 表示无问题或无法判定（降级到符号推演）。
    """
    if not m.op or not symbols:
        return None

    def resolve(dims):
        out = []
        for d in dims:
            if d.lstrip("-").isdigit():
                out.append(int(d))
                continue
            if d == "B*C":
                if "B" not in symbols or "C" not in symbols:
                    return None
                out.append(int(symbols["B"]) * int(symbols["C"]))
                continue
            if d not in symbols:
                return None
            out.append(int(symbols[d]))
        return tuple(out)

    want_in = resolve(src)
    want_out = resolve(dst)
    if want_in is None or want_out is None:
        return None

    import torch

    x = torch.zeros(want_in)
    try:
        for op in m.op:
            if not isinstance(op, dict):
                return None
            kind = op.get("op")
            # cat / stack 需要多输入。glue 段中各路形状相同，复制一份做量化推演。
            if kind in ("cat", "stack"):
                x = torch.zeros(want_in)
                y = torch.zeros(want_in)
                x = _concrete_apply_op(kind, op, x, symbols, m.segment, extra_input=y)
            else:
                x = _concrete_apply_op(kind, op, x, symbols, m.segment)
        got = tuple(x.shape)
    except Exception as e:
        return f"{m.segment}: glue 量化推演失败（{type(e).__name__}: {str(e)[:80]}）"

    if got != want_out:
        return (f"{m.segment}: glue 量化推演结果 {got} ≠ 声明输出 {want_out}"
                f"（操作: {[o.get('op', '?') for o in m.op]}）")
    return None


def _concrete_apply_op(kind: str, op: dict, x, symbols: dict, seg_name: str,
                       extra_input=None):
    """量化推演：在真实张量上执行一种 glue 操作，返回处理后的张量。

    支持所有 glue 操作。需要符号→数值解析的，查 symbols dict。
    """
    def resolve_shape(shape_spec):
        concrete = []
        # LLM 可能使用别名（如 pred_len 代替 H, seq_len 代替 L 等）
        _SYMBOL_ALIASES = {
            "pred_len": "H", "predict_len": "H", "predict_length": "H",
            "seq_len": "L", "seq_length": "L", "sequence_len": "L", "sequence_length": "L",
            "enc_in": "C", "num_channels": "C", "n_channels": "C", "n_vars": "C",
            "d_model": "d", "model_dim": "d", "hidden_dim": "d", "hidden_size": "d",
            "batch": "B", "batch_size": "B",
            "num_patches": "Np", "n_patches": "Np", "patch_num": "Np",
        }
        for s in shape_spec:
            s = str(s).replace(" ", "")
            if s == "-1" or s == "- 1":
                concrete.append(-1)
            elif s.lstrip("-").isdigit():
                concrete.append(int(s))
            elif s == "B*C":
                concrete.append(int(symbols["B"]) * int(symbols["C"]))
            elif s in _SYMBOL_ALIASES:
                alias = _SYMBOL_ALIASES[s]
                if alias in symbols:
                    concrete.append(int(symbols[alias]))
                else:
                    raise ValueError(f"符号别名 {s} -> {alias}，但 {alias} 不在 symbols 中")
            elif s in symbols:
                concrete.append(int(symbols[s]))
            else:
                raise ValueError(f"无法解析形状符号: {s}")
        return concrete

    if kind == "permute":
        return x.permute(*op["dims"])
    elif kind == "transpose":
        return x.transpose(op["dim0"], op["dim1"])
    elif kind == "reshape":
        target_shape = resolve_shape(op["shape"])
        try:
            return x.reshape(target_shape)
        except RuntimeError as e:
            n_in = x.numel()
            n_target = 1
            for s in target_shape:
                n_target *= s if s > 0 else 1
            raise RuntimeError(
                f"reshape {target_shape}: 输入元素数 {n_in} ≠ 目标元素数 {n_target} ({e})") from e
    elif kind == "view":
        target_shape = resolve_shape(op["shape"])
        try:
            return x.view(target_shape)
        except RuntimeError as e:
            n_in = x.numel()
            n_target = 1
            for s in target_shape:
                n_target *= s if s > 0 else 1
            raise RuntimeError(
                f"view {target_shape}: 输入元素数 {n_in} ≠ 目标元素数 {n_target} ({e})") from e
    elif kind == "unsqueeze":
        return x.unsqueeze(op["dim"])
    elif kind == "squeeze":
        return x.squeeze(op.get("dim"))
    elif kind == "expand":
        return x.expand(*resolve_shape(op["shape"]))
    elif kind == "contiguous":
        return x.contiguous()
    elif kind == "flatten":
        return x.flatten(start_dim=op.get("start_dim", 0), end_dim=op.get("end_dim", -1))
    elif kind == "unflatten":
        return x.unflatten(op["dim"], resolve_shape(op["shape"]))
    elif kind == "select":
        return x.select(dim=op["dim"], index=op["index"])
    elif kind == "indexing":
        slices = [slice(None)] * x.ndim
        for i, idx in enumerate(op["indices"]):
            slices[i] = slice(0, idx + 1) if isinstance(idx, int) else idx
        return x[tuple(slices)]
    elif kind == "repeat":
        return x.repeat(*op["times"])
    elif kind == "chunk":
        chunks = x.chunk(op["chunks"], dim=op.get("dim", -1))
        idx = op.get("index", 0)
        return chunks[idx]
    elif kind == "split":
        parts = x.split(op["split_size"], dim=op.get("dim", -1))
        idx = op.get("index", 0)
        return parts[idx]
    elif kind == "cat":
        import torch
        dim = op.get("dim", 0)
        y = extra_input if extra_input is not None else x
        return torch.cat([x, y], dim=dim)
    elif kind == "stack":
        import torch
        dim = op.get("dim", 0)
        y = extra_input if extra_input is not None else x
        return torch.stack([x, y], dim=dim)
    elif kind in ("contiguous",):
        return x.contiguous()
    # 形状不变的操作
    elif kind in ("add", "mul", "add_by_state", "mul_by_state"):
        return x  # 量化推演只关心形状，不关心数值
    else:
        raise ValueError(f"量化推演不支持的操作: {kind}")


class LLMComponentImplementation(ComponentImplementation):
    def __init__(self, llm: LLMClient, source_files: dict[str, str],
                 model_name: str = "PatchTST",
                 use_weight_structure: bool = False,
                 state_dict_shapes: dict = None,
                 reference_impls: dict[str, str] = None,
                 output_dir: str | Path = None,
                 parse_retries: int = 1,
                 fwm_retries: int = 2,
                 rimpl: int = 2,
                 prompt_layout: str = "cached",
                 max_workers: int = 1,
                 shape_probe=None,
                 recorder=None,
                 record_ctx: dict = None):
        super().__init__(rimpl=rimpl)
        self.llm = llm
        self.source_files = source_files
        self.model_name = model_name
        self.use_weight_structure = use_weight_structure
        self.state_dict_shapes = state_dict_shapes or {}
        self.reference_impls = reference_impls or {}   # {组件名 或 槽位: 参考实现代码}
        self.output_dir = Path(output_dir)
        self.parse_retries = parse_retries
        # forwardMappings 的重试预算单独放宽：它的 prompt 只有几 KB（不到整轮成本的 2%），
        # 但它一旦收敛不了，前面几十万 token 的组件生成就全部作废。
        self.fwm_retries = fwm_retries
        self.forward_mappings: list[ForwardMapping] = []
        # prompt 布局："cached" = 固定内容在前、变动内容在后（吃前缀缓存）；
        #              "legacy" = 论文原始顺序（变动内容在前），用于结果逐字对照
        self.prompt_layout = prompt_layout
        # 并发度：1 = 串行；>1 = 组件生成与评审并发
        self.max_workers = max_workers
        self._prefix_cache: str | None = None
        # 形状门：给了就按声明形状真跑一遍 forward（见 framework/shape_probe.py）
        self.shape_probe = shape_probe
        # 过程记录：给了就写事件流、按版本存代码（见 framework/runlog.py）
        self.recorder = recorder
        self.record_ctx = dict(record_ctx or {})
        self._probe_results: dict[str, object] = {}
        # 形状门顺带发现的「外部状态依赖」：组件名 -> __init__ 里置 None 的状态槽
        self._probe_state: dict[str, list[str]] = {}
        # workspace 引用（implement() 时设置）：最终 FWM 与代码对账修复后需同步更新组件类
        self._workspace: dict | None = None
        # A 验证粒度：装配链前缀「真实张量形状流」自检结果（段名 -> 诊断字典）
        # B 修复反馈质量：据此把期望形状、上游真实喂入形状、位置等结构化信息补进修复上下文
        self._flow_diagnostics: dict[str, dict] = {}
        self._flow_by_component: dict[str, dict] = {}
        self._component_positions: dict[str, tuple[int, int]] = {}

    # ---------------------------------------------------------------- 记录
    def _log(self, action: str, **fields):
        """写一条过程事件（没接记录器时是空操作，框架其余部分不受影响）。"""
        if self.recorder is not None:
            self.recorder.event(action, **{**self.record_ctx, **fields})

    # ---------------------------------------------------------------- prompts
    def _impl_system(self) -> str:
        return (
            "你是模型拆解 Agent 的「实现者」(Agentimp)。"
            "根据组件划分与源码，生成一个可直接运行的 PyTorch 组件（自包含 nn.Module）。"
            "只输出一个 JSON 对象：{\"code\": \"<完整 Python 代码字符串>\"}。"
            "注意：如果原模型中的该组件 forward 返回 tuple（如 (x, mask) 或 (output, hidden)），"
            "你的 forward 也必须返回相同的 tuple；不要强行解包成单个张量。"
            "组件内部实现的 permute/reshape/transpose 等形状变换是该组件内部的自由行为，"
            "不要在组件外部再通过 glue 重复做相同的变换。"
        )

    def _source_text(self) -> str:
        return "\n\n".join(f"===== {p} =====\n{c}" for p, c in self.source_files.items())

    # ---- 布局 cached：固定前缀（源码 + 通用规则）在前，变动任务在后 ----
    def _fixed_prefix(self) -> str:
        """对所有组件逐字节相同的部分：模型名 + 源码全文 + 通用输出要求。

        这段占单次 prompt 的约 98% 体积（约 56KB），原先排在「组件名/机制/形状约束」之后，
        而前缀缓存在第一个不同 token 处就失效 —— 等于这 56KB 每次都以全价重发。
        挪到最前面之后，同一 run 内的 7 次生成请求共享同一前缀，缓存才能命中。
        """
        if self._prefix_cache is None:
            self._prefix_cache = (
                f"模型：{self.model_name}\n\n"
                f"以下是该模型的全部源码，作为阅读材料（本段固定，与具体组件无关）：\n\n"
                f"{self._source_text()}\n\n"
                "输出要求（对所有组件一致）：\n"
                "生成一个组件类，构造函数签名 __init__(self, configs)，并实现该组件的 forward；"
                "类名必须与下面「本次任务」中给出的组件名逐字相同。\n"
                "forward 的签名必须是 forward(self, x)，只接收一个张量参数；不要额外位置参数"
                "（例如 forward(self, x, b, c) 不行），所需维度从 configs 或张量形状自行推出。\n"
                "注意：如果原模型中的该组件 forward 返回 tuple，你的 forward 也必须返回同样的 tuple；"
                "不要强行解包成单个张量。\n"
                "组件内部实现的 permute/reshape/transpose 等形状变换是该组件内部的自由行为，"
                "无需在组件外部再通过 glue 重复做相同的变换。\n"
                "组件内部必须完整复现原模块的算子，包括激活函数（GELU/ReLU）、残差、dropout；"
                "激活函数属于组件机制，不能放到 glue 段（glue 只允许 permute/reshape 这类纯形状变换）。\n"
                "同时显式给出 weight_map：把每个原模型 state_dict key 映射到你生成的组件内部的 "
                "state_dict key（因为你才知道内部参数怎么命名）。\n"
                "若该组件需要把中间量交给后续组件（例如归一化的 means/stdev 会被反归一化用到），"
                "必须在实例上以同名属性保存（self.means = ...），只在 forward 的局部变量里保留是不够的。\n"
                '输出 JSON 对象，格式：{"code": "<完整 Python 代码>", '
                '"weight_map": {"<原模型 key>": "<组件内部 key>", ...}, '
                '"mappings": [{"segment": "<段名>", "slot": "<槽位名或glue>", '
                '"component": "<组件名或null>", "contract": "<形状约束>", '
                '"op": [<操作字典>] 或 null, '
                '"inputs": ["<输入来源>", ...], '
                '"provides": ["<状态名>", ...], '
                '"consumes": ["<状态名>", ...]}]}'
                "  —— mappings 至少包含本组件自身对应的 segment（component 填本组件名）。"
                "inputs 说明该段从哪些上游段取张量：[\"output\"] 表示取上一段输出（线性链默认）；"
                "[\"x\"] 表示取原始模型输入；[\"<上游段名>\"] 表示取指定段名的输出（用于并行分支的分叉/汇合）；"
                "[\"<上游段名>#0\"] 表示取该段返回 tuple 的第 0 路（#1 为第 1 路）。"
                "若原模型有并行分支（如分解后两路线性再相加），不要硬塞进线性链，"
                "应把各支路组件各自声明为一段、用 inputs 指向分叉源段（或其 tuple 分路），"
                "再用 inputs 含两个段名、op 为 add/cat 的 glue 段汇合。"
                "重要：PyTorch 禁止 register_buffer / register_parameter 的「名字参数」含 '.' 字符"
                "（如 register_buffer('position_embedding.pe', pe) 会报错），但 state_dict 的键名"
                "可以含 '.'（那是子模块层级路径，如 linear.weight）。若原模型某 buffer 的权重 key 带点"
                "（如 position_embedding.pe），请用嵌套子模块实现：建一个子模块，在其中以不含点的名字"
                "register_buffer('pe', ...)，使 state_dict 自然产生带点 key；"
                "不要为了对齐 key 而把带点路径直接写进 register_buffer 的名字参数。"
            )
        return self._prefix_cache

    def _task_block(self, spec) -> str:
        """每个组件各不相同的部分：输入输出形状、机制、权重约束、参考实现。"""
        parts = [
            "本次任务：\n"
            f"组件名：{spec.name}（槽位 {spec.slot}，role={spec.role}）\n"
            f"机制：{spec.mechanism}\n"
            f"来源源码位置：{spec.source}\n"
            f"张量形状约束（输入形状 -> 输出形状）：{spec.contract}"
        ]
        if self.use_weight_structure:
            keys = "\n".join(
                f"- {k}  {tuple(self.state_dict_shapes[k])}"
                for k in spec.weight_keys if k in self.state_dict_shapes)
            parts.append(
                f"该组件必须拥有的 state_dict 参数（key 与形状）：\n{keys}\n"
                "约束：各参数的形状必须与上述 shape 一一对应，不要增删参数、不要改变形状；"
                "内部参数名可以与上述原模型 key 不同，只需在 weight_map 中把每个原模型 key "
                "映射到你的组件内部 key，使原模型权重能加载即可。"
                "注意 register_buffer / register_parameter 的名字参数禁止含 '.'："
                "若原模型 key 带点（如 position_embedding.pe），请用嵌套子模块 + 不含点的合法名字注册，"
                "让 state_dict 自然产生带点 key，不要直接把带点路径写进 register_buffer 的名字。"
            )
        ref = self.reference_impls.get(spec.name) or self.reference_impls.get(spec.slot)
        if ref:
            parts.append(f"同槽位参考实现（仅供接口风格参考，不要照抄实现手段）：\n```python\n{ref}\n```")
        return "\n\n".join(parts)

    def _impl_user_legacy(self, spec) -> str:
        """优化前的原始 prompt 布局（变动内容在最前，源码在中间）。

        保留它是为了让 --profile paper 产出的 prompt 与历史 run 逐字相同，
        结果可与论文/此前的实验对照；不要在这里做「顺手优化」，
        措辞（含「张量契约」这类旧说法）也一并保持原样 —— 换词就不可对照了。
        """
        parts = [
            f"模型：{self.model_name}",
            f"组件名：{spec.name}（槽位 {spec.slot}，role={spec.role}）",
            f"机制：{spec.mechanism}",
            f"来源源码位置：{spec.source}",
            f"张量契约（I/O 边界）：{spec.contract}",
        ]
        if self.use_weight_structure:
            keys = "\n".join(
                f"- {k}  {tuple(self.state_dict_shapes[k])}"
                for k in spec.weight_keys if k in self.state_dict_shapes)
            parts.append(
                f"\n该组件必须拥有的 state_dict 参数（key 与形状）：\n{keys}\n"
                "约束：生成的组件代码，其内部参数命名与形状必须与上述 key/shape 一一对齐，"
                "使原模型权重能直接加载；不要增删参数、不要改变形状。"
            )
        ref = self.reference_impls.get(spec.name) or self.reference_impls.get(spec.slot)
        if ref:
            parts.append(f"\n同槽位参考实现（仅供接口风格参考，不要照抄实现手段）：\n```python\n{ref}\n```")
        parts.append(f"\n源码：\n{self._source_text()}")
        parts.append(
            f"\n要求：生成一个名为 `{spec.name}` 的类，构造函数 `__init__(self, configs)`，"
            "实现该组件的 forward。"
        )
        if self.use_weight_structure:
            parts.append(
                "同时显式给出 weight_map：把每个原模型 state_dict key 映射到你生成的组件内部"
                "的 state_dict key（因为你才知道内部参数怎么命名）。"
                "只输出 JSON：{\"code\": \"<完整 Python 代码>\", \"weight_map\": {\"<原模型 key>\": \"<组件内部 key>\", ...}}"
            )
        else:
            parts.append(
                "如果组件的 forward 中有可学习参数，可选地给出 weight_map："
                "{\"code\": \"...\", \"weight_map\": {\"<原模型 key>\": \"<组件内部 key>\", ...}}；"
                "weight_map 可为空对象 {}（阶段三会自动做前缀匹配对齐）。"
            )
        return "\n\n".join(parts)

    def _impl_user(self, spec, is_last: bool = False,
                   prev_mappings: list[ForwardMapping] | None = None,
                   require_mappings: bool = True) -> str:
        if self.prompt_layout == "legacy":
            return self._impl_user_legacy(spec)
        # 拼凑前序 mappings 一览（已确定的 ForwardMapping 段快照）
        # 列出段名 + 输出形状，供本组件用 inputs 引用上游段（DAG 分叉/汇合）
        prev_fwm_snapshot = ""
        if prev_mappings:
            lines = []
            for m in prev_mappings:
                comp_name = m.component or f"glue({m.segment})"
                _, outs = _dag_contract_shapes(m.contract)
                out_shape = outs[0] if outs else None
                lines.append(
                    f"  - 段名 '{m.segment}': {m.contract}  [{comp_name}]"
                    + (f"  → 该段输出张量形状 {out_shape}" if out_shape else "")
                )
            prev_fwm_snapshot = (
                "\n\n已确定的 ForwardMapping 段（按执行顺序）；"
                "你的 mappings 中 inputs 可引用下列任意段名来取它的输出张量：\n"
                + "\n".join(lines)
            )
        # 新增本组件段的 mapping 输出要求
        last_note = ""
        if is_last:
            last_note = (
                "\n特别注意：你是最后一个组件。整条装配链的最终输出形状必须是 (B,H,C)。"
                "你的组件输出之后的剩余 glue（如果有）也必须保证最终落到 (B,H,C)。"
            )
        # mappings 输出要求
        mappings_req = ""
        if require_mappings:
            mappings_req = (
                "\n\n重要：除了 'code' 和 'weight_map'，本次输出还必须包含 'mappings' 字段。"
                "mappings 是一个数组，包含从上一段输出到本组件段输出之间的所有 ForwardMapping 段。"
                "至少包含本组件自身的 segment（slot 为功能槽位，component 为当前组件名），"
                "以及如果有必要的话，本组件之前的 glue segment（slot 为 'glue'，component 为 null）。"
                "inputs 可为 [\"output\"]（取上一段输出）、[\"x\"]（取原始输入）、"
                "[\"<已确定段名>\"] 或 [\"<已确定段名>#idx\"]（取指定上游段的输出或其 tuple 分路，"
                "用于并行分支分叉/汇合；汇合 glue 段的 inputs 写两个段名、op 用 add/cat）。"
                "mappings 里各段按执行顺序排列，被引用的段必须排在引用它的段之前。"
                "格式：\n"
                '{"code": "...", "weight_map": {...}, '
                '"mappings": [{"segment": "<段名>", "slot": "<槽位名或glue>", '
                '"component": "<组件名或null>", "contract": "<形状约束>", '
                '"op": [<操作字典>] 或 null, '
                '"inputs": ["output"], '
                '"provides": ["<状态名>", ...], '
                '"consumes": ["<状态名>", ...]}, ...]}'
            )
        else:
            mappings_req = (
                "\n\n输出格式："
                '{"code": "<完整 Python 代码>", '
                '"weight_map": {"<原模型 key>": "<组件内部 key>", ...}}；'
                "weight_map 可为空对象 {}（阶段三会自动做前缀匹配对齐）。"
            )
        return (self._fixed_prefix()
                + "\n\n" + self._task_block(spec)
                + prev_fwm_snapshot
                + last_note
                + mappings_req
            )

    def _fwm_system(self) -> str:
        return (
            "你是模型拆解 Agent 的「实现者」(Agentimp)。"
            "产出 forwardMappings：覆盖原模型 forward 的每一段，标为组件或 glue。"
            "关键格式要求：op 字段的类型必须是列表（数组），"
            "即使只有一个 glue 操作也写成 [{...}] 而不是 {...}。"
            "provides 和 consumes 必须是字符串列表 ['means', 'stdev'] 或省略（不要写成对象或 null）。"
            "只输出一个 JSON 对象。"
        )

    def _forward_hint(self, proposal: Proposal) -> str:
        """把每个组件 forward 的入口片段摘给分段表 Agent 看。

        分段表最容易犯的错，是把「组件代码里内部 permute 之后的布局」当成组件的输入形状写进
        contract（iTransformer 的 variate embedding、TSMixer 的 feature mixing 都这样错过两次）。
        根因是它只看到声明、没看到代码，凭想象补了一个前置 permute。
        这里把 forward 的第一行到第三行原样贴出来，让它看到组件自己已经在内部转了。
        """
        import re
        blocks = []
        for c in proposal.components:
            path = self.output_dir / f"{c.name}.py"
            try:
                code = path.read_text(encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue
            m = re.search(r"^(\s*)def forward\(.*?(?=\n\s*(?:def |class )|\Z)",
                          code, re.DOTALL | re.MULTILINE)
            body = (m.group(0) if m else "").strip().splitlines()
            snippet = "\n".join(f"    {ln.strip()}" for ln in body[:4] if ln.strip())
            blocks.append(f"- {c.name}：声明 {c.contract}\n{snippet}")
        if not blocks:
            return ""
        return ("\n各组件实际的 forward 入口（照它写分段表：组件吃进什么，就由上一段直接产出什么；"
                "组件内部已经做过的 permute/reshape 不要在外面再补一遍）：\n"
                + "\n".join(blocks) + "\n")

    def _fwm_user(self, proposal: Proposal, failures: list[str] = None) -> str:
        fail_part = ""
        if failures:
            fail_part = ("\n\n你上一次的 forwardMappings 未通过确定性检查，问题：\n"
                         + "\n".join(f"- {f}" for f in failures)
                         + "\n请修正后重新输出完整 JSON。")
        return (
            f"模型：{self.model_name}\n"
            f"组件清单：\n{proposal}\n"
            f"{self._forward_hint(proposal)}\n"
            "原模型 forward 的关键段（norm/denorm、input projection、embedding、backbone body、"
            "branches、residual、reshape、decoder、head）每一段都要映射。"
            "reshape/permute/transpose/squeeze 等只改形状或选择索引、不改语义的段标为 glue（component=null）。\n"
            "glue 段必须给出可执行的操作 op（这样装配器才能执行）；支持的 op 类型：\n"
            "  - permute 转置：{\"op\":\"permute\",\"dims\":[0,2,1]}\n"
            "  - transpose 交换两维：{\"op\":\"transpose\",\"dim0\":1,\"dim1\":2}\n"
            "  - reshape 变形：{\"op\":\"reshape\",\"shape\":[\"B\",\"C\",\"Np\",\"d\"]}（符号 B/C/Np/d/H/L 用字符串，派生维度用 -1）\n"
            "  - unsqueeze 增维：{\"op\":\"unsqueeze\",\"dim\":-1}\n"
            "  - squeeze 减维：{\"op\":\"squeeze\",\"dim\":-1}\n"
            "  - expand 扩展：{\"op\":\"expand\",\"shape\":[\"B\",\"C\",\"H\"]}\n"
            "  - flatten 展平：{\"op\":\"flatten\",\"start_dim\":2,\"end_dim\":-1}\n"
            "  - unflatten 恢复：{\"op\":\"unflatten\",\"dim\":2,\"shape\":[\"Np\",\"d\"]}\n"
            "  - select 选索引维：{\"op\":\"select\",\"dim\":2,\"index\":0}\n"
            "  - indexing 选前几行：{\"op\":\"indexing\",\"indices\":[0,1,2]}\n"
            "  - repeat 重复：{\"op\":\"repeat\",\"times\":[1,1,2]}\n"
            "  - chunk 切分：{\"op\":\"chunk\",\"chunks\":2,\"dim\":-1,\"index\":0}\n"
            "  - split 分割：{\"op\":\"split\",\"split_size\":128,\"dim\":-1,\"index\":0}\n"
            "  - add 相加（并行分支汇合）：{\"op\":\"add\"}（取 inputs 的第 1、2 个张量相加）\n"
            "  - cat 拼接：{\"op\":\"cat\",\"dim\":-1}（取 inputs 的第 1、2 个张量拼接）\n"
            "  - 一个 glue 段若有多个操作，op 用列表：[{...},{...}]\n"
            "组件段 op 为 null。\n"
            "装配表是 DAG（线性链只是特例）：每段用 inputs 声明从哪些上游段取张量，"
            "使并行分支（分解/多分支后相加）也能表达。\n"
            "  - inputs:[\"output\"] 表示取上一段输出（线性链，默认）\n"
            "  - inputs:[\"x\"] 表示取原始输入 x\n"
            "  - inputs:[\"<上游段名>\"] 表示取该段名的输出（分叉时多个下游段都引用同一个分叉源段；"
            "汇合时 glue 段引用两条支路段，inputs 写两个段名、op 用 add/cat）\n"
            "  - inputs:[\"<上游段名>#0\"] / [\"<上游段名>#1\"] 表示取该段 forward 返回 tuple 的第 0/1 路"
            "（如分解组件同时返回 seasonal 和 trend 两路时，用 #0/#1 分别送进两条支路）\n"
            "  - 被引用的段必须排在引用它的段之前（拓扑序）。\n"
            "硬约束（会被确定性检查，不通过要重做）：\n"
            "  1) 组件段的 contract 必须**逐字复制**上面「组件清单」里同名组件的张量形状约束"
            "（输入形状、输出形状都相同，包括箭头左边那一段）；装配器把 inputs 指定的上游张量直接喂给组件，"
            "不会替你补任何 permute/reshape。输入边形状对不上时，用 glue 段调和，"
            "而不是改组件自己的输入/输出形状。\n"
            "  2) 各段按拓扑序排列：任何被 inputs 引用的段必须排在引用它的段之前。\n"
            "  3) glue 只在必要时插入：若某条输入边的来源输出形状与本段输入形状已经相同，直接相连，不要插 glue。"
            "若不相同，则必须插一个 glue 段，且该 glue 的 (输入,输出) 正好补齐这个缺口"
            "（输入 == 来源段输出，输出 == 目标段输入）。\n"
            "  4) 若某组件在实现中产生了需要后续组件使用的状态（如 norm 的 means/stdev 被 denorm 使用），"
            "在产出段写 provides:[\"means\",\"stdev\"]，在消费段写 consumes:[\"means\",\"stdev\"]（名字与实例属性同名）；"
            "装配器会把产出方实例的同名属性交接给消费方实例。"
            "判定标准：只要某组件 forward 里读了 self.X、而 X 不是它自己在 __init__ 里创建的子模块/参数，"
            "就必须在产出段 provides:[\"X\"]、消费段 consumes:[\"X\"]，否则运行时 X 根本没被设置。\n"
            "  5) 每个 consumes 的名字必须由更早的段 provides 过。\n"
            "  6) contract 只能使用标准维度符号：B、C、L、Np、d、H（通道独立折叠可用 B*C），"
            "写成 (B,C,L)->(B*C,L) 这种形式；不要自造符号（如 CD/CI/eh 之类），"
            "否则相邻段的形状对不上，接不起来。\n"
            "  7) 组件的输入形状就是它「吃进什么」：原模型中被该组件吸收的算子，视为已在组件内部实现，"
            "前面不要再补 glue 去变换它。若某组件声明的输入形状已包含 permute/折叠的结果，"
            "说明该变换已在组件内部完成，前面**不要**再插对应的 glue 段；"
            "此时若上游段的输出形状与其声明输入一致，两者直接相邻即可。\n"
            "  8) 整条链的首末形状必须等于原模型的输入/输出：第一段的输入形状是 (B,L,C)，"
            "最后一段的输出形状是 (B,H,C)。如果第一段组件声明吃 (B,C,L)，说明它没吸收输入 permute，"
            "前面必须补一个 (B,L,C)->(B,C,L) 的 glue；如果最后一段组件已经直接吐出 (B,H,C)，"
            "后面**不要**再补任何 permute（补了就成了 (B,C,H)，与原模型输出不一致）。\n"
            "  10) 上面「各组件实际的 forward 入口」里，凡出现 self.某状态（该状态在 __init__ 里被置 None、"
            "等装配器赋值：means/stdev/last/trend_pred…），该组件所在段**必须**写 consumes:[状态名]，"
            "并在更早的某个段写 provides:[状态名]。漏写的直接判失败。\n"
            "  9) 折叠维回到输出布局要两步，缺一步就接不上：\n"
            "     - 入口：(B,L,C) -> (B*C,L) 是「先 permute(0,2,1) 成 (B,C,L)，再 reshape 成 (B*C,L)」；\n"
            "     - 出口：(B*C,H) -> (B,H,C) 是「先 reshape 成 (B,C,H)，再 permute(0,2,1) 成 (B,H,C)」。\n"
            "     这两步可以写在**同一个 glue 段**的 op 列表里，此时该段的 contract 直接写整段的结果"
            "（如 (B*C,H)->(B,H,C)），装配器按 op 列表顺序执行。"
            "注意 (B*C,H) 不能直接 permute 成 (B,H,C)（2 维 permute 还是 2 维，维数不会增加）。\n"
            "  11) 组件段的 inputs 说明该组件 forward 的输入来源（默认省略或写 [\"output\"]）：\n"
            "      - [\"output\"]: 取上一段的输出（默认，绝大多数情况）\n"
            "      - [\"x\"]: 取原始模型输入 x\n"
            "      - [\"x\", \"x_mark\"]: 取原始模型的多个输入\n"
            "      - [\"state\", \"trend\"]: 从跨段状态总线取\n"
            "      例如组件 forward(self, x, x_mark) 在 forward 里既用了上一段的输出又用了 x_mark，\n"
            "      则写 inputs: [\"output\", \"x_mark\"]，装配器按顺序传参。\n"
            "      写错 inputs 会导致组件拿不到正确输入（TypeError），所以务必准确。\n"
            "只输出 JSON，格式：\n"
            '{"mappings": [{"segment": "<段名>", "slot": "<槽位名或glue>", "component": "<组件名或null>", '
            '"contract": "<张量形状约束，写成 输入形状->输出形状>", '
            '"op": [{"op": "<操作名>", ...}] 或 null（组件段为 null，glue 段必须为数组，即使只有一个操作）}, '
            '"inputs": ["output"] 或 ["output", "x_mark"] 等, '
            '"provides": ["<状态名>", ...] 或省略（必须为字符串数组，不能是对象或单字符串）, '
            '"consumes": ["<状态名>", ...] 或省略}]}'
            + fail_part
        )

    # ---------------------------------------------------------------- 决策
    def _build_prev_context(self, prev_cands: list[Candidate],
                            prev_mappings: list[ForwardMapping] | None = None) -> str:
        """构造前序组件的上下文信息：各组件名、输出 contract、代码概要、FWM 声明。

        prev_mappings: 目前已累积的 ForwardMapping 段（含前序组件的 provides/consumes）。
        让 LLM 看到前面已经生成的组件，从而保证接口衔接正确。
        """
        if not prev_cands:
            return ""
        blocks = []
        # 把前序 mappings 按组件名索引（方便查询每个组件的 provides）
        provides_by_comp: dict[str, list[str]] = {}
        if prev_mappings:
            for m in prev_mappings:
                if m.component and m.provides:
                    provides_by_comp.setdefault(m.component, []).extend(m.provides)
        for c in prev_cands:
            # 读取代码并截取前几行作为摘要
            code_preview = ""
            try:
                lines = Path(c.module_path).read_text(encoding="utf-8").splitlines()
                # 取类定义 + forward 签名 + 函数体（取足够多行让 LLM 看到 self.xxx 赋值）
                preview_lines = []
                in_forward = False
                brace_depth = 0
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("class ") or stripped.startswith("def forward"):
                        in_forward = "forward" in line
                        preview_lines.append(line)
                    elif in_forward:
                        if stripped.startswith("def ") or stripped.startswith("class "):
                            break
                        preview_lines.append(line)
                        # 统计缩进深度来控制取到 forward 体的足够内容
                        if "{" in stripped:
                            brace_depth += 1
                        if "}" in stripped:
                            brace_depth -= 1
                        if len(preview_lines) > 25:
                            # 足够看到 self.xxx = ... 赋值了
                            if brace_depth <= 0 and any("return" in l for l in preview_lines[-3:]):
                                break
            except Exception:
                code_preview = "(无法读取代码)"
            # 关联该组件的 FWM provides 信息
            provides_info = ""
            comp_provides = provides_by_comp.get(c.spec.name, [])
            if comp_provides:
                provides_info = f"\n该组件在前序 FWM 中声明的 provides（供后续组件消费的状态）：{comp_provides}\n"
            blocks.append(
                f"===== 前序组件：{c.spec.name} =====\n"
                f"槽位：{c.spec.slot}\n"
                f"机制：{c.spec.mechanism}\n"
                f"张量形状约束（输入->输出）：{c.spec.contract}\n"
                f"{provides_info}"
                f"代码（类定义 + forward 主体）：\n```python\n{code_preview}\n```\n"
            )
        return (
            "\n\n以下是你之前已经生成的各组件的代码概要和输出契约（按 forward 顺序排列）：\n\n"
            + "\n---\n".join(blocks)
            + "\n\n重要提示：1) 你的组件 forward 接收的输入，实际就是上一个组件的输出。因此：\n"
            "   - 你的组件 **输入形状** 应该与上一个组件的输出形状一致（或可自然对接）\n"
            "   - 如果上一个组件的输出和你期望的输入有维序差异（如 (B,C,L) vs (B,L,C)），"
            "应当在你的 forward 内部做 permute/reshape 来转换，而不是依赖 glue\n"
            "2) 前序组件在 FWM 中声明的 provides 状态，是它承诺会保存到 self.xxx 上的。"
            "如果你的组件需要消费某个状态（比如 denorm 需要 norm 的 means/stdev），"
            "在你的 mappings 中写 consumes: [\"<状态名>\"]。\n"
            "3) 如果发现前序组件的代码中没有 self.xxx = ... 保存它声明的 provides 状态，"
            "这会在后续装配时出错，但你的任务是生成你自己的正确代码，不要帮前序组件修复代码。"
        )

    def _generate_component(self, spec, extra: str = "", prev_context: str = "",
                            is_last: bool = False,
                            prev_mappings: list[ForwardMapping] | None = None,
                            with_mappings: bool = True
                            ) -> tuple[str, dict, list[ForwardMapping]]:
        """生成组件代码 + weight_map + 本组件相关的 ForwardMapping 段。

        prev_context: 前面已生成组件的代码概要和输出契约
        is_last: 是否为最后一个组件（如是，需保证链完整性）
        prev_mappings: 目前已累积的所有 ForwardMapping 段
        with_mappings: 是否要求输出 mappings（修复轮为 False）
        返回 (code, weight_map, mappings)
        """
        last = None
        for attempt in range(self.parse_retries + 1):
            try:
                print(f"  [生成组件] {spec.name} ...", flush=True)
                temp = None if attempt == 0 else min(0.6, 0.3 * attempt)
                user_prompt = self._impl_user(spec, is_last=is_last,
                                              prev_mappings=prev_mappings,
                                              require_mappings=with_mappings)
                if prev_context:
                    user_prompt += "\n\n" + prev_context
                text = self.llm.complete(self._impl_system(), user_prompt + extra,
                                         temperature=temp)
                obj = extract_json(text)
                code = obj.get("code", "")
                if not code:
                    raise ValueError("回复中没有 code 字段")
                mappings: list[ForwardMapping] = []
                if with_mappings:
                    raw_mappings = obj.get("mappings", [])
                    if not raw_mappings:
                        raise ValueError("回复中没有 mappings 字段（至少包含本组件的 segment）")
                    mappings = _parse_forward_mappings(raw_mappings)
                return code, (obj.get("weight_map") or {}), mappings
            except Exception as e:  # noqa: BLE001
                last = e
                self._log("component.generate_error", component=spec.name,
                          attempt=attempt + 1, error=f"{type(e).__name__}: {e}")
        raise RuntimeError(f"组件 {spec.name} 代码生成失败: {last}")

    def _write_component(self, name: str, code: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        return path

    def _save_version(self, spec, code: str, weight_map: dict, reason: str,
                      extra: dict = None) -> int:
        """把这一版代码存进 run 目录（v1 = 首版，v2 = 第 1 次修复）。"""
        if self.recorder is None:
            return 0
        model_key = self.record_ctx.get("model_key") or self.model_name
        ver = self.recorder.next_version(model_key, spec.name)
        self.recorder.save_code(
            model_key, spec.name, ver, code,
            meta={"component": spec.name, "slot": spec.slot, "contract": spec.contract,
                  "reason": reason, "weight_map": weight_map, **(extra or {})})
        self._log("component.version", component=spec.name, version=ver, reason=reason,
                  chars=len(code))
        return ver

    @staticmethod
    def _load_component(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(f"_gen_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, name)

    def _make_candidate(self, spec, prev_context: str = "",
                        is_last: bool = False,
                        prev_mappings: list[ForwardMapping] | None = None
                        ) -> tuple[Candidate, object, list[ForwardMapping]]:
        """生成一个组件的代码 + 前置 glue mappings → 写入文件 → importlib 加载。

        prev_context: 前面已生成组件的代码概要和输出契约，用于递进式生成。
        is_last: 是否为最后一个组件
        prev_mappings: 目前已累积的 ForwardMapping 段
        返回 (cand, comp_cls, mappings) — mappings 包含本组件相关的 ForwardMapping 段。
        """
        code, weight_map, mappings = self._generate_component(
            spec, prev_context=prev_context, is_last=is_last, prev_mappings=prev_mappings)
        path = self._write_component(spec.name, code)
        self._save_version(spec, code, weight_map, reason="首次生成")
        comp_cls = None
        try:
            comp_cls = self._load_component(path, spec.name)  # 只取类；实例化在阶段三装配时做
        except Exception as e:  # noqa: BLE001
            comp_cls = None
            self._log("component.load_error", component=spec.name,
                      error=f"{type(e).__name__}: {e}")
        cand = Candidate(
            spec=spec,
            module_path=str(path),
            registry_name=spec.name,
            params=0,  # 参数统计需实例化，留到阶段三
            weight_map=weight_map,
        )
        return cand, comp_cls, mappings

    def _effective_workers(self, n_items: int) -> int:
        """实际并发度：串行配置、单组件、离线 MockClient（回复顺序绑定调用顺序）都退回 1。"""
        if self.max_workers <= 1 or n_items <= 1 or isinstance(self.llm, MockClient) \
                or getattr(self.llm, "is_mock", False):
            return 1
        return min(self.max_workers, n_items)

    def _cross_check_component(self, cand: Candidate,
                               mappings: list[ForwardMapping]) -> list[str]:
        """确定性交叉核对：装配表(FWM) ↔ 组件代码 ↔ weight_map 三者的自洽性。

        LLM 在同一次回复里分别生成 code / weight_map / mappings，字段之间可能自相矛盾
        （典型如 NLinear：FWM 写 provides:["seq_last"]，代码却只用了局部变量）。
        这里逐项客观核对，返回矛盾列表（空 = 一致），由 implement() 当场喂回修复：

        1) provides ↔ 代码 self.xxx = 赋值：声明提供的状态必须真的存到实例上
        2) consumes ↔ 代码 self.xxx 读取：声明消费的状态必须真的从实例读取（或 __init__ 占位）
        3) weight_map ↔ 代码注册合法性：register_buffer/parameter 的名字参数不含 '.'
           （PyTorch 禁止），且 weight_map 的内部 key 非空
        注：contract 以组件代码实际行为为准，不与提案逐字比对（组件可能内部吸收 permute）。
        """
        import re
        issues = []
        try:
            code = Path(cand.module_path).read_text(encoding="utf-8")
        except Exception:
            return issues
        comp = cand.spec.name
        comp_segs = [m for m in mappings if m.component == comp]

        # 1) provides ↔ 代码里必须有 self.<state> = 赋值
        provided_states = set()
        for seg in comp_segs:
            provided_states.update(seg.provides)
        for state in sorted(provided_states):
            if not re.search(rf"self\.{re.escape(state)}\s*=", code):
                issues.append(
                    f"组件 {comp} 的 FWM 声明了 provides:[\"{state}\"]，"
                    f"但代码中没有 self.{state} = 的赋值。"
                    f"请在 forward 中保存 self.{state} = ...，确保后续组件可通过 consumes 获取。")

        # 2) consumes ↔ 代码里应读取 self.<state>（含 __init__ 占位 self.<state> = None）
        consumed_states = set()
        for seg in comp_segs:
            consumed_states.update(seg.consumes)
        for state in sorted(consumed_states):
            # 装配器注入的状态在 __init__ 里通常 self.X = None 占位，forward 里 self.X 读取
            if not re.search(rf"self\.{re.escape(state)}\b", code):
                issues.append(
                    f"组件 {comp} 的 FWM 声明了 consumes:[\"{state}\"]，"
                    f"但代码中既没有 self.{state} 的读取、也没有 __init__ 占位 self.{state} = None。"
                    f"若确实需要该状态，请在 __init__ 中占位 self.{state} = None 并在 forward 读取；"
                    f"若不需要，请从 consumes 中删除 '{state}'。")

        # 3) weight_map ↔ 代码注册合法性（尤其禁止含 '.' 的 register_buffer/parameter 名字）
        wmap = cand.weight_map or {}
        if wmap:
            reg_names = re.findall(
                r"register_(?:buffer|parameter)\(\s*['\"]([^'\"]+)['\"]", code)
            dotted = [n for n in reg_names if "." in n]
            for n in dotted:
                issues.append(
                    f"组件 {comp} 用 register_buffer/parameter 注册了含 '.' 的名字 '{n}'，"
                    f"PyTorch 禁止此用法。请用不含点的合法名字注册，"
                    f"并通过 weight_map 把原模型带点 key 映射到该内部名。")
            # dst 为空是明确错误（无法映射到任何内部 key）
            for src, dst in wmap.items():
                if not isinstance(dst, str) or not dst.strip():
                    issues.append(f"组件 {comp} 的 weight_map 条目 '{src}' 的内部 key 为空。")

        if issues:
            self._log("component.cross_check", component=comp, issues=issues)
        return issues

    # ------------------------------------------------ A 装配链前缀形状流自检
    def _flow_x(self):
        """按形状门符号造一份固定的 (B,L,C) 随机输入（独立 RNG，避免并行串扰）。"""
        import torch
        sym = self.shape_probe.symbols if self.shape_probe else {}
        B = int(sym.get("B", 4)); L = int(sym.get("L", 96)); C = int(sym.get("C", 7))
        g = torch.Generator().manual_seed(1)
        return torch.randn(B, L, C, generator=g)

    def _resolve_contract_shapes(self, contract: str):
        """把 contract 的输入/输出符号形状解析成具体整数元组（用形状门符号）。"""
        ins, outs = _dag_contract_shapes(contract)
        resolve = (lambda dims: self.shape_probe.resolve(dims)) if self.shape_probe \
            else (lambda dims: dims)
        return ([resolve(s) for s in (ins or [])],
                [resolve(s) for s in (outs or [])])

    def _apply_glue_ops_flow(self, ops, args, state):
        """在真实张量上顺序执行 glue 操作（形状语义与装配器一致，供前缀自检）。"""
        sym = self.shape_probe.symbols if self.shape_probe else {}
        cur = args[0]
        for op in ops or []:
            kind = op.get("op")
            extra = args[1] if len(args) > 1 else None
            if kind in ("cat", "stack", "add", "mul"):
                cur = _concrete_apply_op(kind, op, cur, sym, "glue", extra_input=extra)
            elif kind in ("add_by_state", "mul_by_state"):
                key = op.get("state")
                if key not in state:
                    raise RuntimeError(f"glue 操作 {kind} 需要状态 '{key}'，但无人提供")
                cur = _concrete_apply_op(kind, op, cur, sym, "glue")
            else:
                cur = _concrete_apply_op(kind, op, cur, sym, "glue")
        return cur

    def _run_prefix_flow(self, mappings, classes):
        """用已累积的 FWM 前缀 + 真实组件实例 + glue，在一份 x 上真跑一遍。

        逐段记录「真实喂入形状 / 真实输出形状」与「contract 声明形状」的比对。
        基准是 contract 声明（按用户要求先按 contract 补充校验），不挂钩原模型、不做数值比对。
        能抓到逐组件孤立形状门查不出的衔接错（glue 的 permute 与组件内部 permute 叠加等），
        且发生在 implement() 的修复闭环内，错误可当场喂回 LLM。
        返回 (by_component: dict[组件名, 诊断], issues: list[str])。
        """
        import inspect
        if not mappings or not classes or self.shape_probe is None:
            return {}, []
        cfg = self.shape_probe.make_config()
        instances = {}
        for name, cls in classes.items():
            if cls is None:
                continue
            try:
                inst = cls(cfg)
                inst.eval()
                instances[name] = inst
            except Exception:  # noqa: BLE001
                pass
        x = self._flow_x()
        pool = {"x": x}
        last_out = x
        state: dict = {}
        by_component: dict[str, dict] = {}
        issues: list[str] = []
        failed_segments: set[str] = set()

        class _UpstreamBlocked(Exception):
            """上游段执行失败导致本段拿不到张量：属级联噪音，不单独报问题。"""
            pass

        def get_input(ref):
            if ref == "output":
                if last_out is None:
                    raise _UpstreamBlocked("上游段未产出张量")
                return last_out
            if ref == "x":
                return pool["x"]
            if ref.startswith("state."):
                k = ref[len("state."):]
                if k not in state:
                    raise _UpstreamBlocked(f"段引用状态 '{k}'，但无人提供")
                return state[k]
            base = ref.partition("#")[0]
            if base in failed_segments:
                raise _UpstreamBlocked(f"上游段 '{base}' 执行失败")
            if "#" in ref:
                if base not in pool:
                    raise RuntimeError(f"未知输入 '{ref}'（可用: {sorted(pool)}）")
                val = pool[base]
                if not isinstance(val, tuple):
                    raise RuntimeError(f"段 '{base}' 输出不是 tuple，无法取 '{ref}'")
                return val[int(idx)] if (idx := ref.partition("#")[2]) else val[0]
            if ref in pool:
                return pool[ref]
            raise RuntimeError(f"未知输入 '{ref}'（可用: {sorted(pool)}）")

        for m in mappings:
            decl_in, decl_out = self._resolve_contract_shapes(m.contract)
            want_in = decl_in[0] if decl_in else None
            want_out = decl_out[0] if decl_out else None
            real_in, real_out, main, err = None, None, None, None
            try:
                args = [get_input(ref) for ref in (m.inputs or ["output"])]
                real_in = tuple(args[0].shape) if args and hasattr(args[0], "shape") else None
                if m.component:
                    inst = instances.get(m.component)
                    if inst is None:
                        raise RuntimeError(f"组件 {m.component} 无法实例化")
                    for k in m.consumes:
                        if k in state:
                            setattr(inst, k, state[k])
                    sig = inspect.signature(inst.forward)
                    n_pos = sum(1 for p in sig.parameters.values()
                                if p.name != "self" and p.kind in (
                                    inspect.Parameter.POSITIONAL_ONLY,
                                    inspect.Parameter.POSITIONAL_OR_KEYWORD))
                    if len(args) == n_pos:
                        out = inst(*args)
                    elif len(args) > 1 and n_pos == 1:
                        out = inst(tuple(args))
                    else:
                        out = inst(*args) if len(args) != 1 else inst(args[0])
                    main = out[0] if isinstance(out, tuple) else out
                    for k in m.provides:
                        if hasattr(inst, k):
                            state[k] = getattr(inst, k)
                    pool[m.segment] = out
                else:
                    main = self._apply_glue_ops_flow(m.op, args, state)
                    pool[m.segment] = main
                real_out = tuple(main.shape) if hasattr(main, "shape") else None
            except _UpstreamBlocked:
                # 上游段已失败，本段拿不到张量是级联结果，不重复报问题也不喂回修复
                failed_segments.add(m.segment)
                err = "上游段执行失败，本段跳过"
                seg_issues = []
            except Exception as e:  # noqa: BLE001
                failed_segments.add(m.segment)
                err = f"{type(e).__name__}: {e}"
                seg_issues = [f"段 {m.segment} 装配前缀前向执行失败：{err}"]
            else:
                seg_issues = []
                if want_in and real_in and want_in != real_in:
                    seg_issues.append(
                        f"段 {m.segment}（{m.component or 'glue'}）衔接断裂："
                        f"contract 声明输入 {want_in}，但上游真实喂入 {real_in}。"
                        f"请检查上游段/glue 的维序与组件内部 permute 是否重复叠加。")
                if want_out and real_out and want_out != real_out:
                    seg_issues.append(
                        f"段 {m.segment}（{m.component or 'glue'}）输出不符："
                        f"contract 声明输出 {want_out}，但真实输出 {real_out}。")
            issues.extend(seg_issues)
            diag = {
                "segment": m.segment, "slot": m.slot, "component": m.component,
                "declared_in": want_in, "declared_out": want_out,
                "real_in": real_in, "real_out": real_out,
                "error": err, "issues": seg_issues,
            }
            self._flow_diagnostics[m.segment] = diag
            if m.component:
                prev = by_component.get(m.component)
                if prev is None:
                    by_component[m.component] = dict(diag)
                else:
                    prev["issues"] = prev["issues"] + seg_issues
            if err is None and main is not None:
                last_out = main
        return by_component, issues

    def _check_prefix_flow(self, spec, classes, position: int, total: int) -> list[str]:
        """A：每定型一个组件，用当前已累积 FWM 前缀做装配感知的逐层衔接 + 语义自检。

        返回与本组件相关的衔接/语义问题（供 implement() 当场喂回修复闭环）。
        上游段的问题不由本组件背锅，只返回本组件自身段的问题。
        """
        by_comp, issues = self._run_prefix_flow(self.forward_mappings, classes)
        self._flow_by_component.update(by_comp)
        self._component_positions[spec.name] = (position, total)
        if issues:
            self._log("component.prefix_flow", component=spec.name, issues=issues)
            print(f"    ⚠ 装配前缀形状流自检发现问题: {issues[:3]}", flush=True)
        return by_comp.get(spec.name, {}).get("issues", [])

    # ------------------------------------------------ B 结构化修复反馈
    def _feedback_block(self, spec) -> str:
        """B：修复反馈补结构化语义，而非一句底层报错。

        1) 期望输入/输出形状（来自 contract）；2) 上游真实喂入形状（来自 A 的前缀自检）；
        3) 数值比对 max|Δ| 与首次偏离段（暂未启用，留占位）；4) 该组件在链中的槽位/位置。
        """
        pos, total = self._component_positions.get(spec.name, (0, 0))
        ins, outs = _dag_contract_shapes(spec.contract)
        want_in = ins[0] if ins else None
        want_out = outs[0] if outs else None
        diag = self._flow_by_component.get(spec.name, {})
        real_in = diag.get("real_in")
        real_out = diag.get("real_out")
        lines = [
            "装配上下文（供定位问题，按此对齐）：",
            f"- 位置：本组件是第 {pos}/{total} 个，槽位 {spec.slot}，名称 {spec.name}。",
            f"- 期望形状（contract 声明）：输入 {want_in}，输出 {want_out}。"
            f"上游段喂进来的张量必须与此输入形状一致，本组件输出必须与此输出形状一致。",
            f"- 装配链中上游真实喂入形状：{real_in if real_in else '（暂未取得，先对齐 contract 输入）'}；"
            f"本组件真实输出形状：{real_out if real_out else '（暂未取得）'}。",
            "- 数值比对：原模型逐段数值校验暂未启用（后续补充）；当前按 contract 声明做逐层衔接与语义校验。",
        ]
        return "\n".join(lines)

    def implement(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        """Agentimp：按 forward 顺序逐个递进生成组件。

        与之前版本的关键区别：
        - 不再并发/独立生成组件
        - 按 proposal.components 的顺序逐个生成
        - 生成第 N 个组件时，前 N-1 个组件的代码和输出契约作为上下文传入提示词
        - 修复轮同样带前序上下文
        """
        self._workspace = workspace
        specs = list(proposal.components)
        cands: list[Candidate] = []
        classes: list[tuple[str, object]] = []

        for i, spec in enumerate(specs):
            print(f"\n  [递进生成 {i+1}/{len(specs)}] {spec.name} ...", flush=True)
            # 构造前序组件的上下文（第 0 个组件没有前序上下文）
            prev_fwm = self.forward_mappings if self.forward_mappings else None
            prev_context = self._build_prev_context(cands, prev_mappings=prev_fwm) if cands else ""
            is_last = (i == len(specs) - 1)
            # 生成组件代码 + ForwardMapping 段 → 写入文件 → importlib 加载
            cand, comp_cls, mappings = self._make_candidate(
                spec, prev_context=prev_context,
                is_last=is_last,
                prev_mappings=prev_fwm)
            cands.append(cand)
            classes.append((spec.name, comp_cls))
            # 累积本组件产生的 ForwardMapping 段
            # 注意：组件段的 contract 以组件代码的实际行为为准（LLM 可能在组件内部吸收了
            # 末尾 permute 等变换），不要强行对齐阶段一提案声明，否则会多补 glue 段导致形状错乱。
            for m in mappings:
                if not any(existing.segment == m.segment for existing in self.forward_mappings):
                    self.forward_mappings.append(m)
            # 确定性交叉核对 + A 装配前缀形状流自检：装配表 ↔ 代码 ↔ weight_map 自洽性，
            # 以及「上游真实喂入张量 vs 本段 contract 声明输入」的逐层衔接，发现矛盾当场修复
            classes_dict = dict(classes)
            max_cross_repairs = 2
            for cross_attempt in range(max_cross_repairs):
                cross_issues = self._cross_check_component(cand, mappings)
                flow_issues = self._check_prefix_flow(
                    spec, classes_dict, i + 1, len(specs))
                all_issues = list(dict.fromkeys(cross_issues + flow_issues))
                if not all_issues:
                    break
                print(f"    ⚠ 交叉核对/装配前缀自检不一致（尝试修复 {cross_attempt+1}/{max_cross_repairs}）: "
                      f"{all_issues[:3]}", flush=True)
                code_old = Path(cand.module_path).read_text(encoding="utf-8")
                extra = (
                    f"\n\n你上一次生成的代码是：\n```python\n{code_old}\n```\n"
                    f"装配表(FWM)与代码/权重映射/上游真实张量存在以下矛盾，"
                    f"请针对性修复后重新输出完整代码 JSON：\n"
                    + "\n".join(f"- {p}" for p in all_issues)
                    + "\n\n" + self._feedback_block(spec)
                )
                # 重新调 LLM 只修代码（不输出 mappings）
                try:
                    new_code, new_wm, _ = self._generate_component(
                        spec, extra=extra, prev_context=prev_context,
                        with_mappings=False)
                    path_new = self._write_component(spec.name, new_code)
                    self._save_version(spec, new_code, new_wm, reason="交叉核对/前缀自检修复",
                                       extra={"issues": all_issues})
                    cand.module_path = str(path_new)
                    cand.weight_map = new_wm
                    try:
                        comp_cls = self._load_component(path_new, spec.name)
                        classes[-1] = (spec.name, comp_cls)
                        classes_dict[spec.name] = comp_cls
                    except Exception:
                        pass
                except Exception as e:
                    self._log("component.cross_repair_error", component=spec.name,
                              error=f"{type(e).__name__}: {e}")
                    break
            # 增量检查新累积的 ForwardMapping（主要是 glue 形状推演）
            if self.forward_mappings:
                inc_checks = self.check_forward_mappings(proposal)
                inc_passed = all(c.passed for c in inc_checks)
                if not inc_passed:
                    failed = [c.detail for c in inc_checks if not c.passed]
                    self._log("fwm.incremental_check", component=spec.name,
                              passed=False, failed=failed)
                    print(f"    ⚠ 增量 FWM 检查发现问题: {failed[:3]}", flush=True)
            print(f"    → 累积 {len(self.forward_mappings)} 个 ForwardMapping 段", flush=True)

        for name, comp_cls in classes:
            workspace[name] = comp_cls
        return cands

    def check_forward_mappings(self, proposal: Proposal) -> list[ContractCheck]:
        """确定性兜底检查：LLM 生成的 forwardMappings 必须满足以下客观约束。"""
        mappings = self.forward_mappings
        if not mappings:
            return [ContractCheck("fwm_empty", False, "forwardMappings 为空")]
        valid_slots = {s.name for s in SLOTS} | {"glue"}
        comp_names = {c.name for c in proposal.components}
        checks = []

        bad_slots = [m.segment for m in mappings if m.slot not in valid_slots]
        checks.append(ContractCheck("fwm_slot", not bad_slots,
                                    f"非法槽位: {bad_slots}" if bad_slots else "全部槽位合法"))

        bad_comp = [m.segment for m in mappings
                    if m.component is not None and m.component not in comp_names]
        checks.append(ContractCheck("fwm_component", not bad_comp,
                                    f"组件不在提案中: {bad_comp}" if bad_comp else "组件引用全部在提案内"))

        bad_glue = [m.segment for m in mappings if m.slot == "glue" and m.component is not None]
        checks.append(ContractCheck("fwm_glue", not bad_glue,
                                    f"glue 段不应有组件: {bad_glue}" if bad_glue else "glue 段无组件"))

        # 允许的 glue 算子集合（扩展集：纯形状变换 + 简单代数运算）
        # 注意：涉及语义的算子（GELU、归一化、加法加权等）仍禁止放进 glue，
        # 但简单的 add/mul 和形状/索引操作是 glue 的合理范围。
        _ALLOWED_GLUE_OPS = frozenset({
            "permute", "transpose", "reshape", "unsqueeze", "squeeze",
            "expand", "contiguous", "view", "flatten", "unflatten",
            "select", "indexing", "repeat", "chunk", "split", "cat", "stack",
            "add", "mul", "add_by_state", "mul_by_state",
        })
        # 对需要特定参数的操作做参数完整性检查
        _OP_PARAM_CHECKS = {
            "permute":  ("dims",),
            "transpose": ("dim0", "dim1"),
            "reshape":  ("shape",),
            "view":     ("shape",),
            "expand":   ("shape",),
            "unflatten": ("dim", "shape"),
            "unsqueeze": ("dim",),
            "select":   ("dim", "index"),
            "chunk":    ("chunks",),
            "split":    ("split_size",),
            "cat":      ("dim",),
        }
        bad_op = []
        for m in mappings:
            if m.slot != "glue":
                continue
            for op in m.op or []:
                if not isinstance(op, dict):
                    bad_op.append(f"{m.segment}: op 不是对象（{type(op).__name__}）")
                    continue
                kind = op.get("op") if isinstance(op, dict) else None
                if kind not in _ALLOWED_GLUE_OPS:
                    bad_op.append(f"{m.segment}: 不允许的 glue 操作 '{kind}'（"
                                  f"只允许: {sorted(_ALLOWED_GLUE_OPS)}）")
                elif kind in _OP_PARAM_CHECKS:
                    for param in _OP_PARAM_CHECKS[kind]:
                        if param not in op:
                            bad_op.append(f"{m.segment}: {kind} 缺必要参数 '{param}'")
        checks.append(ContractCheck(
            "fwm_glue_op", not bad_op,
            f"glue 操作不合法: {bad_op[:5]}"
            if bad_op else "glue 操作全部合法"))

        # glue 的形状语义：按 op 逐步推演，最终形状必须等于声明的输出形状。
        # 关键是挡住「用 reshape 冒充转置」——(B,L,C) reshape 成 (B,C,L) 元素个数对得上、
        # 段间接得上，静态上完全自洽，但数据被打乱，端到端才炸（max|Δ| 不为 0）。
        # 符号推演遇到数字维 / -1 会跳过 → 改用「造真张量执行」做量化推演。
        shape_bad = []
        glue_symbols = self.shape_probe.symbols if self.shape_probe else None
        for m in mappings:
            if m.slot != "glue":
                continue
            issue = _glue_shape_issue(m, symbols=glue_symbols)
            if issue:
                shape_bad.append(issue)
        checks.append(ContractCheck(
            "fwm_glue_shape", not shape_bad,
            f"glue 的 op 推不出声明的形状: {shape_bad[:3]}" if shape_bad
            else "glue 的 op 与声明形状一致"))

        mapped = {m.component for m in mappings if m.component}
        missing = sorted(comp_names - mapped)
        checks.append(ContractCheck("fwm_coverage", not missing,
                                    f"组件未被映射: {missing}" if missing else "全部组件已映射"))

        # DAG 边合法性：inputs 引用的段名必须存在、且拓扑序上先于当前段（否则运行时取不到张量）
        # 特殊来源 "output"（上一段输出）、"x"（原始输入）、"state.<k>"（状态总线）总是合法。
        seg_names = [m.segment for m in mappings]
        seen: set[str] = set()
        bad_edges = []
        for i, m in enumerate(mappings):
            for ref in (m.inputs or ["output"]):
                if ref in ("output", "x") or ref.startswith("state."):
                    continue
                base = ref.partition("#")[0]  # 支持 "decomp#0" 取 tuple 分路
                if base not in seen:
                    bad_edges.append(
                        f"{m.segment}: inputs 引用 '{ref}'，但该段不存在或出现在它之后"
                        f"（DAG 要求被引用的段先出现）")
            seen.add(m.segment)
        checks.append(ContractCheck("fwm_dag_edges", not bad_edges,
                                    f"DAG 输入边非法: {bad_edges[:5]}" if bad_edges
                                    else "DAG 输入边全部指向已就绪的上游段"))

        # 形状衔接（DAG 版）：对每个段，其每条输入边「来源张量的输出形状」必须等于
        # 「本段 contract 的输入形状」。线性链下 inputs 全是 ["output"]，退化为
        # 「上一段输出 == 本段输入」，与旧检查完全等价；并行分支下按 inputs 逐边核对。
        # 维护 pool_shape：段名 → 该段输出形状；last_out_shape：顺序上前一段的输出形状。
        in_shape = {}
        out_shape = {}
        for m in mappings:
            ins, outs = _dag_contract_shapes(m.contract)
            in_shape[m.segment] = ins[0] if ins else None
            out_shape[m.segment] = outs[0] if outs else None
        breaks = []
        pool_shape: dict[str, object] = {"x": ("B", "L", "C")}
        last_out_shape = None
        for i, m in enumerate(mappings):
            want_in = in_shape[m.segment]
            for ref in (m.inputs or ["output"]):
                if ref == "output":
                    src_name = mappings[i - 1].segment if i > 0 else None
                    src_shape = last_out_shape
                elif ref.startswith("state."):
                    continue  # 状态总线不参与张量形状衔接
                else:
                    src_name = ref
                    src_shape = pool_shape.get(ref.partition("#")[0])
                if want_in and src_shape and src_shape != want_in:
                    tag = src_name or "<输入>"
                    breaks.append(f"{tag}({src_shape}) -> {m.segment}[{ref}]({want_in})")
            out_i = out_shape[m.segment]
            if out_i:
                pool_shape[m.segment] = out_i
                last_out_shape = out_i
        checks.append(ContractCheck("fwm_contract_chain", not breaks,
                                    f"形状衔接断裂（每条输入边的来源输出形状必须等于本段输入形状；"
                                    f"多余的 glue 要删掉，缺的 glue 要补上）: {breaks[:5]}"
                                    if breaks else "所有 DAG 输入边形状衔接"))

        # 首末边界：整条装配链必须吃进 (B,L,C)、吐出 (B,H,C)。
        # 只查相邻段衔接查不出「末尾多插一个 permute」这类错——链本身是自洽的，
        # 只是最终布局和原模型不同（(B,C,H) 而不是 (B,H,C)），端到端才炸。
        # DAG 下第一段可显式 inputs=["x"]，末段取最后一条输出边的形状。
        bad_edge = []
        first_ins, _ = _dag_contract_shapes(mappings[0].contract)
        _, last_outs = _dag_contract_shapes(mappings[-1].contract)
        first_in = first_ins[0] if first_ins else None
        last_out = last_outs[0] if last_outs else None
        if first_in and first_in != ("B", "L", "C"):
            bad_edge.append(f"装配链输入是 {first_in}，必须是 ('B','L','C')")
        if last_out and last_out != ("B", "H", "C"):
            bad_edge.append(f"装配链输出是 {last_out}，必须是 ('B','H','C')")
        checks.append(ContractCheck("fwm_boundary", not bad_edge,
                                    "；".join(bad_edge) if bad_edge
                                    else "装配链首末形状为 (B,L,C) -> (B,H,C)"))

        # 跨段状态闭包：consumes 必须被更早的段 provides；glue 段不参与状态交接。
        provided, bad_state = set(), []
        for m in mappings:
            if m.slot == "glue" and (m.provides or m.consumes):
                bad_state.append(f"{m.segment}: glue 段不应声明 provides/consumes")
            for k in m.consumes:
                if k not in provided:
                    bad_state.append(f"{m.segment}: 需要状态 '{k}'，但没有更早的段提供")
            provided.update(m.provides)
        checks.append(ContractCheck("fwm_state", not bad_state,
                                    f"跨段状态不闭合: {bad_state[:5]}" if bad_state
                                    else "跨段状态闭合"))

        # 状态声明完整性：形状门可能误报「组件需要外部状态」，因为 probe 看到 forward
        # 读了 __init__ 置 None 的属性（如 self.means），但组件可能自己计算该属性
        # （如 InstanceNorm: self.means = x.mean(...)）。probe 无法区分「自己算的」
        # 和「真的需要外部喂入的」，因此本检查改为 advisory（通过+记录），不作为阻塞条件。
        # 真正的状态传递完整性由装配器运行时保证——缺状态时装配 forward 会炸出清晰错误。
        undeclared = []
        for m in mappings:
            need = self._probe_state.get(m.component or "", [])
            missing = [k for k in need if k not in m.consumes]
            if missing:
                undeclared.append(f"{m.segment}({m.component}) 缺 consumes {missing}")
        checks.append(ContractCheck(
            "fwm_state_declared", True,  # advisory: 不阻塞
            f"⚠ 组件探测到可能的外部状态依赖但分段表没声明 consumes: {undeclared[:5]}"
            if undeclared
            else (f"{len(self._probe_state)} 个需要外部状态的组件都已声明 consumes"
                  if self._probe_state else "无组件需要外部状态")))

        # inputs 合法性检查：非 glue 段必须有合法的 inputs
        bad_inputs = []
        for m in mappings:
            if m.slot == "glue":
                continue
            if not m.inputs:
                bad_inputs.append(f"{m.segment}({m.component}): inputs 为空")
                continue
            for inp in m.inputs:
                if inp == "output":
                    continue  # output = 取上一段输出，总是合法
                if inp.startswith("state."):
                    continue  # state.X = 从跨段状态总线取
                # 否则 inp 应该是原始模型输入（先验已知的合法输入名）
                # 运行时才知道具体有哪些原始输入，这里只检查字段类型
                if not isinstance(inp, str) or not inp.strip():
                    bad_inputs.append(f"{m.segment}({m.component}): 非法 inputs 条目 '{inp}'")
        checks.append(ContractCheck(
            "fwm_inputs", not bad_inputs,
            f"inputs 不合法: {bad_inputs[:5]}" if bad_inputs
            else f"{len(mappings)} 段 inputs 声明合法"))

        return checks

    def _reconcile_provides(self, proposal: Proposal) -> None:
        """最终 FWM ↔ 已定型组件代码的 provides 一致性兜底修复。

        无论 FWM 来自递进累积还是 fallback 重生成，只要某组件段声明 provides 状态，
        其代码就必须有 self.<state> = 赋值（装配器运行时按此取值）。
        典型场景：NLinear 的 fallback FWM 写了 provides:["seq_last"]，但 subtract_last
        代码里 seq_last 只是局部变量。发现后当场喂回 LLM 修代码，并同步更新 workspace 类。
        """
        import re
        comp_specs = {c.name: c for c in proposal.components}
        for m in self.forward_mappings:
            if not m.component or not m.provides:
                continue
            spec = comp_specs.get(m.component)
            if spec is None:
                continue
            path = self.output_dir / f"{m.component}.py"
            if not path.exists():
                continue
            for attempt in range(2):
                try:
                    code = path.read_text(encoding="utf-8")
                except Exception:  # noqa: BLE001
                    break
                missing = [s for s in m.provides
                           if not re.search(rf"self\.{re.escape(s)}\s*=", code)]
                if not missing:
                    break
                issues = [
                    f"组件 {m.component} 的装配表声明 provides:[\"{s}\"]，"
                    f"但代码中没有 self.{s} = 的赋值（当前可能只是局部变量）。"
                    f"请在 forward 中把该值保存到实例属性 self.{s} = ...，"
                    f"确保后续组件可通过 consumes 获取（如 self.seq_last = x[:, -1:, :].detach()）。"
                    for s in missing
                ]
                print(f"    ⚠ 最终 FWM provides 与代码不一致，修复 {m.component}: {missing}",
                      flush=True)
                extra = (
                    f"\n\n你上一次生成的代码是：\n```python\n{code}\n```\n"
                    f"装配表与代码存在以下矛盾，请针对性修复后重新输出完整代码 JSON：\n"
                    + "\n".join(f"- {i}" for i in issues)
                )
                try:
                    new_code, new_wm, _ = self._generate_component(
                        spec, extra=extra, with_mappings=False)
                    new_path = self._write_component(m.component, new_code)
                    self._save_version(spec, new_code, new_wm,
                                       reason="最终FWM provides核对修复",
                                       extra={"provides": missing})
                    if self._workspace is not None:
                        try:
                            self._workspace[m.component] = self._load_component(
                                new_path, m.component)
                        except Exception:  # noqa: BLE001
                            pass
                except Exception as e:  # noqa: BLE001
                    self._log("fwm.reconcile_error", component=m.component,
                              error=f"{type(e).__name__}: {e}")
                    break

        # consumes 侧：消费组件代码里实际读取的属性名必须与 FWM 的 consumes 一致。
        # 典型漂移：FWM consumes=['last']，但消费组件 __init__ 占位 self.seq_last=None、
        # forward 读 self.seq_last，导致装配器注入 self.last 后组件仍读 None。
        # 若代码中存在唯一的 __init__ 状态占位（self.X = None）且与 consumes 名不符，
        # 确定性把该占位名统一为 FWM 声明的 consumes 名。
        for m in self.forward_mappings:
            if not m.component or not m.consumes:
                continue
            spec = comp_specs.get(m.component)
            if spec is None:
                continue
            path = self.output_dir / f"{m.component}.py"
            if not path.exists():
                continue
            try:
                code = path.read_text(encoding="utf-8")
            except Exception:  # noqa: BLE001
                continue
            # 跳过已有正确读取的 consumes
            if all(re.search(rf"self\.{re.escape(s)}\b", code) for s in m.consumes):
                continue
            # 找 __init__ 里的状态占位 self.X = None（排除 configs 等非状态属性）
            placeholders = set(re.findall(r"self\.([A-Za-z_]\w*)\s*=\s*None", code))
            placeholders -= {"configs", "cfg", "model", "device"}
            if len(placeholders) != 1 or len(m.consumes) != 1:
                continue
            old_name = next(iter(placeholders))
            want_name = m.consumes[0]
            if old_name == want_name:
                continue
            new_code = re.sub(rf"\bself\.{re.escape(old_name)}\b",
                              f"self.{want_name}", code)
            print(f"    ↻ 状态名对齐 {m.component}: self.{old_name} → self.{want_name}"
                  f"（对齐 FWM consumes）", flush=True)
            new_path = self._write_component(m.component, new_code)
            self._save_version(spec, new_code, {},
                               reason="consumes状态名对齐",
                               extra={"old_state": old_name, "new_state": want_name})
            if self._workspace is not None:
                try:
                    self._workspace[m.component] = self._load_component(
                        new_path, m.component)
                except Exception:  # noqa: BLE001
                    pass
            self._log("fwm.consumes_state_aligned", component=m.component,
                      old_state=old_name, new_state=want_name)

    def generate_forward_mappings(self, proposal: Proposal) -> list[ForwardMapping]:
        """返回递进式生成过程中累积的 ForwardMapping 列表。

        在递进式生成中，每个组件生成时 LLM 同时输出了该组件段的 ForwardMapping，
        已经包含了 segment 合同、glue 操作、provides/consumes 等信息。
        本方法对累积的 mappings 做确定性检查，如果不通过则尝试用 LLM 修复/补全。
        返回最终的 mappings 列表（与原来外部调用方兼容）。
        """
        # 如果已经通过递进式生成累积了 mappings，直接检查
        if self.forward_mappings:
            checks = self.check_forward_mappings(proposal)
            if all(c.passed for c in checks):
                self._log("fwm.incremental_ok",
                          segments=len(self.forward_mappings))
                self._reconcile_provides(proposal)
                return self.forward_mappings
            self._log("fwm.incremental_checks_failed",
                      segments=len(self.forward_mappings),
                      failed=[c.name for c in checks if not c.passed])
            # 检查不通过时fallback到传统LLM修复
            self._log("fwm.fallback_to_llm_repair")

        # Fallback: 传统的 LLM 生成修复（与之前行为一致）
        failures = None
        last = None
        for attempt in range(self.fwm_retries + 1):
            try:
                temp = None if attempt == 0 else min(0.6, 0.3 * attempt)
                text = self.llm.complete(self._fwm_system(),
                                         self._fwm_user(proposal, failures), temperature=temp)
                raw = extract_json(text)
                if self.recorder is not None:
                    model_key = self.record_ctx.get("model_key") or self.model_name
                    self.recorder.save_json(f"{model_key}/fwm/attempt_{attempt + 1}.json",
                                            {"attempt": attempt + 1, "temperature": temp,
                                             "fed_back": failures, "response": raw})
                self.forward_mappings = _parse_forward_mappings(raw)
                checks = self.check_forward_mappings(proposal)
                self._log("fwm.attempt", attempt=attempt + 1,
                          segments=len(self.forward_mappings),
                          failed=[c.name for c in checks if not c.passed])
                if all(c.passed for c in checks):
                    self._reconcile_provides(proposal)
                    return self.forward_mappings
                failures = [c.detail for c in checks if not c.passed]
            except Exception as e:  # noqa: BLE001
                last = e
                self._log("fwm.error", attempt=attempt + 1, error=f"{type(e).__name__}: {e}")
        raise RuntimeError(f"forwardMappings 生成失败: {last or failures}")

    # ---------------------------------------------------------------- 验证门
    def contract_checks(self, cand: Candidate, workspace: dict) -> None:
        """确定性验证门：填充 cand.checks（组合 ContractCheck 检查结果）。

        run() 循环里据此决定是否进 repair()；LLM 不能绕过这里的检查。
        前三项是「能否加载」，第四项 shape_run 是「按声明形状真的跑一遍」——
        前者对「吃 (B,C,L) 却按 (B,L,C) 解包」完全无感，只有后者能抓到。
        """
        cand.checks = [
            check_syntax(cand.module_path),
            check_import(cand.module_path, cand.registry_name),
            check_registry(workspace, cand.registry_name),
        ]
        if self.shape_probe is not None:
            comp_cls = workspace.get(cand.registry_name)
            res = self.shape_probe.probe(comp_cls, cand.spec.contract, cand.spec.name)
            check = self.shape_probe.to_check(res)
            cand.checks.append(check)
            self._probe_results[cand.registry_name] = res
            if res.state_slots:
                # 形状门跑到一半发现「这组件要别人先喂状态」：把槽位记下来，
                # 分段表必须把它写成 consumes（并有人 provides），否则装配时一定是 None
                self._probe_state[cand.spec.name] = list(res.state_slots)
            self._log("component.checks", component=cand.registry_name,
                      results=[{"name": c.name, "passed": c.passed, "skipped": c.skipped,
                                "detail": c.detail} for c in cand.checks])
        else:
            self._log("component.checks", component=cand.registry_name,
                      results=[{"name": c.name, "passed": c.passed, "detail": c.detail}
                               for c in cand.checks])

    def _failed_concerns(self, cand: Candidate) -> list[str]:
        """把确定性检查的失败详情转成「修复问题」。

        原先 repair() 只拿到 LLM 语义评审的问题，确定性检查失败（语法/导入/形状门）
        虽然会触发修复，却不告诉模型错在哪，等于让它盲改。这里补上。
        """
        out = []
        for c in cand.checks:
            if c.passed:
                continue
            msg = f"确定性检查「{c.name}」未通过：{c.detail}"
            # B：形状门失败时补上期望输入/输出形状与真实输出形状，让 LLM 知道对齐什么
            if c.name == "shape_run" and cand.registry_name in self._probe_results:
                res = self._probe_results[cand.registry_name]
                want_in = getattr(res, "input_shape", None)
                want_out = getattr(res, "expected_shape", None)
                got_out = getattr(res, "output_shape", None)
                if want_in or want_out or got_out:
                    msg += (f"（期望输入 {want_in} -> 期望输出 {want_out}；"
                            f"实际输出 {got_out}；请据此调整组件内部线性层/形状变换的维度）")
            out.append(msg)
        return out

    # ------------------------------------------------- 语义评审 + 修复（Eq. 4 闭环）
    def _review_system(self) -> str:
        return (
            "你是模型拆解 Agent 的「代码评审者」(Agentcode_rev)。"
            "检查生成的组件代码是否准确实现了规划描述的机制（plan-code 一致性）。"
            "只输出 JSON：{\"concerns\": [\"<问题1>\", ...]}；无问题时 concerns 为空数组。"
        )

    def _review_user(self, cand: Candidate) -> str:
        code = Path(cand.module_path).read_text(encoding="utf-8")
        parts = [
            f"组件：{cand.spec.name}（槽位 {cand.spec.slot}）",
            f"规划机制：{cand.spec.mechanism}",
            f"张量形状约束：{cand.spec.contract}",
        ]
        if self.use_weight_structure:
            if cand.spec.weight_keys:
                parts.append(f"必须对齐的 state_dict key：\n" +
                             "\n".join(f"- {k}" for k in cand.spec.weight_keys))
            else:
                parts.append(
                    "该组件没有可学习参数（weight_keys 为空列表 []），"
                    "代码中不应添加任何 nn.Parameter、nn.Linear、nn.BatchNorm1d 等可学习模块；"
                    "只需实现 pure computation（加减乘除、permute/reshape 等不含参数的操作）。"
                )
        parts.append(f"生成的代码：\n```python\n{code}\n```")
        parts.append(
            "评审要点：机制是否实现正确、输入/输出形状是否与声明的约束一致"
            + ("、注意 weight_keys=[] 的组件不应有任何参数" if self.use_weight_structure else "")
            + "。"
        )
        return "\n\n".join(parts)

    def code_review(self, cand: Candidate) -> list[str]:
        """Agentcode_rev：LLM 检查 plan-code 一致性，返回问题列表。"""
        for _ in range(self.parse_retries + 1):
            try:
                print(f"  [语义评审] {cand.registry_name} ...", flush=True)
                text = self.llm.complete(self._review_system(), self._review_user(cand))
                concerns = list(extract_json(text).get("concerns", []))
                self._log("component.review", component=cand.registry_name, concerns=concerns)
                return concerns
            except Exception:  # noqa: BLE001
                continue
        return []  # 评审调用失败不阻塞流程（确定性检查仍在校验）

    def repair(self, cand: Candidate, concerns: list[str], workspace: dict,
               prev_context: str = "") -> None:
        """Agent 5（迭代修复）：带问题重新生成代码，覆盖原文件，重新加载。

        prev_context: 前序组件的代码和输出契约（修复时也带上前序上下文，避免修复后反而衔接不上）。
        """
        try:
            old_code = Path(cand.module_path).read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            old_code = ""
        extra = (
            f"\n\n你上一次生成的代码是：\n```python\n{old_code}\n```\n"
            f"评审问题（请针对性修复后重新输出完整代码 JSON）：\n"
            + "\n".join(f"- {c}" for c in concerns)
            + "\n\n" + self._feedback_block(cand.spec)
        )
        self._log("component.repair", component=cand.spec.name, concerns=concerns)
        try:
            code, weight_map, _ = self._generate_component(cand.spec, extra=extra,
                                                           prev_context=prev_context,
                                                           with_mappings=False)
            path = self._write_component(cand.spec.name, code)
            self._save_version(cand.spec, code, weight_map, reason="修复",
                               extra={"triggered_by": concerns})
            cand.module_path = str(path)
            cand.weight_map = weight_map
            workspace[cand.spec.name] = self._load_component(path, cand.spec.name)
        except Exception as e:  # noqa: BLE001
            self._log("component.repair_error", component=cand.spec.name,
                      error=f"{type(e).__name__}: {e}")
            pass  # 修复失败保持原样，交由 run() 上限截断

    # ---------------------------------------------------------------- 主循环
    def _polish(self, cand: Candidate, workspace: dict, prev_context: str = "") -> None:
        """单个候选的确定性检查 → 语义评审 → 带问题修复（≤ rimpl 轮）+ 版本回退。

        prev_context: 前序组件的代码和输出契约（修复轮也带上前序上下文）。
        版本回退：记录最后一个通过确定性检查的版本；若修复轮耗尽后最终版本反而没通过
        （典型如 PatchTST v1 合法却被 v4 的非法 buffer 名覆盖），回退到最后通过的版本，
        避免把已知能实例化/能跑的版本丢掉、停在非法版上导致 instantiate 阶段崩溃。
        """
        def _snapshot_good() -> tuple[str, dict] | None:
            if not cand.all_checks_passed:
                return None
            try:
                return (Path(cand.module_path).read_text(encoding="utf-8"),
                        dict(cand.weight_map))
            except Exception:  # noqa: BLE001
                return None

        self.contract_checks(cand, workspace)
        best = _snapshot_good()
        concerns = self.code_review(cand)
        attempt = 0
        while (not cand.all_checks_passed or concerns) and attempt < self.rimpl:
            attempt += 1
            before = _file_digest(cand.module_path)
            blockers = self._failed_concerns(cand) + list(concerns)
            self.repair(cand, blockers, workspace, prev_context=prev_context)  # 把问题喂回修复（真正闭环）
            self.contract_checks(cand, workspace)
            snap = _snapshot_good()
            if snap is not None:
                best = snap
            concerns = self.code_review(cand)
            # 修一轮代码没变（模型无视了问题）：再修也不会变，白烧一次 50KB 的请求
            if _file_digest(cand.module_path) == before:
                self._log("component.repair_stalled", component=cand.spec.name,
                          attempt=attempt)
                break

        # 版本回退：修复耗尽后最终版本没过确定性检查，但历史上有通过的版本 → 回退
        if not cand.all_checks_passed and best is not None:
            code, wmap = best
            path = self._write_component(cand.spec.name, code)
            cand.module_path = str(path)
            cand.weight_map = wmap
            try:
                workspace[cand.spec.name] = self._load_component(path, cand.spec.name)
            except Exception:  # noqa: BLE001
                pass
            self._save_version(cand.spec, code, wmap, reason="版本回退",
                               extra={"note": "修复轮耗尽，回退到最后一个通过确定性检查的版本"})
            self.contract_checks(cand, workspace)  # 刷新检查为通过状态
            self._log("component.version_rollback", component=cand.spec.name)
            print(f"    ↩ {cand.spec.name} 版本回退到最后一个通过确定性检查的版本", flush=True)

    def run(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        """阶段二主循环：递进式生成 + 逐个检查/评审/修复。

        implement() 已经是递进顺序生成，polish 同样顺序执行并传递前序上下文。
        """
        cands = self.implement(proposal, workspace)
        for i, cand in enumerate(cands):
            prev_fwm = self.forward_mappings
            prev_context = self._build_prev_context(cands[:i], prev_mappings=prev_fwm) if i > 0 else ""
            self._polish(cand, workspace, prev_context=prev_context)
        return cands
