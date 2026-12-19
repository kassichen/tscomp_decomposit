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


def _parse_forward_mappings(obj) -> list[ForwardMapping]:
    items = obj.get("mappings", []) if isinstance(obj, dict) else obj
    out = []
    for m in items:
        if not isinstance(m, dict):
            continue
        out.append(ForwardMapping(
            segment=m.get("segment", ""),
            slot=m.get("slot", "glue"),
            component=m.get("component"),
            contract=m.get("contract", ""),
            op=m.get("op"),
            inputs=m.get("inputs", ["output"]),
            provides=[str(k) for k in (m.get("provides") or [])],
            consumes=[str(k) for k in (m.get("consumes") or [])],
        ))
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


def _glue_shape_issue(m, symbols: dict = None) -> str | None:
    """验证 glue 段的形状正确性：统一用量化推演（真张量执行），无 symbols 时兜底用符号推演。

    量化推演：把契约的符号维解析成具体数字 → 造真张量 → 按 op 执行 → 比对输出形状。
    符号推演（兜底）：无 symbols 或不认识符号时，在标签层面对齐维数做推演。
    """
    src, dst = _parse_contract(m.contract)
    if src is None or dst is None:
        return None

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
    for op in m.op:
        if not isinstance(op, dict):
            return None          # op 不是对象，由 fwm_glue_op 报错
        kind = op.get("op")
        try:
            dims = _symbolic_apply_op(kind, op, dims, m.segment)
        except ValueError as e:
            return str(e)
    if _expand_dims(dims) != _expand_dims(list(dst)):
        return f"{m.segment}: op 推演结果 {tuple(dims)} ≠ 声明输出 {tuple(dst)}"
    return None


# 所有支持 glue 操作的符号推演（不依赖具体数值，只跟踪维度标签变化）
_GLUE_SYMBOLIC_OPS = {
    "permute", "transpose", "reshape", "unsqueeze", "squeeze",
    "expand", "flatten", "unflatten", "view",
    # cat/chunk/split/select/indexing/repeat/stack → 需要数值依赖，降级到量化推演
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
            x = _concrete_apply_op(kind, op, x, symbols, m.segment)
        got = tuple(x.shape)
    except Exception as e:
        return f"{m.segment}: glue 量化推演失败（{type(e).__name__}: {str(e)[:80]}）"

    if got != want_out:
        return (f"{m.segment}: glue 量化推演结果 {got} ≠ 声明输出 {want_out}"
                f"（操作: {[o.get('op', '?') for o in m.op]}）")
    return None


def _concrete_apply_op(kind: str, op: dict, x, symbols: dict, seg_name: str):
    """量化推演：在真实张量上执行一种 glue 操作，返回处理后的张量。

    支持所有 glue 操作。需要符号→数值解析的，查 symbols dict。
    """
    def resolve_shape(shape_spec):
        concrete = []
        for s in shape_spec:
            s = str(s).replace(" ", "")
            if s == "-1" or s == "- 1":
                concrete.append(-1)
            elif s.lstrip("-").isdigit():
                concrete.append(int(s))
            elif s == "B*C":
                concrete.append(int(symbols["B"]) * int(symbols["C"]))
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
        return x.reshape(resolve_shape(op["shape"]))
    elif kind == "view":
        return x.view(resolve_shape(op["shape"]))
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
                 parse_retries: int = 2,
                 fwm_retries: int = 4,
                 prompt_layout: str = "cached",
                 max_workers: int = 1,
                 shape_probe=None,
                 recorder=None,
                 record_ctx: dict = None):
        super().__init__()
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
                '只输出一个 JSON 对象：{"code": "<完整 Python 代码>", '
                '"weight_map": {"<原模型 key>": "<组件内部 key>", ...}}'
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
                "约束：生成的组件代码，其内部参数命名与形状必须与上述 key/shape 一一对齐，"
                "使原模型权重能直接加载；不要增删参数、不要改变形状。"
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

    def _impl_user(self, spec) -> str:
        if self.prompt_layout == "legacy":
            return self._impl_user_legacy(spec)
        return self._fixed_prefix() + "\n\n" + self._task_block(spec)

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
            "  - 一个 glue 段若有多个操作，op 用列表：[{...},{...}]\n"
            "组件段 op 为 null。\n"
            "硬约束（会被确定性检查，不通过要重做）：\n"
            "  1) 组件段的 contract 必须**逐字复制**上面「组件清单」里同名组件的张量形状约束"
            "（输入形状、输出形状都相同，包括箭头左边那一段）；装配器把上一段的输出直接喂给组件，"
            "不会替你补任何 permute/reshape。段与段之间接不上时，用 glue 段调和，"
            "而不是改组件自己的输入/输出形状。\n"
            "  2) 组件段按它们在原模型 forward 中真实出现的先后顺序排列。\n"
            "  3) glue 只在必要时插入：若上一段的输出与下一段的输入已经相同，两段直接相邻，不要插任何 glue。"
            "若不相同，则必须插一个 glue 段，且该 glue 的 (输入,输出) 正好补齐这个缺口"
            "（输入 == 上一段输出，输出 == 下一段输入）。\n"
            "  4) 若某组件在实现中产生了需要后续组件使用的状态（如 norm 的 means/stdev 被 denorm 使用），"
            "在产出段写 provides:[\"means\",\"stdev\"]，在消费段写 consumes:[\"means\",\"stdev\"]（名字与实例属性同名）；"
            "装配器会把产出方实例的同名属性交接给消费方实例。"
            "判定标准：只要某组件 forward 里读了 self.X、而 X 不是它自己在 __init__ 里创建的子模块/参数"
            "（例如「减去窗口最后值」的组件把 last 存起来、「加回最后值」的组件再读它），"
            "就必须在产出段 provides:[\"X\"]、消费段 consumes:[\"X\"]，否则运行时 X 根本没被设置。\n"
            "  5) 每个 consumes 的名字必须由更早的段 provides 过。\n"
            "  6) contract 只能使用标准维度符号：B、C、L、Np、d、H（通道独立折叠可用 B*C），"
            "写成 (B,C,L)->(B*C,L) 这种形式；不要自造符号（如 CD/CI/eh 之类），"
            "否则相邻段的形状对不上，接不起来。\n"
            "  7) 组件的输入形状就是它「吃进什么」：原模型中被该组件吸收的算子，视为已在组件内部实现，"
            "前面不要再补 glue 去变换它。例如 channel_independence 声明 (B,L,C)->(B*C,L)，"
            "说明 permute(0,2,1)+通道折叠已在组件内部完成，前面**不要**再插 permute 段；"
            "此时若原模型的 norm 输出也是 (B,L,C)，两者直接相邻即可。\n"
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
    def _generate_component(self, spec, extra: str = ""):
        """生成组件代码 + 可选的 weight_map（原模型 key → 组件内部 key）。

        weight_map 变为可选：
        - 启用 use_weight_structure 时，要求 LLM 显式给出 weight_map
        - 未启用时，weight_map 可为空（由自动前缀匹配在阶段三兜底）
        """
        last = None
        for attempt in range(self.parse_retries + 1):
            try:
                print(f"  [生成组件] {spec.name} ...", flush=True)
                temp = None if attempt == 0 else min(0.6, 0.3 * attempt)
                text = self.llm.complete(self._impl_system(), self._impl_user(spec) + extra,
                                         temperature=temp)
                obj = extract_json(text)
                code = obj.get("code", "")
                if not code:
                    raise ValueError("回复中没有 code 字段")
                return code, (obj.get("weight_map") or {})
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

    def _make_candidate(self, spec) -> tuple[Candidate, object]:
        """生成一个组件的代码 → 写入文件 → importlib 加载。线程安全：各组件文件与模块名互不相同。"""
        code, weight_map = self._generate_component(spec)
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
        return cand, comp_cls

    def _effective_workers(self, n_items: int) -> int:
        """实际并发度：串行配置、单组件、离线 MockClient（回复顺序绑定调用顺序）都退回 1。"""
        if self.max_workers <= 1 or n_items <= 1 or isinstance(self.llm, MockClient) \
                or getattr(self.llm, "is_mock", False):
            return 1
        return min(self.max_workers, n_items)

    def implement(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        """Agentimp：遍历 Proposal，每个组件生成代码 → 产出 Candidate 列表。

        每个 Candidate：spec 引用对应的 ProposedComponent 声明；
        checks 由 contract_checks() 填充（组合 ContractCheck 检查结果）。

        并发策略（--workers > 1 时）：先单独跑第一个组件，它是「预热请求」——
        固定前缀要靠一次完整的请求才会进入提供方缓存；如果 7 个请求同时发出，
        它们全都 miss，A 的收益会被并发吃干净。预热之后再并发跑剩下的。
        """
        specs = list(proposal.components)
        workers = self._effective_workers(len(specs))
        results: dict[int, tuple[Candidate, object]] = {}

        if workers == 1:
            for i, spec in enumerate(specs):
                results[i] = self._make_candidate(spec)
        else:
            print(f"  [并发] {len(specs)} 个组件，并发度 {workers}（先跑 1 个预热前缀缓存）", flush=True)
            results[0] = self._make_candidate(specs[0])
            errors = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(self._make_candidate, s): i
                        for i, s in enumerate(specs) if i != 0}
                for fut in as_completed(futs):
                    idx = futs[fut]
                    try:
                        results[idx] = fut.result()
                        print(f"  [完成] {specs[idx].name}（{len(results)}/{len(specs)}）", flush=True)
                    except Exception as e:  # noqa: BLE001
                        errors.append((specs[idx].name, e))
            if errors:
                # 与串行一致：任一组件生成失败即整体失败
                raise errors[0][1]

        # 按提案顺序组装（并发完成次序不定，输出必须确定）
        cands, classes = [], []
        for i, spec in enumerate(specs):
            cand, comp_cls = results[i]
            cands.append(cand)
            classes.append((spec.name, comp_cls))
        for name, comp_cls in classes:          # workspace 只在主线程写，避免并发写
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

        # 形状衔接：上一段的输出形状 == 下一段的输入形状
        breaks = []
        for i in range(len(mappings) - 1):
            _, out_i = _parse_contract(mappings[i].contract)
            in_j, _ = _parse_contract(mappings[i + 1].contract)
            if out_i and in_j and out_i != in_j:
                breaks.append(f"{mappings[i].segment}({out_i}) -> {mappings[i + 1].segment}({in_j})")
        checks.append(ContractCheck("fwm_contract_chain", not breaks,
                                    f"形状衔接断裂（上一段的输出形状必须等于下一段的输入形状；"
                                    f"多余的 glue 要删掉，缺的 glue 要补上）: {breaks[:5]}"
                                    if breaks else "相邻段形状全部衔接"))

        # 首末边界：整条装配链必须吃进 (B,L,C)、吐出 (B,H,C)。
        # 只查相邻段衔接查不出「末尾多插一个 permute」这类错——链本身是自洽的，
        # 只是最终布局和原模型不同（(B,C,H) 而不是 (B,H,C)），端到端才炸。
        bad_edge = []
        first_in, _ = _parse_contract(mappings[0].contract)
        _, last_out = _parse_contract(mappings[-1].contract)
        if first_in and first_in != ("B", "L", "C"):
            bad_edge.append(f"装配链输入是 {first_in}，必须是 ('B','L','C')")
        if last_out and last_out != ("B", "H", "C"):
            bad_edge.append(f"装配链输出是 {last_out}，必须是 ('B','H','C')")
        checks.append(ContractCheck("fwm_boundary", not bad_edge,
                                    "；".join(bad_edge) if bad_edge
                                    else "装配链首末形状为 (B,L,C) -> (B,H,C)"))

        # 组件形状与提案一致：组件段声明的输入/输出形状必须与阶段一给的相同。
        # 只查「段间接不接得上」会漏掉一类致命错位——把一个输入形状为 (B,L,C) 的组件
        # 接到已经 permute 成 (B,C,L) 的位置上，形状仍然自洽，语义已经错了。
        #
        # 例外：同一组件在装配分段表里出现多次（一个组件承担多种输入输出形状，例如同一个
        # Normalization 既做 norm 又做 denorm）。它的各段形状必然不同，此时退回「能否解析 + 符号是否标准」
        # 的校验——段间衔接仍逐段生效，语义是否对由阶段三数值验证裁决。
        declared = {c.name: (c.contract or "") for c in proposal.components}
        multi = Counter(m.component for m in mappings if m.component)
        bad_contract = []
        for m in mappings:
            if not m.component or m.component not in declared:
                continue
            if multi[m.component] > 1:
                bad_contract += single_contract_concerns(m.segment, m.contract)
                continue
            want = _parse_contract(declared[m.component])
            got = _parse_contract(m.contract)
            if want[0] is None:          # 提案没写形状约束，无从比对
                continue
            if got[0] is None:
                bad_contract.append(f"{m.segment}({m.component}): 形状约束无法解析")
            elif want != got:
                bad_contract.append(
                    f"{m.segment}({m.component}): 分段表写 {m.contract} ≠ 提案写 {declared[m.component]}")
        checks.append(ContractCheck(
            "fwm_component_contract", not bad_contract,
            f"组件形状与提案不一致: {bad_contract[:5]}" if bad_contract
            else f"{len(declared)} 个组件的形状与提案一致"))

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

        # 状态声明完整性：形状门探测某组件时，它 forward 里读了 __init__ 置 None 的状态槽
        # （norm 的 means/stdev、NLinear 的 last、DLinear 的 trend_pred…）。
        # 这些槽分段表**必须**显式写成 consumes，否则装配时没人赋值，运行到那里才炸
        # （PatchTST 的 reverse_norm: self.stdev is None 就是这么来的）。
        undeclared = []
        for m in mappings:
            need = self._probe_state.get(m.component or "", [])
            missing = [k for k in need if k not in m.consumes]
            if missing:
                undeclared.append(f"{m.segment}({m.component}) 缺 consumes {missing}")
        checks.append(ContractCheck(
            "fwm_state_declared", not undeclared,
            f"组件需要外部状态但分段表没声明: {undeclared[:5]}" if undeclared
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

    def generate_forward_mappings(self, proposal: Proposal) -> list[ForwardMapping]:
        """Agentimp 的第二个产出：ForwardMapping 列表（forward 每段 → 组件/glue）。

        生成后立即跑确定性检查（槽位/组件引用/glue/glue 算子/glue 形状推演/覆盖/
        段间衔接/首末边界/组件形状与提案一致/跨段状态闭合/状态声明完整性），
        不达标把失败详情喂回重生成。
        """
        failures = None
        last = None
        for attempt in range(self.fwm_retries + 1):
            try:
                # 重试时升温：temperature=0 下同一 prompt 的失败反馈往往产出相同结果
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
                    return self.forward_mappings
                failures = [c.detail for c in checks if not c.passed]  # 喂回重生成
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
            self._probe_results[cand.registry_name] = check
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

    @staticmethod
    def _failed_concerns(cand: Candidate) -> list[str]:
        """把确定性检查的失败详情转成「修复问题」。

        原先 repair() 只拿到 LLM 语义评审的问题，确定性检查失败（语法/导入/形状门）
        虽然会触发修复，却不告诉模型错在哪，等于让它盲改。这里补上。
        """
        return [f"确定性检查「{c.name}」未通过：{c.detail}"
                for c in cand.checks if not c.passed]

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

    def repair(self, cand: Candidate, concerns: list[str], workspace: dict) -> None:
        """Agent 5（迭代修复）：带问题重新生成代码，覆盖原文件，重新加载。"""
        try:
            old_code = Path(cand.module_path).read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            old_code = ""
        extra = (
            f"\n\n你上一次生成的代码是：\n```python\n{old_code}\n```\n"
            f"评审问题（请针对性修复后重新输出完整代码 JSON）：\n"
            + "\n".join(f"- {c}" for c in concerns)
        )
        self._log("component.repair", component=cand.spec.name, concerns=concerns)
        try:
            code, weight_map = self._generate_component(cand.spec, extra=extra)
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
    def _polish(self, cand: Candidate, workspace: dict) -> None:
        """单个候选的确定性检查 → 语义评审 → 带问题修复（≤ rimpl 轮）。

        与框架 ComponentImplementation.run 的内层循环完全相同；抽出来是为了并发。
        与基类的一处差别：修复问题里并入确定性检查的失败详情（形状门失败要告诉模型
        「按 (B,C,L) 喂进去，吐出来是 (B,C,1,d)，应该是 (B,C,H)」），否则修复是盲改。
        """
        self.contract_checks(cand, workspace)
        concerns = self.code_review(cand)
        attempt = 0
        while (not cand.all_checks_passed or concerns) and attempt < self.rimpl:
            attempt += 1
            before = _file_digest(cand.module_path)
            blockers = self._failed_concerns(cand) + list(concerns)
            self.repair(cand, blockers, workspace)  # 把问题喂回修复（真正闭环）
            self.contract_checks(cand, workspace)
            concerns = self.code_review(cand)
            # 修一轮代码没变（模型无视了问题）：再修也不会变，白烧一次 50KB 的请求
            if _file_digest(cand.module_path) == before:
                self._log("component.repair_stalled", component=cand.spec.name,
                          attempt=attempt)
                break

    def run(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        """阶段二主循环：与框架 ComponentImplementation.run 同逻辑，仅把「逐组件」并行化。

        每个候选的 检查/评审/修复 完全独立（各自的文件、各自的 workspace key），
        并发安全；最终仍按提案顺序返回。
        """
        cands = self.implement(proposal, workspace)
        workers = self._effective_workers(len(cands))
        if workers == 1:
            for cand in cands:
                self._polish(cand, workspace)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda c: self._polish(c, workspace), cands))
        return cands
