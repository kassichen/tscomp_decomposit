"""用 LLM 驱动阶段二（Component Implementation，Eq. 4）。

- implement()               : 对每个组件，LLM 读源码 + spec（实验组再附 weight_keys/shapes）
                             生成组件代码，写到 output_dir，importlib 加载，注册进 workspace。
- generate_forward_mappings(): LLM 产出 forwardMappings（覆盖原 forward 每段 → 组件/reuse/glue）。
- contract_checks()         : 确定性验证门（语法/导入/注册）。

LLM 只负责生成 code + forwardMappings；能否加载、语法对不对由确定性检查校验。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .artifacts import Candidate, ContractCheck, ForwardMapping, Proposal
from .checks import check_import, check_registry, check_syntax
from .llm import LLMClient, extract_json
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
        ))
    return out


def _parse_contract(s: str):
    """'(B,C,L)->(B*C,Np,d)' -> (('B','C','L'), ('B*C','Np','d'))；无法解析返回 (None, None)。"""
    if not s or "->" not in s:
        return None, None
    a, b = s.split("->", 1)

    def norm(x):
        return tuple(t.strip() for t in x.strip("() ").split(",") if t.strip())

    return norm(a), norm(b)


class LLMComponentImplementation(ComponentImplementation):
    def __init__(self, llm: LLMClient, source_files: dict[str, str],
                 model_name: str = "PatchTST",
                 use_weight_structure: bool = False,
                 state_dict_shapes: dict = None,
                 reference_impls: dict[str, str] = None,
                 output_dir: str | Path = None,
                 parse_retries: int = 2):
        super().__init__()
        self.llm = llm
        self.source_files = source_files
        self.model_name = model_name
        self.use_weight_structure = use_weight_structure
        self.state_dict_shapes = state_dict_shapes or {}
        self.reference_impls = reference_impls or {}   # {组件名 或 槽位: 参考实现代码}
        self.output_dir = Path(output_dir)
        self.parse_retries = parse_retries
        self.forward_mappings: list[ForwardMapping] = []

    # ---------------------------------------------------------------- prompts
    def _impl_system(self) -> str:
        return (
            "你是模型拆解 Agent 的「实现者」(Agentimp)。"
            "根据组件边界与源码，生成一个可直接运行的 PyTorch 组件（自包含 nn.Module）。"
            "只输出一个 JSON 对象：{\"code\": \"<完整 Python 代码字符串>\"}。"
        )

    def _impl_user(self, spec) -> str:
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
        src = "\n\n".join(f"===== {p} =====\n{c}" for p, c in self.source_files.items())
        parts.append(f"\n源码：\n{src}")
        parts.append(
            f"\n要求：生成一个名为 `{spec.name}` 的类，构造函数 `__init__(self, configs)`，"
            "实现该组件的 forward。同时显式给出 weight_map："
            "把每个原模型 state_dict key 映射到你生成的组件内部的 state_dict key"
            "（因为你才知道内部参数怎么命名）。"
            "只输出 JSON：{\"code\": \"<完整 Python 代码>\", \"weight_map\": {\"<原模型 key>\": \"<组件内部 key>\", ...}}"
        )
        return "\n\n".join(parts)

    def _fwm_system(self) -> str:
        return (
            "你是模型拆解 Agent 的「实现者」(Agentimp)。"
            "产出 forwardMappings：覆盖原模型 forward 的每一段，标为组件或 glue。"
            "只输出一个 JSON 对象。"
        )

    def _fwm_user(self, proposal: Proposal, failures: list[str] = None) -> str:
        fail_part = ""
        if failures:
            fail_part = ("\n\n你上一次的 forwardMappings 未通过确定性检查，问题：\n"
                         + "\n".join(f"- {f}" for f in failures)
                         + "\n请修正后重新输出完整 JSON。")
        return (
            f"模型：{self.model_name}\n"
            f"组件清单：\n{proposal}\n\n"
            "原模型 forward 的关键段（norm/denorm、input projection、embedding、backbone body、"
            "branches、residual、reshape、decoder、head）每一段都要映射。"
            "reshape/permute 等非语义胶水标为 glue（component=null）。"
            "glue 段必须给出可执行的操作 op（这样装配器才能执行）：\n"
            "  - permute 转置：{\"op\":\"permute\",\"dims\":[0,2,1]}\n"
            "  - reshape 变形：{\"op\":\"reshape\",\"shape\":[\"B\",\"C\",\"Np\",\"d\"]}（符号 B/C/Np/d/H/L 用字符串，派生维度用 -1）\n"
            "  - 一个 glue 段若有多个操作，op 用列表：[{...},{...}]\n"
            "组件段 op 为 null。"
            "只输出 JSON，格式：\n"
            '{"mappings": [{"segment": "<段名>", "slot": "<槽位名或glue>", "component": "<组件名或null>", '
            '"contract": "<张量契约>", "op": <glue 操作列表或 null>}]}'
            + fail_part
        )

    # ---------------------------------------------------------------- 决策
    def _generate_component(self, spec, extra: str = ""):
        """生成组件代码 + weight_map（原模型 key → 组件内部 key）。"""
        last = None
        for _ in range(self.parse_retries + 1):
            try:
                print(f"  [生成组件] {spec.name} ...", flush=True)
                text = self.llm.complete(self._impl_system(), self._impl_user(spec) + extra)
                obj = extract_json(text)
                code = obj.get("code", "")
                if not code:
                    raise ValueError("回复中没有 code 字段")
                return code, (obj.get("weight_map") or {})
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"组件 {spec.name} 代码生成失败: {last}")

    def _write_component(self, name: str, code: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        return path

    @staticmethod
    def _load_component(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(f"_gen_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, name)

    def implement(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        """Agentimp：遍历 Proposal，每个组件生成代码 → 产出 Candidate 列表。

        每个 Candidate：spec 引用对应的 ProposedComponent 声明；
        checks 由 contract_checks() 填充（组合 ContractCheck 检查结果）。
        """
        cands = []
        for spec in proposal.components:
            code, weight_map = self._generate_component(spec)
            path = self._write_component(spec.name, code)
            comp_cls = None
            try:
                comp_cls = self._load_component(path, spec.name)  # 只取类；实例化在阶段三装配时做
            except Exception:  # noqa: BLE001
                comp_cls = None
            workspace[spec.name] = comp_cls
            cands.append(Candidate(
                spec=spec,
                module_path=str(path),
                registry_name=spec.name,
                params=0,  # 参数统计需实例化，留到阶段三
                weight_map=weight_map,
            ))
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

        mapped = {m.component for m in mappings if m.component}
        missing = sorted(comp_names - mapped)
        checks.append(ContractCheck("fwm_coverage", not missing,
                                    f"组件未被映射: {missing}" if missing else "全部组件已映射"))

        # 契约衔接：相邻段 output == 下一段 input
        breaks = []
        for i in range(len(mappings) - 1):
            _, out_i = _parse_contract(mappings[i].contract)
            in_j, _ = _parse_contract(mappings[i + 1].contract)
            if out_i and in_j and out_i != in_j:
                breaks.append(f"{mappings[i].segment}({out_i}) -> {mappings[i + 1].segment}({in_j})")
        checks.append(ContractCheck("fwm_contract_chain", not breaks,
                                    f"契约衔接断裂: {breaks[:5]}" if breaks else "契约全部衔接"))
        return checks

    def generate_forward_mappings(self, proposal: Proposal) -> list[ForwardMapping]:
        """Agentimp 的第二个产出：ForwardMapping 列表（forward 每段 → 组件/glue）。

        生成后立即跑 5 项确定性检查，不达标把失败详情喂回重生成。
        """
        failures = None
        last = None
        for _ in range(self.parse_retries + 1):
            try:
                text = self.llm.complete(self._fwm_system(), self._fwm_user(proposal, failures))
                self.forward_mappings = _parse_forward_mappings(extract_json(text))
                checks = self.check_forward_mappings(proposal)
                if all(c.passed for c in checks):
                    return self.forward_mappings
                failures = [c.detail for c in checks if not c.passed]  # 喂回重生成
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"forwardMappings 生成失败: {last or failures}")

    # ---------------------------------------------------------------- 验证门
    def contract_checks(self, cand: Candidate, workspace: dict) -> None:
        """确定性验证门：填充 cand.checks（组合 ContractCheck 检查结果）。

        run() 循环里据此决定是否进 repair()；LLM 不能绕过这里的检查。
        """
        cand.checks = [
            check_syntax(cand.module_path),
            check_import(cand.module_path, cand.registry_name),
            check_registry(workspace, cand.registry_name),
        ]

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
            f"张量契约：{cand.spec.contract}",
        ]
        if self.use_weight_structure:
            parts.append(f"必须对齐的 state_dict key：\n" +
                         "\n".join(f"- {k}" for k in cand.spec.weight_keys))
        parts.append(f"生成的代码：\n```python\n{code}\n```")
        parts.append(
            "评审要点：机制是否实现正确、I/O 契约是否满足"
            + ("、参数命名/形状是否与 weight_keys 对齐" if self.use_weight_structure else "")
            + "。"
        )
        return "\n\n".join(parts)

    def code_review(self, cand: Candidate) -> list[str]:
        """Agentcode_rev：LLM 检查 plan-code 一致性，返回问题列表。"""
        for _ in range(self.parse_retries + 1):
            try:
                print(f"  [语义评审] {cand.registry_name} ...", flush=True)
                text = self.llm.complete(self._review_system(), self._review_user(cand))
                return list(extract_json(text).get("concerns", []))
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
        try:
            code, weight_map = self._generate_component(cand.spec, extra=extra)
            path = self._write_component(cand.spec.name, code)
            cand.module_path = str(path)
            cand.weight_map = weight_map
            workspace[cand.spec.name] = self._load_component(path, cand.spec.name)
        except Exception:  # noqa: BLE001
            pass  # 修复失败保持原样，交由 run() 上限截断
