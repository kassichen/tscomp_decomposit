"""三阶段流水线之间传递的数据结构（与论文 Algorithm 1 对应）。

数据流总览（谁产出、谁消费）：
  阶段一 Proposal     : Evidence ─Agentplan→ Proposal ─contains→ ProposedComponent ×N
  阶段二 Implement    : Proposal ─Agentimp→ Candidate ×N（spec 引用 ProposedComponent，
                        checks 包含 ContractCheck）；另产出 ForwardMapping ×K
  阶段三 Consolidate  : ExecCheck → FailureSignature ×L

两类关系：
  组合（contains）   : Proposal.components → ProposedComponent；Candidate.checks → ContractCheck
  引用（references） : Candidate.spec → ProposedComponent（实现记录指向组件声明，不改动声明）
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Evidence:
    """阶段一「输入」：Agentexp 探索产出的机制证据（propose() 消费它）。"""
    model: str
    source_files: list[str] = field(default_factory=list)
    mechanisms: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class ProposedComponent:
    """阶段一「产出」：Agentplan 产出的单个组件声明（名字、槽位、输入输出形状、机制）。

    阶段二 Candidate.spec 引用它（实现记录指向声明，不改动声明本身）。
    """
    name: str            # 组件注册名
    slot: str            # 槽位（见 slots.py）
    role: str            # "implement-new" | "reuse"
    source: str          # 原模型代码位置 / 子模块
    contract: str        # 张量形状约束：输入形状 -> 输出形状，如 "(B,L,C)->(B*C,L)"
    mechanism: str       # 机制说明
    implement_new: bool = True
    weight_keys: list[str] = field(default_factory=list)  # 实验组：该组件拥有的 state_dict keys
    source_module: str | None = None   # 原模型子模块路径（如 "encoder"）；inline 为 None（阶段三挂钩子用）


@dataclass
class Proposal:
    """阶段一「产出」：拆解方案（components 组合了 N 个 ProposedComponent 声明）。

    阶段二 implement() 遍历它产出 Candidate；generate_forward_mappings() 以它为组件名单。
    """
    model: str
    components: list[ProposedComponent] = field(default_factory=list)
    glue: list[str] = field(default_factory=list)          # 不拆成组件、只做 reshape/permute 等纯形状变换的段
    granularity_notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        """给 LLM 看的组件清单：一行一个组件，形状约束原样列出。

        默认的 dataclass repr 会把 mechanism/source/weight_keys 全塞进一行括号里，
        阶段二生成分段表时 LLM 容易看串行、把组件声明的输入形状改写掉；
        这里只保留「名字 / 槽位 / 形状约束 / 权重个数」，并显式声明形状不可改。
        """
        lines = [f"模型：{self.model}", "组件清单（name | slot | 张量形状约束 | 权重 key 数）："]
        for c in self.components:
            n_keys = len(c.weight_keys or [])
            lines.append(f"- {c.name} | {c.slot} | {c.contract or '(未声明)'} | {n_keys}")
        if self.glue:
            lines.append("只做纯形状变换的段（glue）：" + "、".join(self.glue))
        return "\n".join(lines)


@dataclass
class ForwardMapping:
    """阶段二「产出」：原模型 forward 每一段 → 组件 / reuse / glue（论文 forwardMappings）。

    generate_forward_mappings() 产出它的列表；阶段三装配按它排序串组件。
    
    inputs 指定本段组件 forward 的输入来源（默认 ["output"] = 取上一段输出）：
      - ["output"]          : 取上一段的输出（单参数，绝大多数情况）
      - ["x"]               : 取原始模型输入 x
      - ["x", "x_mark"]     : 取原始模型的多个输入
      - ["state", "trend"]  : 从跨段状态总线取（等价于 consumes 的另一种写法）
      多个输入时按顺序传给组件 forward(**kwargs)。
    """
    segment: str                 # forward 段名（norm / permute / embedding / ...）
    slot: str                    # 功能槽位，glue 时为 "glue"
    component: str | None        # 组件名；glue 时为 None
    contract: str = ""           # 张量形状约束：本段输入形状 -> 输出形状
    op: list[dict] | None = None  # glue 段的可执行操作列表；组件段为 None
    inputs: list[str] = field(default_factory=lambda: ["output"])
    # 如 [{"op":"permute","dims":[0,2,1]}] 或 [{"op":"reshape","shape":["B","C","Np","d"]}]
    # 跨段状态（如 norm 产出 means/stdev、denorm 消费它们）：
    # 装配器按名把「产出方实例的同名属性」交接给「消费方实例的同名属性」。
    provides: list[str] = field(default_factory=list)   # 本段产出、供后续段消费的状态名
    consumes: list[str] = field(default_factory=list)   # 本段需要、由更早段提供的状态名


@dataclass
class ContractCheck:
    """单次确定性检查的结果，被 Candidate.checks 组合包含。

    contract_checks() 逐个填充，all_checks_passed 决定是否进 repair 循环。
    """
    name: str            # 检查名：syntax / import / registry / shape_run / fwm_* / contract / finite
    passed: bool
    detail: str = ""
    # 跳过 = 检查本身无从判定（例如形状门遇到需要外部状态的组件）。
    # 跳过不计为失败，但必须显式记录：否则「全绿」会把「没查」说成「查过了」。
    skipped: bool = False


@dataclass
class Candidate:
    """阶段二「产出」：一个组件的实现记录。

    spec 引用阶段一的 ProposedComponent 声明；checks 组合 ContractCheck 检查结果。
    """
    spec: ProposedComponent
    module_path: str     # 组件代码文件
    registry_name: str   # 工作区注册名
    params: int = 0
    checks: list[ContractCheck] = field(default_factory=list)
    weight_map: dict = field(default_factory=dict)  # 原模型 key → 组件内部 key（阶段二 LLM 显式产出）

    @property
    def all_checks_passed(self) -> bool:
        return all(c.passed for c in self.checks)


@dataclass
class FailureSignature:
    """阶段三「产出」：ExecCheck 的失败签名（GlobalConsolidation.exec_check 产出）。"""
    component: str
    metric: str          # max_abs_diff / rel_err / shape_mismatch / exception ...
    value: str
    eligible: bool       # 是否可修复（true → 进入 Resolve）

    def __str__(self) -> str:
        return f"{self.component} [{self.metric}] = {self.value} (eligible={self.eligible})"


def to_json(obj: Any, indent: int = 2) -> str:
    if dataclasses.is_dataclass(obj):
        obj = asdict(obj)
    return json.dumps(obj, indent=indent, ensure_ascii=False)


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_json(obj) + "\n")


def align_weight_keys(original_keys: list[str], component_keys: list[str],
                      prefix_separator: str = ".") -> dict[str, str | None]:
    """自动对齐原模型 state_dict key → 组件内部 state_dict key。

    策略（按优先级）：
    1. 精确匹配：key 完全相同
    2. 去公共前缀匹配：去掉两者最长公共前缀后，剩余部分相同
    3. 去组件名前缀匹配：去掉组件名前缀后匹配（如 "encoder.layers.0.attn.Wq" → "layers.0.attn.Wq"）
    4. 后缀匹配：key 的后缀部分匹配

    返回 {原模型 key: 组件内部 key | None}，None 表示无法对齐。
    """
    if not original_keys or not component_keys:
        return {}

    comp_set = set(component_keys)
    result: dict[str, str | None] = {}

    # 先找最长公共前缀
    def common_prefix(keys: list[str]) -> str:
        if not keys:
            return ""
        parts = [k.split(prefix_separator) for k in keys]
        prefix = []
        for i in range(min(len(p) for p in parts)):
            if len(set(p[i] for p in parts)) == 1:
                prefix.append(parts[0][i])
            else:
                break
        return prefix_separator.join(prefix)

    orig_prefix = common_prefix(original_keys)
    comp_prefix = common_prefix(component_keys)

    for orig_key in original_keys:
        # 1. 精确匹配
        if orig_key in comp_set:
            result[orig_key] = orig_key
            continue

        # 2. 去掉各自公共前缀后匹配
        orig_suffix = orig_key
        if orig_prefix and orig_key.startswith(orig_prefix + prefix_separator):
            orig_suffix = orig_key[len(orig_prefix) + len(prefix_separator):]
        elif orig_prefix and orig_key.startswith(orig_prefix):
            orig_suffix = orig_key[len(orig_prefix):]

        for comp_key in component_keys:
            comp_suffix = comp_key
            if comp_prefix and comp_key.startswith(comp_prefix + prefix_separator):
                comp_suffix = comp_key[len(comp_prefix) + len(prefix_separator):]
            elif comp_prefix and comp_key.startswith(comp_prefix):
                comp_suffix = comp_key[len(comp_prefix):]

            if orig_suffix == comp_suffix:
                result[orig_key] = comp_key
                break
        else:
            # 3. 尝试去掉组件名前缀
            found = False
            # 取原模型 key 最后一节作为匹配
            last_part = orig_key.split(prefix_separator)[-1]
            for comp_key in component_keys:
                if comp_key.endswith(prefix_separator + last_part) or comp_key == last_part:
                    result[orig_key] = comp_key
                    found = True
                    break
            if not found:
                result[orig_key] = None

    return result
