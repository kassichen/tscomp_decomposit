"""三阶段流水线之间的数据契约（与论文 Algorithm 1 对应）。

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
    """阶段一「产出」：Agentplan 产出的单个组件边界声明。

    阶段二 Candidate.spec 引用它（实现记录指向声明，不改动声明本身）。
    """
    name: str            # 组件注册名
    slot: str            # 槽位（见 slots.py）
    role: str            # "implement-new" | "reuse"
    source: str          # 原模型代码位置 / 子模块
    contract: str        # 张量契约（组件 I/O 边界）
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
    glue: list[str] = field(default_factory=list)          # 明确不拆成组件的胶水段
    granularity_notes: list[str] = field(default_factory=list)


@dataclass
class ForwardMapping:
    """阶段二「产出」：原模型 forward 每一段 → 组件 / reuse / glue（论文 forwardMappings）。

    generate_forward_mappings() 产出它的列表；阶段三装配按它排序串组件。
    """
    segment: str                 # forward 段名（norm / permute / embedding / ...）
    slot: str                    # 功能槽位，glue 时为 "glue"
    component: str | None        # 组件名；glue 时为 None
    contract: str = ""           # 张量契约
    op: list[dict] | None = None  # glue 段的可执行操作列表；组件段为 None
    # 如 [{"op":"permute","dims":[0,2,1]}] 或 [{"op":"reshape","shape":["B","C","Np","d"]}]


@dataclass
class ContractCheck:
    """单次确定性检查的结果，被 Candidate.checks 组合包含。

    contract_checks() 逐个填充，all_checks_passed 决定是否进 repair 循环。
    """
    name: str            # 检查名：syntax / import / registry / contract / shape / finite / smoke
    passed: bool
    detail: str = ""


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
