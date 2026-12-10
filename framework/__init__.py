"""TSCOMP 拆解框架（简易版）。

按论文 TSCOMP-AGENT（ICLR 2027 under review）第 4-5 页的三阶段拆解架构实现：
  1. Decomposition Proposal   —— 探索 + 规划 + 评审，产出组件划分与各自的输入输出形状（Eq. 3）
  2. Component Implementation  —— 实现 + 确定性检查 + 语义评审 + 迭代修复（Eq. 4）
  3. Global Consolidation      —— 端到端装配 ExecCheck + 失败归因 + 修复（Eq. 5）

本包是「框架层」，与具体模型无关；PatchTST 的具体拆解见 decompositions/patchtst/。
"""

from .slots import Slot, SLOTS, SLOT_BY_NAME, GRANULARITY_RULES
from .artifacts import (
    Evidence,
    ProposedComponent,
    Proposal,
    ForwardMapping,
    Candidate,
    ContractCheck,
    FailureSignature,
    to_json,
    write_json,
)
from .pipeline import DecompositionProposal, ComponentImplementation, GlobalConsolidation
from .llm import LLMClient, LLMConfig, MockClient, extract_json, resolve_config
from .llm_stage1 import LLMDecompositionProposal
from .llm_stage2 import LLMComponentImplementation
from .shape_probe import ShapeProbe, ProbeResult
from .runlog import RunRecorder, RecordingLLM

__all__ = [
    "Slot",
    "SLOTS",
    "SLOT_BY_NAME",
    "GRANULARITY_RULES",
    "Evidence",
    "ProposedComponent",
    "Proposal",
    "ForwardMapping",
    "Candidate",
    "ContractCheck",
    "FailureSignature",
    "to_json",
    "write_json",
    "DecompositionProposal",
    "ComponentImplementation",
    "GlobalConsolidation",
    "LLMClient",
    "LLMConfig",
    "MockClient",
    "extract_json",
    "resolve_config",
    "LLMDecompositionProposal",
    "LLMComponentImplementation",
    "ShapeProbe",
    "ProbeResult",
    "RunRecorder",
    "RecordingLLM",
]
