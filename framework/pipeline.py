"""三阶段拆解流水线（论文 Algorithm 1 / Eq. 3-5 的确定性骨架）。

每个阶段的「Agent」是一个可替换的接口；本框架给默认实现：
  - 阶段一 DecompositionProposal   : 探索 -> 规划 -> 评审（粒度规则）迭代，产 Proposal
  - 阶段二 ComponentImplementation  : 实现 -> 确定性检查 -> 语义评审，迭代修复，产 Candidate
  - 阶段三 GlobalConsolidation      : 端到端装配 ExecCheck -> 失败签名 -> Resolve，迭代，产 verified 池

子类只需覆写 propose()/implement()/resolve() 等「智能」决策点，
确定性验证门（checks.py）由框架统一执行。
"""

from __future__ import annotations

from typing import Callable

from .artifacts import (
    Candidate,
    Evidence,
    FailureSignature,
    Proposal,
    ProposedComponent,
)
from .slots import GRANULARITY_RULES, SLOT_BY_NAME


class DecompositionProposal:
    """阶段一：Decomposition Proposal（Eq. 3）。

    Agentexp 探索源码与论文 -> Evidence；Agentplan 依 Evidence 与池快照规划 Proposal；
    Agentplan_rev 按粒度规则 + 槽位的输入输出形状评审，迭代 refine 直到问题解决或达到 Rp。
    """

    def __init__(self, rp: int = 3):
        self.rp = rp  # proposal-version limit

    # ---- 子类覆写的「智能」决策点 ----
    def explore(self, model) -> Evidence:
        raise NotImplementedError

    def propose(self, evidence: Evidence, pool: dict) -> Proposal:
        raise NotImplementedError

    def refine(self, proposal: Proposal, evidence: Evidence, concerns: list[str]) -> Proposal:
        """依评审问题重新规划（Eq. 3 的 Agentplan 第 r+1 轮）。默认原样返回。"""
        return proposal

    # ---- 框架提供的确定性评审（Plan Reviewer） ----
    def review(self, proposal: Proposal) -> list[str]:
        concerns: list[str] = []
        for c in proposal.components:
            if c.slot not in SLOT_BY_NAME:
                concerns.append(f"[{c.name}] 槽位 {c.slot} 不在 11 个功能槽位中")
            if c.role not in ("implement-new", "reuse"):
                concerns.append(f"[{c.name}] role 非法: {c.role}")
            if c.slot == "backbone" and not SLOT_BY_NAME[c.slot].is_backbone:
                concerns.append(f"[{c.name}] backbone 是固定装配槽位，不应新增")
        return concerns

    def run(self, model, pool: dict) -> Proposal:
        # 数据流：explore 产出 Evidence → propose 产出 Proposal（组合 ProposedComponent 声明）
        #        → review 校验 → refine 带问题重新规划
        evidence = self.explore(model)
        proposal = self.propose(evidence, pool)
        concerns = self.review(proposal)
        for _ in range(self.rp):
            if not concerns:
                break
            proposal.granularity_notes.append(f"reviewer: {concerns}")
            proposal = self.refine(proposal, evidence, concerns)  # 依问题重新规划
            concerns = self.review(proposal)
        proposal.granularity_notes.append(
            f"granularity rules: {GRANULARITY_RULES}")
        return proposal


class ComponentImplementation:
    """阶段二：Component Implementation（Eq. 4）。

    Agentimp 依 Proposal 生成候选组件；每轮跑确定性检查（语法/导入/注册/
    shape/有限性/冒烟）并对齐语义评审（Agentcode_rev），迭代修复到全过或达到 Rimpl。
    """

    def __init__(self, rimpl: int = 3):
        self.rimpl = rimpl

    # ---- 子类覆写的「智能」决策点 ----
    def implement(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        raise NotImplementedError

    def code_review(self, cand: Candidate) -> list[str]:
        """语义评审：plan-code 一致性。默认返回空问题（由子类做数值等价评审）。"""
        return []

    def repair(self, cand: Candidate, concerns: list[str], workspace: dict) -> None:
        """依 code_review 问题修复（Agentimp 的第 r+1 轮）。默认不修复。"""

    def contract_checks(self, cand: Candidate, workspace: dict) -> None:
        """由子类填充 cand.checks（语法/导入/注册等确定性检查）。"""

    def run(self, proposal: Proposal, workspace: dict) -> list[Candidate]:
        # 数据流：implement 产出 Candidate 列表（spec 引用 ProposedComponent 声明）
        #        → contract_checks 填充 cand.checks（ContractCheck）
        #        → code_review 给问题 → repair 带问题修复，≤ rimpl 轮
        cands = self.implement(proposal, workspace)
        for cand in cands:
            self.contract_checks(cand, workspace)
            concerns = self.code_review(cand)
            attempt = 0
            while (not cand.all_checks_passed or concerns) and attempt < self.rimpl:
                attempt += 1
                self.repair(cand, concerns, workspace)  # 把问题喂回修复（真正闭环）
                self.contract_checks(cand, workspace)
                concerns = self.code_review(cand)
        return cands


class GlobalConsolidation:
    """阶段三：Global Consolidation（Eq. 5）。

    对注册候选做端到端装配 ExecCheck（在原模型与装配模型上跑同一输入比数值），
    生成 FailureSignature；Agentinteg 依失败签名 Resolve；迭代到无 eligible 修复或达到 RG。
    通过者进入 verified 池 C*。
    """

    def __init__(self, rg: int = 3):
        self.rg = rg

    # ---- 子类覆写的「智能」决策点 ----
    def exec_check(self, candidates: list[Candidate], workspace: dict) -> list[FailureSignature]:
        raise NotImplementedError

    def resolve(self, candidates: list[Candidate], sigs: list[FailureSignature],
                workspace: dict) -> None:
        raise NotImplementedError

    def run(self, candidates: list[Candidate], workspace: dict) -> dict:
        sigs = self.exec_check(candidates, workspace)
        round_ = 0
        while any(s.eligible for s in sigs) and round_ < self.rg:
            round_ += 1
            self.resolve(candidates, sigs, workspace)
            sigs = self.exec_check(candidates, workspace)
        verified = [c for c in candidates if not any(s.component == c.registry_name for s in sigs)]
        return {"signatures": sigs, "verified": verified, "rounds": round_}
