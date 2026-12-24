"""用 LLM 真正驱动阶段一（Decomposition Proposal，Eq. 3）。

- explore() : 把源码喂给 LLM，让它识别机制，产出 Evidence JSON
- propose() : 把 Evidence + 槽位 schema + 粒度规则喂给 LLM，产出 Proposal JSON
- refine()  : 把评审问题喂回 LLM 重新规划（真正闭环，替换之前的占位）

LLM 只负责「智能决策」，解析/校验用确定性的 extract_json + 框架 review() 校验；
解析失败自动重试，评审不通过由 run() 走 refine() 迭代。
"""

from __future__ import annotations

from .artifacts import Evidence, Proposal, ProposedComponent
from .contracts import check_contract_continuity, contract_concerns
from .llm import LLMClient, extract_json
from .pipeline import DecompositionProposal
from .slots import SLOTS, GRANULARITY_RULES

# _parse_evidence = LLM 的"脏输出"和框架"干净类型"之间的适配器：容错地读取每个字段、填默认值、包成 Evidence 对象，让后续代码不用再担心 LLM 少给了什么。
def _parse_evidence(obj: dict) -> Evidence:
    return Evidence(
        model=obj.get("model", ""),
        source_files=list(obj.get("source_files", [])),
        mechanisms=list(obj.get("mechanisms", [])),
        notes=obj.get("notes", ""),
    )


def _parse_proposal(obj: dict) -> Proposal:
    # LLM 的 JSON dict → Proposal 对象（每个组件 dict → ProposedComponent 声明）

    comps = []
    for c in obj.get("components", []):
        if not isinstance(c, dict):
            raise ValueError(f"component 必须是对象: {c}")
        role = c.get("role", "")
        comps.append(ProposedComponent(
            name=c.get("name", ""),
            slot=c.get("slot", ""),
            role=role,
            source=c.get("source", ""),
            contract=c.get("contract", ""),
            mechanism=c.get("mechanism", ""),
            implement_new=(role == "implement-new"),
            weight_keys=list(c.get("weight_keys", [])),
            source_module=c.get("source_module"),
        ))
    if not comps:
        raise ValueError("proposal.components 为空")
    return Proposal(
        model=obj.get("model", ""),
        components=comps,
        glue=list(obj.get("glue", [])),
    )


def _slot_schema_text() -> str:
    lines = [f"- {s.name}: {s.contract}  ({s.description})" for s in SLOTS]
    return "\n".join(lines)


class LLMDecompositionProposal(DecompositionProposal):
    """LLM 驱动的阶段一。子类只需提供 source_files（模型源码）与可选的 prompt 微调。"""

    def __init__(self, llm: LLMClient, source_files: dict[str, str],
                 model_name: str = "PatchTST", rp: int = 3, parse_retries: int = 2,
                 use_weight_structure: bool = False, state_dict_shapes: dict = None):
        super().__init__(rp=rp)
        self.llm = llm
        self.source_files = source_files
        self.model_name = model_name
        self.parse_retries = parse_retries
        self.use_weight_structure = use_weight_structure
        self.state_dict_shapes = state_dict_shapes or {}   # {key: shape}

    # ---------------------------------------------------------------- prompts
    def _source_text(self) -> str:
        """完整源码文本，与 stage2 格式一致。"""
        return "\n\n".join(f"===== {p} =====\n{c}" for p, c in self.source_files.items())

    def _explore_system(self) -> str:
        return (
            "你是时间序列预测模型拆解 Agent 的「探索者」(Agentexp)。"
            "阅读给定源码，识别该模型由哪些独立机制组成。"
            "只输出一个 JSON 对象，不要任何解释或 markdown。"
        )

    def _explore_user(self) -> str:
        src = "\n\n".join(f"===== {path} =====\n{content}" for path, content in self.source_files.items())
        return (
            f"模型名：{self.model_name}\n\n源码如下：\n\n{src}\n\n"
            "请输出 JSON，格式：\n"
            '{"model": "<模型名>", "source_files": ["<你依据的文件>"], '
            '"mechanisms": ["<机制1 一句话，含关键算子/结构>", ...], '
            '"notes": "<额外观察，如某机制是否由结构而非模块实现>"}'
        )
    # 提供提示词，指定角色
    def _propose_system(self) -> str:
        return (
            "你是时间序列预测模型拆解 Agent 的「规划者」(Agentplan)。"
            "根据探索证据，把模型 forward 拆成「机制组件」，每个组件映射到一个功能槽位。"
            "注意：每个组件的 contract（张量形状约束）必须是该组件自身 forward 的实际输入输出形状，"
            "而不是整个槽位的全局形状变化。如果组件在源码中接收的是经过 permute/reshape 之后的输入，"
            "contract 也要写那个处理后的形状。glue 段的形状变换不要包含进组件的 contract 里。"
            "glue 描述必须使用精确的形状格式：(输入形状)->(输出形状)，括号和箭头不能省略。"
            "glue 是组件之间的形状变换——输入是上一个组件的输出形状，输出是下一个组件的输入形状。"
            "如果两个相邻组件的输入输出形状已经相同（如都接受 (B,C,L)），两者之间不需要任何 glue。"
            "glue 段在 JSON 数组中的先后顺序就是 forward 中的执行顺序——先列出的先执行。"
            "不要给 glue 段添加文字描述（如「在某组件之后」），文字顺序不可靠，JSON 数组索引已经决定了顺序。"
            "只输出一个 JSON 对象，不要任何解释或 markdown。"
        )
    def _propose_user(self, evidence: Evidence, pool: dict) -> str:
        slot_text = _slot_schema_text()
        rules = "\n".join(f"- {r}" for r in GRANULARITY_RULES)
        # 槽位说明：槽位的 contract 描述的是该阶段整体的形状变化范围，不是组件自身的精确形状
        slot_note = (
            "说明：下面每个槽位的形状约束是描述该阶段「从上一个阶段的输出到本阶段输出」的整体形状变化，"
            "不是组件的精确输入输出。你的组件的 contract 要根据源码中该组件 forward 的实际签名来确定。\n"
            "举例：如果 embedding 组件前有 permute/reshape glue，那它的实际输入是那些 glue 处理后的形状，"
            "而不是原始输入 (B,L,C)。\n"
            "再举一例：如果 decoder 组件（如 FlattenHead）接收的是上一层 glue 处理后的 4 维张量而非 3 维，"
            "contract 也要写 4 维。"
        )
        # glue 格式说明：必须使用精确形状格式
        glue_format_note = (
            "glue 格式要求：glue 描述的是「组件 A 的输出 → 组件 B 的输入」之间的形状变换，"
            "不是组件自身的输入输出。每条 glue 必须使用精确的形状变化格式 —— "
            "「(输入形状)->(输出形状)」，括号和箭头不能省略，例如：\n"
            "  - (B,L,C)->(B,C,L)   表示把组件 A 的输出 (B,L,C) 变换为组件 B 需要的输入 (B,C,L)\n"
            "  - (B,C,L)->(B*C,L)   表示折叠通道维\n"
            "如果两个相邻组件的形状已经相同，中间不需要写 glue，直接相邻即可。"
            "不要添加文字说明（如「在 norm 后做 permute」），JSON 数组的索引已经决定了 glue 段的位置和顺序。"
            "每个 glue 条目必须仅包含精确的形状变化描述。"
        )
        # 实验组：附上原模型完整 state_dict key 清单，要求 LLM 划分权重归属
        weight_part = ""
        weight_schema = ""
        if self.use_weight_structure:
            key_lines = "\n".join(f"- {k}  {tuple(s)}" for k, s in self.state_dict_shapes.items())
            weight_part = (
                f"\n\n原模型的完整 state_dict key（含参数与 buffer，共 {len(self.state_dict_shapes)} 个）：\n"
                f"{key_lines}\n"
                "要求：为每个组件输出 weight_keys 字段，列出该组件拥有的 state_dict key。"
                "所有 key 必须恰好分给一个组件（无遗漏、无重复）；glue（reshape/permute）不拥有任何 key。"
            )
            weight_schema = ', "weight_keys": ["<该组件拥有的 key>"]'
        return (
            f"模型：{self.model_name}\n\n"
            f"以下是该模型的完整源码：\n\n{self._source_text()}\n\n"
            f"现有组件池（可复用/参考）：{list(pool.keys()) or '（空）'}\n\n"
            f"探索证据：\n{evidence}\n\n"
            f"可用的功能槽位（slot 必须从下面选；每行是「槽位名: 全局形状参考（说明）」）：\n{slot_text}\n\n"
            f"{slot_note}\n\n"
            f"粒度规则：\n{rules}"
            f"{glue_format_note}\n\n"
            f"{weight_part}\n\n"
            "请输出 JSON，格式：\n"
            '{"model": "<模型名>", "components": ['
            '{"name": "<组件名>", "slot": "<槽位名>", "role": "implement-new 或 reuse", '
            '"source": "<原模型源码位置，如 文件:类/函数 及行号>", '
            '"contract": "<组件自身 forward 的实际输入形状->输出形状，如 (B,C,L)->(B*C,Np,d)；'
            '注意这不是槽位的全局形状，而是该组件在源码中实际接收和返回的形状。'
            '如果组件前有 glue（permute/reshape），contract 要写 glue 处理后的输入形状>", '
            '"mechanism": "<机制一句话>", '
            '"source_module": "<该组件对应原模型实例的哪个子模块属性名，如 encoder/patch_embedding/head；'
            '若对应的是内联代码(无独立子模块，如 norm/denorm)则为 null>"'
            f'{weight_schema}' + '}], '
            '"glue": ["<每段用精确形状格式描述纯形状变换，如 "(B,L,C)->(B,C,L)" 或 "(B,C,L)->(B*C,L)"；'
            '不要添加文字说明如"在某组件之后">]'
        )

    def _refine_user(self, proposal: Proposal, evidence: Evidence, concerns: list[str]) -> str:
        return (
            self._propose_user(evidence, {}) +
            f"\n\n你上一次的 Proposal 是：\n{proposal}\n"
            f"评审问题（请修正后重新输出完整 JSON）：\n" +
            "\n".join(f"- {c}" for c in concerns)
        )

    # ---------------------------------------------------------------- 评审
    def review(self, proposal: Proposal) -> list[str]:
        """框架确定性评审 + 形状连续性（发现遗漏的 glue）+（实验组）权重覆盖检查。"""
        concerns = super().review(proposal)
        # 形状约束是否合规：必须能解析成 (…)->(…) 且只用标准维度符号。
        # 缺这一门时，LLM 写出 CD<->CI / (B,L',d) 这类并非形状的写法也能通过阶段一，
        # 直到阶段二排装配分段表才暴露，此时 7 个组件的生成成本已经花掉了。
        concerns += contract_concerns(proposal.components)
        # 相邻组件 contract 连续性检查：检测形状不衔接处，提示 glue 描述补全
        concerns += check_contract_continuity(proposal.components, glue_descriptions=proposal.glue)
        if self.use_weight_structure and self.state_dict_shapes:
            from collections import Counter
            assigned = [k for c in proposal.components for k in c.weight_keys]
            cnt = Counter(assigned)
            dup = sorted(k for k, n in cnt.items() if n > 1)
            assigned_set = set(assigned)
            missing = sorted(k for k in self.state_dict_shapes if k not in assigned_set)
            extra = sorted(k for k in assigned_set if k not in self.state_dict_shapes)
            if dup:
                concerns.append(f"权重 key 重复分配: {dup}")
            if missing:
                concerns.append(f"权重 key 未覆盖: {missing}")
            if extra:
                concerns.append(f"权重 key 非法(不在模型中): {extra}")
        return concerns

    # ---------------------------------------------------------------- agent 决策
    def explore(self, model) -> Evidence:
        """Agentexp：读源码 → 产出 Evidence（阶段一输入证据，propose 消费它）。"""
        last = None
        for _ in range(self.parse_retries + 1):
            try:
                text = self.llm.complete(self._explore_system(), self._explore_user())
                return _parse_evidence(extract_json(text))
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"explore 多次解析失败: {last}")

    def propose(self, evidence: Evidence, pool: dict) -> Proposal:
        """Agentplan：Evidence → 产出 Proposal（组合 N 个 ProposedComponent 组件声明）。

        实验组下每个 ProposedComponent 带 weight_keys（划分的权重归属）。
        """
        last = None
        for _ in range(self.parse_retries + 1):
            try:
                text = self.llm.complete(self._propose_system(), self._propose_user(evidence, pool))
                return _parse_proposal(extract_json(text))
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"propose 多次解析失败: {last}")

    def refine(self, proposal: Proposal, evidence: Evidence, concerns: list[str]) -> Proposal:
        try:
            text = self.llm.complete(self._propose_system(), self._refine_user(proposal, evidence, concerns))
            return _parse_proposal(extract_json(text))
        except Exception:  # noqa: BLE001
            return proposal  # refine 失败则保持原样，交由 run() 上限截断
