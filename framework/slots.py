"""功能槽位 schema（CombinationTS 论文的 5 个正交阶段）与粒度规则（Plan Reviewer）。

每个槽位对应论文中一个标准化接口：组件 = 一个独立机制，映射到输入/输出形状固定的槽位。
参考：CombinationTS 把时序预测模型解耦为：
  f = T_out^{-1} ∘ D ∘ Φ ∘ E ∘ T_in
     = output_transform ∘ decoder ∘ encoder ∘ embedding ∘ input_transform

关键接口约束（来自论文）：
- Embedding 只负责"视图 + token 内编码"
- Encoder 只能做 token 间交互（跨 token 的依赖建模一律下放给 Encoder）
- 这样 Embedding 的贡献和 Encoder 的贡献才能被解耦评估
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    name: str            # 槽位注册名
    contract: str        # 参考形状：该阶段整体的形状变化范围（含中间可能的 glue），不是组件的精确输入输出
    description: str

# 每个槽位 = 一个标准化装配接口：注册名 + 参考形状 + 一句人读说明
# 形状只允许 B/C/L/Np/d/H（通道独立折叠写 B*C），说明性细节一律放 description
#
# 重要：槽位的 contract 描述的是该阶段整体的形状变化范围（从上一个阶段的输出到本阶段的输出），
# 不是组件的精确输入输出。组件自身的 contract 要根据其 forward 的实际输入输出形状来确定。
# 例如 embedding 组件前有 permute/reshape glue 时，它的实际输入是 glue 处理后的形状。
# 阶段一 LLM 的 propose 阶段会被告知这一点。glue 段的形状变换不归入任何组件的 contract。
#
# 论文五阶段（CombinationTS, ICML 2026）：
#   T_in  → E → Φ → D → T_out^{-1}
#   实际模型中 input_transform 和 output_transform 共享跨组件状态
#   （如 RevIN 的 means/stdev，通过 provides/consumes 机制交接）
SLOTS: list[Slot] = [
    Slot("input_transform",   "(B,L,C)->(B,L,C)",      "输入变换：注入结构先验（RevIN归一化、季节分解、去趋势、Cycle嵌入等），形状不变"),
    Slot("embedding",         "(B,L,C)->(B*C,Np,d)",   "视图嵌入：决定tokenization策略（patch/variate/point-wise），把输入投影到隐空间"),
    Slot("encoder",           "(B*C,Np,d)->(B*C,Np,d)", "编码器：在隐张量上做token间交互（Attention/MLP/Identity），形状不变"),
    Slot("decoder",           "(B*C,Np,d)->(B,H,C)",    "解码器：将处理后的隐特征投影到预测长度，展开折叠的通道维"),
    Slot("output_transform",  "(B,H,C)->(B,H,C)",      "输出变换：输入变换的逆操作（逆归一化、加回趋势等），形状不变"),
]

SLOT_BY_NAME = {s.name: s for s in SLOTS}

# Plan Reviewer 的粒度规则（引用 CombinationTS 论文五阶段划分）
GRANULARITY_RULES: list[str] = [
    "组件 = 一个独立机制；不把多个机制 / 完整 forward / 一大段 forward 打包成一个组件",
    "不把单个 reshape / permute / 线性层 / 纯形状变换拆成组件",
    "agent 只能填到上述 5 个槽位中；不新增槽位、不改槽位名",
    "input_transform 和 output_transform 是一对逆操作，可能共享跨组件状态（如 means/stdev），需正确声明 provides/consumes",
    "embedding 只负责视图变换和 token 内编码，不做跨 token 交互；跨 token 依赖放在 encoder",
]