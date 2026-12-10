"""功能槽位 schema（论文 Table 9 的 11 个功能槽位及其张量形状约束）与粒度规则（Plan Reviewer）。

组件 = 一个独立机制，映射到输入/输出形状固定的槽位；backbone 是固定装配槽位，
不拆、不新增；单个 reshape / permute / 线性层 / 纯形状变换不算组件。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    name: str            # 槽位注册名
    contract: str        # 张量形状约束：输入形状 -> 输出形状，如 "(B,L,C)->(B,L,C)"
    description: str
    is_backbone: bool = False

# 每个槽位 = 一个标准化装配接口：注册名 + 输入/输出张量形状 + 一句人读说明
# 形状只允许 B/C/L/Np/d/H（通道独立折叠写 B*C），说明性细节一律放 description
SLOTS: list[Slot] = [
    Slot("normalization",      "(B,L,C)->(B,L,C)",     "输入标准化：按窗口统计量缩放（RevIN / DishTS 等）"),
    Slot("feature_attention",  "(B,L,C)->(B,L,C)",     "特征维注意力：在通道之间加权，形状不变"),
    Slot("channel_adaptation", "(B,L,C)->(B*C,L)",     "通道依赖转通道独立：把 C 折进 batch 维"),
    Slot("decomposition",      "(B,L,C)->(B,L,C)",     "时序分解：输出趋势、季节两路，形状相同"),
    Slot("embedding",          "(B,L,C)->(B*C,Np,d)",  "tokenization / embedding：把 L 切成 Np 个 patch，每个映射到 d 维"),
    Slot("backbone",           "(B,Np,d)->(B,Np,d)",   "主干（固定装配槽位）；通道独立时 B 实为 B*C，形状不变", is_backbone=True),
    Slot("output_head",        "(B,Np,d)->(B,H,C)",    "输出头：每个通道映射出 H 步预测"),
    Slot("reverse_adaptation", "(B*C,H)->(B,H,C)",     "通道独立转回通道依赖：把折进 batch 的 C 展开"),
    Slot("attention_fusion",   "(B,L,C)->(B,L,C)",     "注意力/残差融合：两路同形状逐元素相加"),
    Slot("rag_fusion",         "(B,L,C)->(B,L,C)",     "检索融合：外部检索结果参与，输出形状不变"),
    Slot("reverse_norm",       "(B,H,C)->(B,H,C)",     "反标准化：用输入窗口的 means/stdev 还原量纲"),
]

SLOT_BY_NAME = {s.name: s for s in SLOTS}

# Plan Reviewer 的粒度规则（论文 §8 / 附录）
GRANULARITY_RULES: list[str] = [
    "组件 = 一个独立机制；不把多个机制 / 完整 backbone / 一大段 forward 打包成一个组件",
    "不把单个 reshape / permute / 线性层 / 纯形状变换拆成组件",
    "agent 只往已有非 backbone 槽位加组件；backbone 固定装配、不拆、不新增槽位",
]
