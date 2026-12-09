"""功能槽位 schema（论文 Table 9 张量契约）与粒度规则（Plan Reviewer）。

组件 = 一个独立机制，映射到契约固定的槽位；backbone 是固定装配槽位，
不拆、不新增；单个 reshape / permute / 线性层 / 胶水不算组件。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    name: str            # 槽位注册名
    contract: str        # 张量契约，如 "(B,L,C)->(B,L,C)"
    description: str
    is_backbone: bool = False

# 每个槽位= 一个标准化的装配接口，槽位注册名，张量约束，按照论文11步装配骨架来
SLOTS: list[Slot] = [
    Slot("normalization",      "(B,L,C)->(B,L,C)",        "输入标准化（RevIN / DishTS 等）"),
    Slot("feature_attention",  "(B,L,C)->(B,L,C)",        "特征维注意力"),
    Slot("channel_adaptation", "CD<->CI",                 "通道依赖 <-> 通道独立 转换"),
    Slot("decomposition",      "(B,L,C)->trend+season",   "时序分解"),
    Slot("embedding",          "(B,L,C)->(B,L',d)",       "tokenization / embedding"),
    Slot("backbone",           "(B,L',d)->(B,L',d)",      "主干（固定装配槽位）", is_backbone=True),
    Slot("output_head",        "(B,L',d)->(B,H,C)",       "输出头"),
    Slot("reverse_adaptation", "CI->CD",                  "反向通道适配"),
    Slot("attention_fusion",   "residual",                "注意力融合 / 残差"),
    Slot("rag_fusion",         "retrieval",               "RAG 检索融合"),
    Slot("reverse_norm",       "(B,H,C)->(B,H,C)",        "反标准化"),
]

SLOT_BY_NAME = {s.name: s for s in SLOTS}

# Plan Reviewer 的粒度规则（论文 §8 / 附录）
GRANULARITY_RULES: list[str] = [
    "组件 = 一个独立机制；不把多个机制 / 完整 backbone / 一大段 forward 打包成一个组件",
    "不把单个 reshape / permute / 线性层 / 胶水拆成组件",
    "agent 只往已有非 backbone 槽位加组件；backbone 固定装配、不拆、不新增槽位",
]
