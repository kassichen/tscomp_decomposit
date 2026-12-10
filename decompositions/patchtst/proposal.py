"""PatchTST 的 Decomposition Proposal（阶段一 Agentplan 的确定性产出）。

把 models/PatchTST.py:Model.forecast 的 forward 段映射到功能槽位：
  - 内联 mean/std 标准化        -> Normalization 组件（normalization + reverse_norm 槽位）
  - Series Patching + Encoding  -> Tokenization 组件（embedding 槽位）
  - CI Self-Attention Encoder   -> Backbone 组件（backbone 槽位，固定装配）
  - FlattenHead                 -> OutputHead 组件（output_head 槽位）

Channel-Independent 在本实现里由 glue（permute + reshape 成 B*C）达成，
无学习参数，按粒度规则不拆为组件，记入 proposal.glue。
"""

from framework.artifacts import Evidence, Proposal, ProposedComponent


def build_evidence() -> Evidence:
    return Evidence(
        model="PatchTST",
        source_files=[
            "models/PatchTST.py",
            "layers/Embed.py",
            "layers/Transformer_EncDec.py",
            "layers/SelfAttention_Family.py",
        ],
        mechanisms=[
            "RevIN-style normalization (inline mean/std, no affine)",
            "Series patching + linear value embedding + positional embedding",
            "Channel-independent self-attention encoder (FullAttention, LayerNorm, FFN)",
            "Flatten head (flatten + linear -> target_window)",
        ],
        notes="PatchTST 的 channel-independence 由 reshape(B*C) 结构性实现，非学习模块。",
    )


def build_proposal() -> Proposal:
    return Proposal(
        model="PatchTST",
        components=[
            ProposedComponent(
                name="Normalization",
                slot="normalization",
                role="implement-new",
                source="models/PatchTST.py:Model.forecast L83-88 (norm) / L109-112 (denorm)",
                contract="(B,L,C)->(B,L,C)",
                mechanism="RevIN 无 affine：减均值、除 sqrt(var+1e-5)；反向（B,H,C)->(B,H,C) 乘 stdev 加 means",
            ),
            ProposedComponent(
                name="Tokenization",
                slot="embedding",
                role="implement-new",
                source="layers/Embed.py:PatchEmbedding",
                contract="(B,C,L)->(B*C,Np,d)",
                mechanism="Series Patching + value/position embedding + dropout",
            ),
            ProposedComponent(
                name="Backbone",
                slot="backbone",
                role="implement-new",
                source="layers/Transformer_EncDec.py:Encoder + SelfAttention_Family.py",
                contract="(B*C,Np,d)->(B*C,Np,d)",
                mechanism="Channel-Independent Self-Attention Encoder",
            ),
            ProposedComponent(
                name="OutputHead",
                slot="output_head",
                role="implement-new",
                source="models/PatchTST.py:FlattenHead",
                contract="(B,C,d,Np)->(B,C,H)",
                mechanism="Flatten + Linear -> target_window",
            ),
        ],
        glue=[
            "permute (B,L,C)->(B,C,L)",
            "reshape (B*C,Np,d)->(B,C,Np,d) + permute ->(B,C,d,Np)  [channel-independent 重排]",
            "permute (B,C,H)->(B,H,C)",
        ],
    )
