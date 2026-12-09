"""PatchTST 的 LLM 阶段一接线：读源码 + 构建 LLMDecompositionProposal。

把「喂给 agent 的源文件」集中在这里；换模型时改 SOURCE_PATHS 即可。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # TSCOMP_decomposer
SOURCE_DIR = HERE / "source_model"   # 本地源模型副本（不跨项目）
for p in (str(ROOT), str(HERE), str(SOURCE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework.llm_stage1 import LLMDecompositionProposal  # noqa: E402

SOURCE_PATHS = [
    "models/PatchTST.py",
    "layers/Embed.py",
    "layers/Transformer_EncDec.py",
    "layers/SelfAttention_Family.py",
]


def read_source_files() -> dict[str, str]:
    """读 SOURCE_PATHS 里每个源文件的全文，返回 {文件路径: 内容}。

    这是 agent 的「阅读材料」：拼进阶段一 explore/propose 与阶段二 implement 的 prompt，
    LLM 据此识别机制、划分组件、生成代码。换模型时改 SOURCE_PATHS 即可。
    """
    return {p: (SOURCE_DIR / p).read_text(encoding="utf-8") for p in SOURCE_PATHS}


def build_patchtst_llm_proposal(llm, rp: int = 3) -> LLMDecompositionProposal:
    return LLMDecompositionProposal(
        llm=llm,
        source_files=read_source_files(),
        model_name="PatchTST",
        rp=rp,
    )
