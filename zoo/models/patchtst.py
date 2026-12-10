"""PatchTST：直接复用 decompositions/patchtst/source_model 里的官方实现。

这里只做「按 zoo 统一配置重新实例化」，不改模型结构；拆解方案在 zoo/decomp/patchtst.py。
"""

import importlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "decompositions" / "patchtst" / "source_model"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

Model = importlib.import_module("models.PatchTST").Model
Transpose = importlib.import_module("models.PatchTST").Transpose
PatchEmbedding = importlib.import_module("layers.Embed").PatchEmbedding
PositionalEmbedding = importlib.import_module("layers.Embed").PositionalEmbedding
Encoder = importlib.import_module("layers.Transformer_EncDec").Encoder
EncoderLayer = importlib.import_module("layers.Transformer_EncDec").EncoderLayer
AttentionLayer = importlib.import_module("layers.SelfAttention_Family").AttentionLayer
FullAttention = importlib.import_module("layers.SelfAttention_Family").FullAttention


def build_model(configs):
    return Model(configs)
