"""PatchTST 拆解出的机制组件（Component Implementation 阶段产物）。

每个组件 = 一个独立机制，映射到固定功能槽位；内部子模块命名与原模型保持一致，
使原模型 state_dict 可经权重映射表直接加载（论文 §5.1 建议的保真做法）。
"""

from .normalization import Normalization
from .tokenization import Tokenization
from .backbone import Backbone
from .output_head import OutputHead

__all__ = ["Normalization", "Tokenization", "Backbone", "OutputHead"]
