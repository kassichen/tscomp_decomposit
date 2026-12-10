"""模型库统一配置：所有 zoo 模型共用同一份 configs 字段名。

这样阶段二的组件代码（`__init__(self, configs)`）与通用装配器都能用同一套
符号解析（C=enc_in、L=seq_len、H=pred_len、d=d_model），不必为每个模型改框架。
"""

from dataclasses import dataclass


@dataclass
class Configs:
    task_name: str = "long_term_forecast"
    seq_len: int = 96          # 输入窗口 L
    pred_len: int = 24         # 预测步长 H
    enc_in: int = 7            # 变量数 C

    d_model: int = 32          # 隐维 d
    d_ff: int = 64
    e_layers: int = 1
    n_heads: int = 4
    dropout: float = 0.0       # 等价检验必须在 eval 下确定，dropout 一律 0

    patch_len: int = 16
    stride: int = 8
    kernel_size: int = 25      # DLinear 移动平均窗口
    hidden: int = 32           # MLP / GRU / TSMixer 隐层
    factor: int = 1
    activation: str = "gelu"


def build():
    return Configs()
