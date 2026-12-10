"""TSMixer-lite 的参考拆解：时间混合 -> 特征混合 -> 输出头。

每一路混合都是「Linear -> GELU -> Linear + 残差」，作为独立机制各占一个槽位：
时间混合是 backbone，特征混合是 feature_attention。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo.runner import Seg

NAME = "TSMixer"
MODEL_MODULE = "zoo.models.tsmixer"
SOURCE = "zoo/models/tsmixer.py"


class TimeMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)
        self.fc2 = nn.Linear(configs.hidden, configs.seq_len)

    def forward(self, x):
        h = x.permute(0, 2, 1)                                  # (B, C, L)
        h = h + self.fc2(F.gelu(self.fc1(h)))
        return h.permute(0, 2, 1)


class FeatureMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.enc_in, configs.hidden)
        self.fc2 = nn.Linear(configs.hidden, configs.enc_in)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(x)))


class MixerHead(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)


COMPONENTS = {"TimeMixing": TimeMixing, "FeatureMixing": FeatureMixing,
              "MixerHead": MixerHead}

SEGMENTS = [
    Seg("time mixing", "backbone", "TimeMixing", "(B,L,C)->(B,L,C)"),
    Seg("feature mixing", "feature_attention", "FeatureMixing", "(B,L,C)->(B,L,C)"),
    Seg("output head", "output_head", "MixerHead", "(B,L,C)->(B,H,C)"),
]

WEIGHT_MAP = {
    "TimeMixing": {"time_fc1.weight": "fc1.weight", "time_fc1.bias": "fc1.bias",
                   "time_fc2.weight": "fc2.weight", "time_fc2.bias": "fc2.bias"},
    "FeatureMixing": {"feat_fc1.weight": "fc1.weight", "feat_fc1.bias": "fc1.bias",
                      "feat_fc2.weight": "fc2.weight", "feat_fc2.bias": "fc2.bias"},
    "MixerHead": {"head.weight": "linear.weight", "head.bias": "linear.bias"},
}

HOOKS = {}
