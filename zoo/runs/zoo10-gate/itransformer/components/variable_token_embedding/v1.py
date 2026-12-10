import torch
import torch.nn as nn


class variable_token_embedding(nn.Module):
    """变量倒置分词：把每个变量的整条 L 维历史序列当作一个 token，
    用 Linear(seq_len -> d_model) 映射为 d 维变量 token。

    输入: (B, L, C)  ->  输出: (B, C, d)
    """

    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.seq_len, configs.d_model)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)   # (B, C, L)  变量当 token
        h = self.embed(h)        # (B, C, d)
        return h
