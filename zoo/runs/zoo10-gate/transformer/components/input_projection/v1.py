import torch
import torch.nn as nn


class input_projection(nn.Module):
    """逐时间步线性投影：把输入通道 C 混合映射到 d_model 维。

    输入:  (B, L, C)
    输出:  (B, L, d_model)
    """

    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)

    def forward(self, x):
        return self.embed(x)
