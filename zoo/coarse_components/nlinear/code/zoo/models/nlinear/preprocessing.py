import torch
import torch.nn as nn

class Preprocessing(nn.Module):
    """减去最后一个时间步的值，实现去趋势操作。"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, L, C)
        seq_last = x[:, -1:, :].detach()  # (B, 1, C)
        x_centered = x - seq_last         # (B, L, C)
        return x_centered, seq_last       # 返回两个值，seq_last 供后处理使用
