import torch
import torch.nn as nn
import torch.nn.functional as F


class input_projection(nn.Module):
    """对每个通道独立地将长度 L 的输入窗口线性投影到隐层维度 32。"""

    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)

    def forward(self, x):
        # x: (B*C, L) -> (B*C, 1, 32)
        h = self.fc1(x)
        h = F.gelu(h)
        return h.unsqueeze(1)
