import torch
import torch.nn as nn


class output_projection(nn.Module):
    """共享全连接层：把隐层 (B*C, d) 映射为 H 步预测 (B*C, H)。"""

    def __init__(self, configs):
        super().__init__()
        self.fc2 = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        # x: (B*C, d) -> (B*C, H)
        return self.fc2(x)
