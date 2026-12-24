import torch.nn as nn

class Encoder(nn.Module):
    """单一线性层，将输入序列长度映射到预测长度。"""
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: (B, C, L)  permuted from (B, L, C)
        y = self.linear(x)  # (B, C, H)
        return y
