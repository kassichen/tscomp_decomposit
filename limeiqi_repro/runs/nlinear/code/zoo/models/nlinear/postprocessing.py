import torch.nn as nn

class Postprocessing(nn.Module):
    """加回之前减去的最后一个时间步的值，恢复趋势分量。"""
    def __init__(self):
        super().__init__()

    def forward(self, y, seq_last):
        # y: (B, H, C), seq_last: (B, 1, C)
        return y + seq_last  # (B, H, C)
