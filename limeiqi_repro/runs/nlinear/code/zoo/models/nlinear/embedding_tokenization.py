import torch.nn as nn

class EmbeddingTokenization(nn.Module):
    """NLinear 无 embedding/tokenization，恒等透传。"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
