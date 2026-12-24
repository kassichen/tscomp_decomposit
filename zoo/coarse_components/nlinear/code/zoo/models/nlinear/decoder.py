import torch.nn as nn

class Decoder(nn.Module):
    """NLinear 无 decoder，恒等透传。"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
