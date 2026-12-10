import torch
import torch.nn as nn
import torch.nn.functional as F


class gelu_activation(nn.Module):
    """GELU activation applied element-wise to the hidden representation."""

    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        return F.gelu(x)
