import torch
from torch import nn

class NoOpDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        # Pure passthrough, no learned parameters
        return x
