import torch.nn as nn


class Decoder(nn.Module):
    """Explicit no-op slot for TIMEMIXER's non-existent decoder stage."""

    def __init__(self, configs=None):
        super().__init__()
        self.configs = configs

    def forward(self, x):
        return x
