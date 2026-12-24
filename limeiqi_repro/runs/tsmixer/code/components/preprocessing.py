import torch.nn as nn

class Preprocessing(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
