import torch.nn as nn


class Decoder(nn.Module):
    '''Explicit no-op slot. TIMEsNet has no autoregressive decoder.'''

    def forward(self, x):
        return x
