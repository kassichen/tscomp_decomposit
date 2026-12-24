import torch.nn as nn


class DecoderNoOpComponent(nn.Module):
    """Identity-only placeholder for the decoder slot.

    iTransformer has no explicit Decoder, DecoderLayer, or cross-attention in
    its forward path. The method is an exact tensor pass-through, but normal
    assembly bypasses it rather than inserting an unnecessary operation.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x
