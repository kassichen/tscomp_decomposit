"""Autoformer convolutional feed-forward block.

Source: layers/Autoformer_EncDec.py, EncoderLayer and DecoderLayer conv1/conv2 path.
Input: x (B,L,d_model). Output: (B,L,d_model).
Adapter: internal transpose/permute only for Conv1d layout.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvFeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.1, activation='relu', **kwargs):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x):
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 2))
        return y
