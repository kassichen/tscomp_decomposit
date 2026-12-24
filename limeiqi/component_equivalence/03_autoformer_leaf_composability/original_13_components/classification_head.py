"""Autoformer classification output head.

Source: Autoformer.py Model.classification.
Input: encoder_hidden (B,L,d_model), x_mark_enc (B,L) padding mask.
Output: logits (B,num_class).
Adapter: reshape only, as in the original classification branch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    def __init__(self,d_model,seq_len,num_class,dropout=0.1,**kwargs):
        super().__init__(); self.seq_len=seq_len; self.act=F.gelu; self.dropout=nn.Dropout(dropout); self.projection=nn.Linear(d_model*seq_len,num_class)
    def forward(self,encoder_hidden,x_mark_enc):
        output=self.act(encoder_hidden); output=self.dropout(output); output=output*x_mark_enc.unsqueeze(-1); output=output.reshape(output.shape[0],-1); return self.projection(output)
