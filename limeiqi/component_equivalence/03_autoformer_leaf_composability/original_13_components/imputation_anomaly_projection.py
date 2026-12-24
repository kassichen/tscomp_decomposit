"""Autoformer imputation/anomaly output projection.

Source: Autoformer.py Model.imputation and Model.anomaly_detection projection.
Input: encoder_hidden (B,L,d_model). Output: (B,L,c_out).
No adapter is used.
"""
import torch
import torch.nn as nn


class ImputationAnomalyProjection(nn.Module):
    def __init__(self,d_model,c_out,**kwargs):
        super().__init__(); self.projection=nn.Linear(d_model,c_out,bias=True)
    def forward(self,encoder_hidden):
        return self.projection(encoder_hidden)
