"""Autoformer dual-branch forecast reconstruction.

Source: Autoformer.py, Model.forecast final addition and Model.forward future slice.
Input: seasonal_part and accumulated_trend, each (B,L,c_out).
Output: forecast (B,pred_len,c_out).
No adapter is used beyond the prescribed time slice.
"""
import torch
import torch.nn as nn


class DualBranchReconstruction(nn.Module):
    def __init__(self,pred_len,**kwargs):
        super().__init__(); self.pred_len=pred_len
    def forward(self,seasonal_part,accumulated_trend):
        output=seasonal_part+accumulated_trend
        return output[:,-self.pred_len:,:]
