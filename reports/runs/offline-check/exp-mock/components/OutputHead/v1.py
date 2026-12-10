"""Output Head 组件 —— 槽位：output_head（FlattenHead）。

对齐原模型 models/PatchTST.py:FlattenHead。保持子模块命名
（flatten / linear / dropout），使原模型 `head.*` 权重经前缀重映射直接加载。
"""

import torch.nn as nn


class OutputHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        # x: (B, C, d_model, patch_num)
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x
