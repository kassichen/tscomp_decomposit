import torch
import torch.nn as nn


class variable_self_attention_encoder(nn.Module):
    """变量间自注意力编码器：在变量 token 之间做多头自注意力 + FFN + 残差/LayerNorm。

    输入/输出形状均为 (B, C, d)。内部使用 nn.TransformerEncoder，
    参数命名与形状与原模型 ITRANSFORMER.encoder 完全对齐。
    """

    def __init__(self, configs):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model,
            nhead=configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation=configs.activation,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        # x: (B, C, d) -> (B, C, d)
        return self.encoder(x)
