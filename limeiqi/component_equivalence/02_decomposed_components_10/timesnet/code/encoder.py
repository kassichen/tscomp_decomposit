import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionBlockV1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6):
        super().__init__()
        kernels = []
        for index in range(num_kernels):
            kernels.append(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=2 * index + 1, padding=index
                )
            )
        self.kernels = nn.ModuleList(kernels)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out', nonlinearity='relu'
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        outputs = [kernel(x) for kernel in self.kernels]
        return torch.stack(outputs, dim=-1).mean(-1)


def fft_for_period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    # A zero frequency index would otherwise cause a division by zero.
    # The clamp is inactive for the normal non-zero selected frequencies.
    period = np.maximum(x.shape[1] // top_list, 1)
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        self.conv = nn.Sequential(
            InceptionBlockV1(
                configs.d_model, configs.d_ff,
                num_kernels=configs.num_kernels
            ),
            nn.GELU(),
            InceptionBlockV1(
                configs.d_ff, configs.d_model,
                num_kernels=configs.num_kernels
            )
        )

    def forward(self, x):
        batch_size, sequence_length, variable_count = x.size()
        period_list, period_weight = fft_for_period(x, self.k)
        branch_outputs = []

        for index in range(self.k):
            period = int(period_list[index])
            target_length = self.seq_len + self.pred_len
            if target_length % period != 0:
                length = ((target_length // period) + 1) * period
                padding = torch.zeros(
                    (batch_size, length - target_length, variable_count),
                    dtype=x.dtype, device=x.device
                )
                branch = torch.cat([x, padding], dim=1)
            else:
                length = target_length
                branch = x

            # [B,T,N] -> [B,N,T/p,p] period grid.
            branch = branch.reshape(
                batch_size, length // period, period, variable_count
            ).permute(0, 3, 1, 2).contiguous()
            branch = self.conv(branch)

            # [B,N,T/p,p] -> [B,T,N].
            branch = branch.permute(0, 2, 3, 1).reshape(
                batch_size, -1, variable_count
            )
            branch_outputs.append(branch[:, :target_length, :])

        stacked = torch.stack(branch_outputs, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(
            1, sequence_length, variable_count, 1
        )
        output = torch.sum(stacked * period_weight, dim=-1)
        return output + x


class Encoder(nn.Module):
    '''FFT period discovery and multi-scale 2-D convolution encoder.'''

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.blocks = nn.ModuleList([
            TimesBlock(configs) for _ in range(configs.e_layers)
        ])
        self.layer_norm = nn.LayerNorm(configs.d_model)

    def forward(self, x):
        output = x
        for block in self.blocks:
            output = self.layer_norm(block(output))
        return output
