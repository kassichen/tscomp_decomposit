import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, enc_in, seq_len, hidden_dims, hidden_layers, output_dim, kernel_size=3):
        super().__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.series_conv = nn.Conv1d(
            in_channels=seq_len,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            padding_mode='circular',
            bias=False,
        )
        layers = [nn.Linear(2 * enc_in, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU()]
        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def forward(self, x, stats):
        # x: [B, S, E], stats: [B, 1, E]
        batch_size = x.shape[0]
        x = self.series_conv(x)
        x = torch.cat([x, stats], dim=1)
        x = x.view(batch_size, -1)
        return self.backbone(x)


class Preprocessing(nn.Module):
    """Task-specific normalization, statistics, tau/delta estimation and forecast input construction."""

    def __init__(self, enc_in, seq_len, label_len, pred_len, hidden_dims, hidden_layers):
        super().__init__()
        self.label_len = label_len
        self.pred_len = pred_len
        self.tau_learner = Projector(
            enc_in=enc_in,
            seq_len=seq_len,
            hidden_dims=hidden_dims,
            hidden_layers=hidden_layers,
            output_dim=1,
        )
        self.delta_learner = Projector(
            enc_in=enc_in,
            seq_len=seq_len,
            hidden_dims=hidden_dims,
            hidden_layers=hidden_layers,
            output_dim=seq_len,
        )

    def forward(self, x_enc, task_name, x_dec=None, mask=None):
        x_raw = x_enc.clone().detach()

        if task_name == 'imputation':
            mean_enc = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
            mean_enc = mean_enc.unsqueeze(1).detach()
            x_norm = x_enc - mean_enc
            x_norm = x_norm.masked_fill(mask == 0, 0)
            std_enc = torch.sqrt(
                torch.sum(x_norm * x_norm, dim=1)
                / torch.sum(mask == 1, dim=1)
                + 1e-5
            )
            std_enc = std_enc.unsqueeze(1).detach()
            x_norm = x_norm / std_enc
            encoder_input = x_norm
        else:
            mean_enc = x_enc.mean(1, keepdim=True).detach()
            if task_name == 'classification':
                std_enc = torch.sqrt(
                    torch.var(x_enc - mean_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
                ).detach()
                encoder_input = x_enc
            else:
                x_norm = x_enc - mean_enc
                std_enc = torch.sqrt(
                    torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5
                ).detach()
                encoder_input = x_norm / std_enc

        tau = self.tau_learner(x_raw, std_enc)
        tau = torch.clamp(tau, max=80.0).exp()
        delta = self.delta_learner(x_raw, mean_enc)

        x_dec_new = None
        if task_name in ('long_term_forecast', 'short_term_forecast'):
            if x_dec is None:
                raise ValueError('x_dec is required for forecast tasks')
            history = encoder_input[:, -self.label_len:, :]
            future = torch.zeros_like(x_dec[:, -self.pred_len:, :])
            x_dec_new = torch.cat([history, future], dim=1).to(encoder_input.device).clone()

        return {
            'x_enc': encoder_input,
            'x_raw': x_raw,
            'mean_enc': mean_enc,
            'std_enc': std_enc,
            'tau': tau,
            'delta': delta,
            'x_dec_new': x_dec_new,
        }
