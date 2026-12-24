import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len

        if self.task_name in ("long_term_forecast", "short_term_forecast"):
            self.predict_layers = nn.ModuleList(
                [
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.pred_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )

            if configs.channel_independence:
                self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(
                    configs.d_model, configs.c_out, bias=True
                )
                self.out_res_layers = nn.ModuleList(
                    [
                        nn.Linear(
                            configs.seq_len // (configs.down_sampling_window ** i),
                            configs.seq_len // (configs.down_sampling_window ** i),
                        )
                        for i in range(configs.down_sampling_layers + 1)
                    ]
                )
                self.regression_layers = nn.ModuleList(
                    [
                        nn.Linear(
                            configs.seq_len // (configs.down_sampling_window ** i),
                            configs.pred_len,
                        )
                        for i in range(configs.down_sampling_layers + 1)
                    ]
                )

        if self.task_name in ("imputation", "anomaly_detection"):
            if configs.channel_independence:
                self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(
                    configs.d_model, configs.c_out, bias=True
                )

        if self.task_name == "classification":
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class
            )

    def out_projection(self, dec_out, index, out_res):
        dec_out = self.projection_layer(dec_out)
        out_res = out_res.permute(0, 2, 1)
        out_res = self.out_res_layers[index](out_res)
        out_res = self.regression_layers[index](out_res).permute(0, 2, 1)
        return dec_out + out_res

    def _forecast(self, state, enc_out_list, denormalize):
        dec_out_list = []
        batch_size = state["batch_size"]

        if self.configs.channel_independence:
            for index, enc_out in enumerate(enc_out_list):
                dec_out = self.predict_layers[index](
                    enc_out.permute(0, 2, 1)
                ).permute(0, 2, 1)
                dec_out = self.projection_layer(dec_out)
                dec_out = dec_out.reshape(
                    batch_size, self.configs.c_out, self.pred_len
                ).permute(0, 2, 1).contiguous()
                dec_out_list.append(dec_out)
        else:
            for index, enc_out, out_res in zip(
                range(len(enc_out_list)), enc_out_list, state["trends"]
            ):
                dec_out = self.predict_layers[index](
                    enc_out.permute(0, 2, 1)
                ).permute(0, 2, 1)
                dec_out = self.out_projection(dec_out, index, out_res)
                dec_out_list.append(dec_out)

        dec_out = torch.stack(dec_out_list, dim=-1).sum(-1)
        return denormalize(dec_out, 0)

    def _classification(self, state, enc_out_list):
        enc_out = enc_out_list[0]
        output = self.act(enc_out)
        output = self.dropout(output)
        output = output * state["original_mark"].unsqueeze(-1)
        output = output.reshape(output.shape[0], -1)
        return self.projection(output)

    def _anomaly_detection(self, state, enc_out_list, denormalize):
        batch_size = state["batch_size"]
        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(
            batch_size, self.configs.c_out, -1
        ).permute(0, 2, 1).contiguous()
        return denormalize(dec_out, 0)

    def _imputation(self, state, enc_out_list):
        batch_size = state["batch_size"]
        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(
            batch_size, self.configs.c_out, -1
        ).permute(0, 2, 1).contiguous()

        means = state["mask_means"]
        stdev = state["mask_stdev"]
        length = dec_out.size(1)
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, length, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, length, 1)
        return dec_out

    def forward(self, state, enc_out_list, denormalize=None):
        if self.task_name in ("long_term_forecast", "short_term_forecast"):
            if denormalize is None:
                raise ValueError("forecast requires the preprocessing denormalizer")
            return self._forecast(state, enc_out_list, denormalize)
        if self.task_name == "classification":
            return self._classification(state, enc_out_list)
        if self.task_name == "anomaly_detection":
            if denormalize is None:
                raise ValueError("anomaly_detection requires the preprocessing denormalizer")
            return self._anomaly_detection(state, enc_out_list, denormalize)
        if self.task_name == "imputation":
            return self._imputation(state, enc_out_list)
        raise ValueError("Other tasks implemented yet")
