"""PatchTST 拆解实验的统一配置。

用较小的 d_model/e_layers 以快速跑通数值等价验证；
shape 语义与官方 ETTh1 配置一致（seq_len=96, enc_in=7, patch_len=16, stride=8）。
"""

from types import SimpleNamespace


def build_config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=96,
        pred_len=96,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=128,
        d_ff=256,
        e_layers=2,
        n_heads=4,
        factor=3,
        dropout=0.1,
        activation="gelu",
        num_class=4,          # 仅 classification 任务用到
        patch_len=16,
        stride=8,
    )
