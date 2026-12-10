import torch
import torch.nn as nn


class last_value_addback(nn.Module):
    """把 NLinear 的平移项 seq_last 加回预测，恢复原始量纲。

    输入 x: (B, H, C) 为线性层输出的增量预测；
    平移项 seq_last: (B, 1, C) 由上游组件通过 set_last 传入（或直接赋值 self.last）。
    输出: (B, H, C)。

    说明：
    - 平移项是运行时数据（依赖输入窗口），不是可学习参数，因此不注册为
      parameter；但为支持 .to(device)/多卡复制，注册为 persistent=False 的
      buffer（不进入 state_dict，避免与原模型 state_dict 冲突）。
    - forward 内消费后立即清理，避免跨 batch 陈旧状态。
    """

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        # 非持久 buffer：随模块迁移设备，但不写入 state_dict
        self.register_buffer("last", None, persistent=False)

    def set_last(self, seq_last):
        # seq_last: (B, 1, C)，来自输入窗口最后一步
        if seq_last is not None:
            if seq_last.dim() != 3 or seq_last.size(1) != 1:
                raise ValueError(
                    "last_value_addback: seq_last 形状应为 (B, 1, C)，实际为 {}".format(
                        tuple(seq_last.shape)
                    )
                )
        self.last = seq_last

    def forward(self, x):
        # x: (B, H, C)
        if x.dim() != 3:
            raise ValueError(
                "last_value_addback: 输入 x 形状应为 (B, H, C)，实际为 {}".format(
                    tuple(x.shape)
                )
            )
        last = self.last
        if last is None:
            raise RuntimeError(
                "last_value_addback: 平移项未设置，请先调用 set_last(seq_last) "
                "或赋值 self.last。"
            )
        if last.dim() != 3 or last.size(1) != 1 or last.size(0) != x.size(0) \
                or last.size(2) != x.size(2):
            raise ValueError(
                "last_value_addback: 平移项形状 {} 与输入 x 形状 {} 不兼容"
                "（期望 (B, 1, C) 与 (B, H, C) 匹配）".format(
                    tuple(last.shape), tuple(x.shape)
                )
            )
        out = x + last
        # 消费后清理，避免跨 batch 陈旧状态
        self.last = None
        return out
