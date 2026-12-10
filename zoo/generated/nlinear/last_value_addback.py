import torch
import torch.nn as nn


class last_value_addback(nn.Module):
    """把 NLinear 的平移项 seq_last 加回预测，恢复原始量纲。

    输入 x: (B, H, C) 为线性层输出的增量预测；
    平移项 seq_last: (B, 1, C) 由上游组件通过 set_last 注入（或直接赋值 self.last）。
    输出: (B, H, C)。

    说明：
    - 平移项是运行时数据（依赖输入窗口），不是可学习参数，因此不注册为
      parameter，也不注册为 buffer（避免 state_dict 冲突与 buffer 赋值语义问题），
      仅作为普通属性保存。
    - forward 不消费/清理 self.last，允许同一 batch 内多次前向复用。
    - 若未显式设置平移项，则抛出明确错误，避免静默退化为恒等映射而掩盖机制缺失。
    - 不做 dtype/device 强制转换，保持平移项原始精度与设备，符合量纲恢复语义。
    """

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.last = None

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
                "last_value_addback: 平移项 seq_last 未设置，请先调用 set_last(seq_last) "
                "注入输入窗口最后一步的值 (B, 1, C)"
            )
        if last.dim() != 3 or last.size(1) != 1 or last.size(0) != x.size(0) \
                or last.size(2) != x.size(2):
            raise ValueError(
                "last_value_addback: 平移项形状 {} 与输入 x 形状 {} 不兼容"
                "（期望 (B, 1, C) 与 (B, H, C) 匹配）".format(
                    tuple(last.shape), tuple(x.shape)
                )
            )
        return x + last
