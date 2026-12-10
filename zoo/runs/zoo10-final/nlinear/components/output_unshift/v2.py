import torch
import torch.nn as nn


class output_unshift(nn.Module):
    """把预测增量加回窗口最后值，恢复原始量纲。

    输入: (B, H, C) 预测增量
    输出: (B, H, C) 恢复量纲后的预测

    上游组件需在 forward 之前通过 set_last() 或直接赋值 self.last 提供
    窗口最后值，形状为 (B, 1, C) 或 (B, C)。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def set_last(self, last):
        """设置窗口最后值，接受 (B, 1, C) 或 (B, C)，统一存为 (B, 1, C)。"""
        if last is None:
            self.last = None
            return
        if not torch.is_tensor(last):
            raise TypeError("last must be a torch.Tensor, got %r" % type(last))
        if last.dim() == 2:
            last = last.unsqueeze(1)
        if last.dim() != 3 or last.size(1) != 1:
            raise ValueError(
                "last must have shape (B, 1, C) or (B, C), got %s"
                % (tuple(last.shape),)
            )
        self.last = last

    def forward(self, x):
        if not torch.is_tensor(x):
            raise TypeError("x must be a torch.Tensor, got %r" % type(x))
        if x.dim() != 3:
            raise ValueError(
                "x must have shape (B, H, C), got %s" % (tuple(x.shape),)
            )
        if self.last is None:
            raise RuntimeError(
                "output_unshift.last is not set; upstream must provide the "
                "window last value before calling forward"
            )
        last = self.last
        if last.dim() == 2:
            last = last.unsqueeze(1)
        if last.dim() != 3 or last.size(1) != 1:
            raise ValueError(
                "last must have shape (B, 1, C) or (B, C), got %s"
                % (tuple(last.shape),)
            )
        if last.size(0) != x.size(0) or last.size(2) != x.size(2):
            raise ValueError(
                "last shape %s incompatible with x shape %s"
                % (tuple(last.shape), tuple(x.shape))
            )
        last = last.to(device=x.device, dtype=x.dtype)
        return x + last
