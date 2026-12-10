import torch
import torch.nn as nn


class last_value_add_back(nn.Module):
    """把 NLinear 的平移项（窗口最后一步的值）加回预测结果，恢复原始量级。

    输入 x: (B, H, C) 的预测增量；输出 (B, H, C)。
    平移项来源优先级：
      1) 上游组件通过 set_last(last) 显式注入（形状 (B,1,C) 或 (B,C)）；
      2) 若未注入，则从 configs 读取（configs.last / configs.seq_last）；
      3) 若仍无，则退化为恒等映射（不改变形状），保证可独立前向。
    注入的平移项同时注册为 buffer（self._last_buf），便于跨设备迁移与保存加载。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None
        # 注册一个空 buffer 占位，便于 state_dict 保存/加载平移项
        self.register_buffer("_last_buf", torch.empty(0), persistent=True)
        # 从 configs 读取可能的平移项（对接上游 NLinear 的 seq_last）
        cfg_last = None
        if configs is not None:
            for name in ("last", "seq_last"):
                if hasattr(configs, name):
                    cfg_last = getattr(configs, name)
                    break
        if cfg_last is not None:
            self.set_last(cfg_last)

    def set_last(self, last):
        """注入平移项，形状 (B,1,C) 或 (B,C)。"""
        if last is None:
            self.last = None
            self._last_buf = torch.empty(0)
            return
        if not torch.is_tensor(last):
            last = torch.as_tensor(last)
        self.last = last
        self._last_buf = last.detach().clone()

    def _resolve_last(self, x):
        last = self.last
        if last is None and self._last_buf.numel() > 0:
            last = self._last_buf
        return last

    def forward(self, x):
        last = self._resolve_last(x)
        if last is None:
            return x
        # 对齐设备与 dtype
        last = last.to(device=x.device, dtype=x.dtype)
        # 形状校验与显式扩展
        if last.dim() == 2:
            # (B, C) -> (B, 1, C)
            last = last.unsqueeze(1)
        if last.dim() != 3:
            raise ValueError(
                f"last_value_add_back: 平移项形状应为 (B,1,C) 或 (B,C)，实际 {tuple(last.shape)}"
            )
        if last.shape[0] != x.shape[0] or last.shape[2] != x.shape[2]:
            raise ValueError(
                f"last_value_add_back: 平移项形状 {tuple(last.shape)} 与输入 {tuple(x.shape)} 不匹配"
            )
        if last.shape[1] != 1:
            raise ValueError(
                f"last_value_add_back: 平移项第二维应为 1，实际 {last.shape[1]}"
            )
        # 显式扩展到 (B, H, C)
        last = last.expand(x.shape[0], x.shape[1], x.shape[2])
        return x + last
