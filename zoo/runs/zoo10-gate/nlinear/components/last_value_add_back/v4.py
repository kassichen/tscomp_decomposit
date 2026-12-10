import torch
import torch.nn as nn


class last_value_add_back(nn.Module):
    """把 NLinear 的平移项（窗口最后一步的值）加回预测结果，恢复原始量级。

    输入 x: (B, H, C) 的预测增量；输出 (B, H, C)。
    平移项来源优先级：
      1) 上游组件通过 set_last(last) 显式注入；
      2) 若未注入，则从 configs 读取（configs.last / configs.seq_last）；
      3) 若仍无，则退化为恒等映射（不改变形状），保证可独立前向。

    平移项支持形状：(C,)、(1,C)、(B,C)、(1,1,C)、(B,1,C)、(B,H,C)，
    统一广播到 (B,H,C) 后相加。

    本组件无可训练参数，state_dict 为空（不注册任何 buffer），
    平移项仅作为普通属性保存，避免引入未声明的额外 key。
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None
        cfg_last = None
        if configs is not None:
            for name in ("last", "seq_last"):
                if hasattr(configs, name):
                    cfg_last = getattr(configs, name)
                    break
        if cfg_last is not None:
            self.set_last(cfg_last)

    def set_last(self, last):
        """注入平移项。支持 (C,)/(1,C)/(B,C)/(1,1,C)/(B,1,C)/(B,H,C)。"""
        if last is None:
            self.last = None
            return
        if not torch.is_tensor(last):
            last = torch.as_tensor(last)
        self.last = last.detach()

    def _resolve_last(self, x):
        return self.last

    def forward(self, x):
        last = self._resolve_last(x)
        if last is None:
            return x
        last = last.to(device=x.device, dtype=x.dtype)

        B, H, C = x.shape

        # 统一整理为可广播到 (B,H,C) 的形状
        if last.dim() == 1:
            # (C,) -> (1,1,C)
            if last.shape[0] != C:
                raise ValueError(
                    f"last_value_add_back: 平移项形状 {tuple(last.shape)} 与输入通道数 {C} 不匹配"
                )
            last = last.view(1, 1, C)
        elif last.dim() == 2:
            # (B,C) 或 (1,C) -> (B,1,C) / (1,1,C)
            if last.shape[1] != C:
                raise ValueError(
                    f"last_value_add_back: 平移项形状 {tuple(last.shape)} 与输入通道数 {C} 不匹配"
                )
            if last.shape[0] not in (1, B):
                raise ValueError(
                    f"last_value_add_back: 平移项 batch 维 {last.shape[0]} 与输入 batch {B} 不匹配"
                )
            last = last.unsqueeze(1)
        elif last.dim() == 3:
            # (B,1,C) / (1,1,C) / (B,H,C) / (1,H,C)
            if last.shape[2] != C:
                raise ValueError(
                    f"last_value_add_back: 平移项形状 {tuple(last.shape)} 与输入通道数 {C} 不匹配"
                )
            if last.shape[0] not in (1, B):
                raise ValueError(
                    f"last_value_add_back: 平移项 batch 维 {last.shape[0]} 与输入 batch {B} 不匹配"
                )
            if last.shape[1] not in (1, H):
                raise ValueError(
                    f"last_value_add_back: 平移项时间维 {last.shape[1]} 与输入长度 {H} 不匹配"
                )
        else:
            raise ValueError(
                f"last_value_add_back: 不支持的平移项维度 {last.dim()}，形状 {tuple(last.shape)}"
            )

        return x + last
