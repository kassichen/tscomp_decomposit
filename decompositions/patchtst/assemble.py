"""通用装配器：按 forwardMappings 把组件实例 + glue 串成完整模型 f_c。

AssembledModel.forward 遍历 forwardMappings：
  - 组件段：调用对应组件实例
  - glue 段：执行 op（permute / reshape）
reshape 里的符号 dims（B/C/Np/d/H/L）用 configs 解析成具体值。
"""

import torch
import torch.nn as nn

# 符号维度 → configs 里的取值
_SYMBOLS = {
    "C": "enc_in",
    "d": "d_model",
    "H": "pred_len",
    "L": "seq_len",
}


def _patch_num(configs) -> int:
    return int((configs.seq_len - configs.patch_len) / configs.stride + 2)


class AssembledModel(nn.Module):
    """按 forwardMappings 顺序装配的模型（论文 Eq. 7 配置 c 的通用版）。"""

    def __init__(self, instances: dict, forward_mappings: list, configs):
        super().__init__()
        self.configs = configs
        self.forward_mappings = forward_mappings
        # 跨段状态总线：{状态名: 值}，每段 forward 前重置
        self._state: dict = {}
        # 组件实例挂成子模块（dict 名 = 组件名）
        for name, inst in instances.items():
            if inst is not None:
                setattr(self, name, inst)

    def _component(self, name):
        return getattr(self, name)

    def _resolve_shape(self, symbols: list, x: torch.Tensor) -> list:
        """把 reshape 的符号 shape 解析成具体 int（B 从 x 派生，其余查 configs）。"""
        known = {k: getattr(self.configs, v) for k, v in _SYMBOLS.items()}
        known["Np"] = _patch_num(self.configs)
        out = []
        for s in symbols:
            if isinstance(s, int):
                out.append(s)
            elif isinstance(s, str) and s.lstrip("-").isdigit():
                # 字符串形式的整数（LLM 可能把 -1/128 输出成 "-1"/"128"）
                out.append(int(s))
            elif s == "B":
                # 通道独立：x 首维是 B*C，B = 首维 / C
                out.append(x.shape[0] // self.configs.enc_in)
            elif s == "B*C":
                out.append(x.shape[0])
            elif s in known:
                out.append(known[s])
            else:
                raise ValueError(f"未知 reshape 符号: {s}")
        return out

    def _apply_glue(self, op_list: list, x: torch.Tensor) -> torch.Tensor:
        for op in op_list:
            kind = op.get("op")
            if kind == "permute":
                x = x.permute(*op["dims"])
            elif kind == "reshape":
                shape = self._resolve_shape(op["shape"], x)
                x = x.reshape(*shape)
            else:
                raise ValueError(f"未知 glue 操作: {op}")
        return x

    def forward(self, x):
        self._state = {}          # 每次前向重置，避免上一个 batch 的统计量污染
        for m in self.forward_mappings:
            if m.component is not None:
                inst = self._component(m.component)
                # 注入：本段需要、由更早段提供的跨组件状态（如 norm 的 means/stdev）
                for key in getattr(m, "consumes", None) or ():
                    if key not in self._state:
                        raise RuntimeError(
                            f"段 '{m.segment}'（组件 {m.component}）需要状态 '{key}'，"
                            f"但没有更早的段提供它")
                    setattr(inst, key, self._state[key])
                out = inst(x)
                # 组件 forward 可能返回 tuple（如 (x, attns) / (x, n_vars)），取首个张量
                x = out[0] if isinstance(out, tuple) else out
                # 导出：本段产生的跨组件状态
                for key in getattr(m, "provides", None) or ():
                    if not hasattr(inst, key):
                        raise RuntimeError(
                            f"段 '{m.segment}'（组件 {m.component}）声明提供状态 '{key}'，"
                            f"但实例上没有同名属性")
                    self._state[key] = getattr(inst, key)
            else:
                x = self._apply_glue(m.op or [], x)
        return x


def assemble(instances: dict, forward_mappings: list, configs) -> AssembledModel:
    """工厂函数：构造装配模型。"""
    return AssembledModel(instances, forward_mappings, configs)
