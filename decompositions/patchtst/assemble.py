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
    """按 forwardMappings 顺序装配的模型（论文 Eq. 7 配置 c 的通用版）。

    支持多参数 forward 签名：通过 input_keys 指定需要从 forward 参数中
    提取哪些输入传给第一个组件。后续组件/glue 段默认消费上一段的输出。
    """

    def __init__(self, instances: dict, forward_mappings: list, configs,
                 raw_input_keys: tuple[str, ...] = ("x",)):
        super().__init__()
        self.configs = configs
        self.forward_mappings = forward_mappings
        # 原始模型的 forward 参数名，如 ("x", "x_mark", "dec_inp", "y_mark", "batch_cycle")
        self.raw_input_keys = tuple(raw_input_keys)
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
        """执行 glue 段的张量操作序列。

        支持的 op：
          permute       : {"op":"permute","dims":[0,2,1]}
          transpose     : {"op":"transpose","dim0":1,"dim1":2}
          reshape       : {"op":"reshape","shape":["B","C","Np","d"]}
          unsqueeze     : {"op":"unsqueeze","dim":-1}
          squeeze       : {"op":"squeeze","dim":-1}
          expand        : {"op":"expand","shape":["B","C","H"]}
          cat           : {"op":"cat","dims":[1,3]}   # 在 dim=1 上拼接张量列表
          chunk         : {"op":"chunk","chunks":2,"dim":-1}
          split         : {"op":"split","split_size":128,"dim":-1}
          select        : {"op":"select","dim":2,"index":0}
          indexing      : {"op":"indexing","indices":[0,1,2]}   # 取前几个元素
          repeat        : {"op":"repeat","times":[1,1,2]}
          contiguous    : {"op":"contiguous"}
          view          : {"op":"view","shape":["B","C","H"]}
          flatten       : {"op":"flatten","start_dim":2}
          unflatten     : {"op":"unflatten","dim":2,"shape":["Np","d"]}
          stack         : {"op":"stack","dim":-1}
          add           : {"op":"add"}                # x + saved（需 saved 在 state 中）
          mul           : {"op":"mul","value":0.5}     # x * scalar
          mul_by_state  : {"op":"mul_by_state","key":"trend_pred"}  # x * state[key]
          add_by_state  : {"op":"add_by_state","key":"trend_pred"}  # x + state[key]
        """
        for op in op_list:
            kind = op.get("op")
            if kind == "permute":
                x = x.permute(*op["dims"])
            elif kind == "transpose":
                x = x.transpose(op["dim0"], op["dim1"])
            elif kind == "reshape":
                shape = self._resolve_shape(op["shape"], x)
                x = x.reshape(*shape)
            elif kind == "unsqueeze":
                x = x.unsqueeze(op["dim"])
            elif kind == "squeeze":
                x = x.squeeze(op["dim"])
            elif kind == "expand":
                shape = self._resolve_shape(op["shape"], x)
                x = x.expand(*shape)
            elif kind == "contiguous":
                x = x.contiguous()
            elif kind == "view":
                shape = self._resolve_shape(op["shape"], x)
                x = x.view(*shape)
            elif kind == "flatten":
                x = x.flatten(start_dim=op.get("start_dim", 0), end_dim=op.get("end_dim", -1))
            elif kind == "unflatten":
                shape = self._resolve_shape(op["shape"], x)
                x = x.unflatten(op["dim"], shape)
            elif kind == "cat":
                # cat 需要从 cross-segment state 取其他张量
                saved = self._state.get("_cat_tensors_", [])
                tensors = [x] + saved
                x = torch.cat(tensors, dim=op["dim"])
            elif kind == "chunk":
                chunks = x.chunk(op["chunks"], dim=op.get("dim", -1))
                self._state["_chunk_result_"] = chunks         # 存起来供后续段取用
                x = chunks[0] if "index" not in op else chunks[op["index"]]
            elif kind == "split":
                parts = x.split(op["split_size"], dim=op.get("dim", -1))
                self._state["_split_result_"] = parts
                x = parts[0] if "index" not in op else parts[op["index"]]
            elif kind == "select":
                x = x.select(dim=op["dim"], index=op["index"])
            elif kind == "indexing":
                # 取前 N 个元素：如 x[:, :, :op["indices"][-1]+1]
                slices = [slice(None)] * x.ndim
                if len(op["indices"]) <= x.ndim:
                    for i, idx in enumerate(op["indices"]):
                        slices[i] = slice(0, idx + 1) if isinstance(idx, int) else idx
                x = x[tuple(slices)]
            elif kind == "repeat":
                x = x.repeat(*op["times"])
            elif kind == "stack":
                saved = self._state.get("_stack_tensors_", [])
                tensors = [x] + saved
                x = torch.stack(tensors, dim=op["dim"])
            elif kind == "add":
                # 取已保存的张量相加
                saved = self._state.get("_add_tensor_", None)
                if saved is None:
                    raise RuntimeError("add op 需要先通过 save 保存一个张量")
                x = x + saved
            elif kind == "mul":
                x = x * op["value"]
            elif kind == "mul_by_state":
                state_val = self._state.get(op["key"])
                if state_val is None:
                    raise RuntimeError(f"mul_by_state: 状态 '{op['key']}' 不存在")
                x = x * state_val
            elif kind == "add_by_state":
                state_val = self._state.get(op["key"])
                if state_val is None:
                    raise RuntimeError(f"add_by_state: 状态 '{op['key']}' 不存在")
                x = x + state_val
            else:
                raise ValueError(f"未知 glue 操作: {op}")
        return x

    def forward(self, *args, **kwargs):
        """多参数 forward，按 forwardMappings 的 inputs 字段决定每个组件的输入来源。

        支持的 inputs 取值：
          ["output"]       : 取上一段的输出（默认，绝大多数情况）
          ["x"]            : 取原始模型输入 x
          ["x", "x_mark"]  : 取原始模型的多个输入
          ["state", "X"]   : 从跨段状态总线取 state["X"]
          ["output", "x_mark"] : 组合：取上一段输出 + 原始模型输入
        """
        self._state = {}

        # 保存所有原始输入，供各段按名取用
        raw = {}
        if args:
            for i, key in enumerate(self.raw_input_keys):
                if i < len(args):
                    raw[key] = args[i]
        raw.update(kwargs)

        current = raw.get("x") or next(iter(raw.values())) if raw else None
        if current is None:
            raise RuntimeError(
                f"未找到输入。期望 raw_input_keys={self.raw_input_keys}，"
                f"实际 args={len(args)}个, kwargs={list(kwargs.keys())}")

        for m in self.forward_mappings:
            if m.component is not None:
                inst = self._component(m.component)

                # 注入：本段需要的跨段状态
                for key in getattr(m, "consumes", None) or ():
                    if key not in self._state:
                        raise RuntimeError(
                            f"段 '{m.segment}'（组件 {m.component}）需要状态 '{key}'，"
                            f"但没有更早的段提供它")
                    setattr(inst, key, self._state[key])

                # 按 inputs 字段构造组件 forward 参数
                inputs = getattr(m, "inputs", None) or ["output"]
                call_kwargs = {}
                for inp in inputs:
                    if inp == "output":
                        call_kwargs["x"] = current
                    elif inp in raw:
                        call_kwargs[inp] = raw[inp]
                    elif inp.startswith("state."):
                        state_key = inp.split(".", 1)[1]
                        if state_key in self._state:
                            call_kwargs[state_key] = self._state[state_key]
                        else:
                            raise RuntimeError(
                                f"段 '{m.segment}'（组件 {m.component}）需要状态 '{state_key}'，"
                                f"但跨段状态总线上没有；inputs 应写 consumes 而非 state.X")
                    else:
                        # 未知来源：从 state 回退查找
                        call_kwargs[inp] = self._state.get(inp)

                out = inst(**call_kwargs)
                # 组件 forward 可能返回 tuple，取首个张量
                current = out[0] if isinstance(out, tuple) else out

                # 导出本段产生的跨段状态
                for key in getattr(m, "provides", None) or ():
                    if not hasattr(inst, key):
                        raise RuntimeError(
                            f"段 '{m.segment}'（组件 {m.component}）声明提供状态 '{key}'，"
                            f"但实例上没有同名属性")
                    self._state[key] = getattr(inst, key)
            else:
                current = self._apply_glue(m.op or [], current)
        return current


def assemble(instances: dict, forward_mappings: list, configs,
             raw_input_keys: tuple[str, ...] = ("x",)) -> AssembledModel:
    """工厂函数：构造装配模型。

    Args:
        instances: {组件名: 实例}
        forward_mappings: ForwardMapping 列表（每个段含 inputs 字段指定输入来源）
        configs: 模型配置
        raw_input_keys: 原始模型 forward 参数名，如 ("x", "x_mark", "dec_inp", "y_mark", "batch_cycle")
    """
    return AssembledModel(instances, forward_mappings, configs,
                          raw_input_keys=raw_input_keys)
