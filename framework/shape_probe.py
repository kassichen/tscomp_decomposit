"""阶段二的形状门：按组件自己声明的张量形状约束，真的实例化并跑一遍 forward。

为什么需要它：语法/导入/注册三项检查只看「代码能不能加载」，
「组件吃 (B,C,L)，但代码里按 (B,L,C) 解包」在静态上完全合法。
这类错误只在装配/前向时才炸（GRU 的 (B*C,1,32) 输出、PatchTST 的 3 维解包都是这样），
一次生成几十万 token 之后才发现，代价全在阶段三。

形状门只做一件客观的事：按声明造一个该形状的输入张量，交给组件跑一次，
比对输出形状与声明是否一致、输出是否有限。它不判断机制对不对（那是数值验证的事）。

三类「不判失败」的情况，避免把不可修的错当成可修的错喂回重生成：
  - needs_state   : forward 读了外部状态（如 self.means 由装配器交接），本门无从构造
  - not_probeable : 形状约束不可解析 / 维度符号不认识，没有可造的形状
  - 未注册        : 类名与组件名不一致（注册检查已经报错，这里不重复记失败）
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import canon_dim, parse_contract


@dataclass
class ProbeResult:
    """形状门的裁决结果。"""
    status: str                      # ok | shape_mismatch | error | needs_state | not_probeable
    detail: str = ""
    input_shape: tuple | None = None
    output_shape: tuple | None = None
    expected_shape: tuple | None = None
    # forward 用到的外部状态名（__init__ 里置 None 的槽）。非空说明装配时必须有人先赋值，
    # 阶段二据此要求分段表在消费段写 consumes、在产出段写 provides。
    state_slots: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """needs_state / not_probeable 不算失败（无从判定），其余按状态判。"""
        return self.status in ("ok", "needs_state", "not_probeable")

    @property
    def skipped(self) -> bool:
        return self.status in ("needs_state", "not_probeable")


def _resolve_dims(dims, symbols: dict) -> tuple | None:
    """把 (B,C,L) 这类符号维解析成具体整数元组；遇到不认识的符号返回 None。"""
    out = []
    for d in dims:
        if d.lstrip("-").isdigit():
            out.append(int(d))
            continue
        if d == "B*C":
            if "B" not in symbols or "C" not in symbols:
                return None
            out.append(int(symbols["B"]) * int(symbols["C"]))
            continue
        if d not in symbols:
            return None
        out.append(int(symbols[d]))
    return tuple(out)


class ShapeProbe:
    """按声明形状跑一遍 forward 的门。

    symbols     : 维度符号 → 具体数值，例如 {"B":4,"C":7,"L":96,"H":24,"d":32,"Np":6}
    make_config : 无参可调用，返回该模型的 configs（每次探测都新建，避免组件改坏共享对象）
    """

    def __init__(self, symbols: dict, make_config, uniform_range: tuple = (0.1, 1.0)):
        self.symbols = dict(symbols)
        self.make_config = make_config
        self.uniform_range = uniform_range

    # ---------------------------------------------------------------- 工具
    def resolve(self, dims) -> tuple | None:
        return _resolve_dims([canon_dim(d) for d in dims], self.symbols)

    def _rand(self, shape, seed: int = 0):
        import torch
        g = torch.Generator().manual_seed(seed)
        lo, hi = self.uniform_range
        return torch.rand(*shape, generator=g) * (hi - lo) + lo

    def _instantiate(self, comp_cls):
        """每次都新建 configs：组件 __init__ 里可能改动传入对象，复用会串味。"""
        cfg = self.make_config()
        return comp_cls(cfg)

    # ---------------------------------------------------------------- 主入口
    def probe(self, comp_cls, contract: str, name: str = "",
              forward_args: dict | None = None) -> ProbeResult:
        """探测一个组件，按声明形状跑 forward。

        Args:
            comp_cls: 组件类
            contract: 形状约束，如 "(B,L,C)->(B*C,L)"
            name: 组件名（日志用）
            forward_args: 多参数 forward 的额外参数（如 {"x_mark": ..., "dec_inp": ...}）；
                          为 None 时只传 x。
        """
        src, dst = parse_contract(contract or "")
        if src is None:
            return ProbeResult("not_probeable",
                               f"形状约束无法解析（应形如 (B,L,C)->(B*C,L)）：{contract!r}")
        want_in = self.resolve(src)
        want_out = self.resolve(dst)
        if want_in is None or want_out is None:
            unknown = sorted({d for d in src + dst
                              if d != "B*C" and not d.lstrip("-").isdigit()
                              and d not in self.symbols})
            return ProbeResult("not_probeable",
                               f"形状约束含无法解析的维度符号 {unknown or list(src + dst)}，"
                               f"已知符号 {sorted(self.symbols)}")
        if comp_cls is None:
            return ProbeResult("error", f"{name or '组件'} 未注册（类名与组件名不一致？）",
                               input_shape=want_in, expected_shape=want_out)

        import torch  # 延迟导入：framework 其余部分不要求装 torch
        try:
            inst = self._instantiate(comp_cls)
            inst.eval()
        except Exception as e:  # noqa: BLE001
            return ProbeResult("error", f"实例化 {name} 失败：{type(e).__name__}: {e}",
                               input_shape=want_in, expected_shape=want_out)
        # __init__ 里显式置 None 的属性 = 等装配器交接待填的状态槽（如 self.last / self.means）
        state_slots = [k for k, v in vars(inst).items()
                       if v is None and not k.startswith("_")]

        x = self._rand(want_in)
        try:
            with torch.no_grad():
                if forward_args:
                    # 多参数组件：把 x 作为主输入，合并额外参数
                    call_args = dict(forward_args)
                    # 找第一个未命名的张量参数位置——如果组件的第一个参数名已知就传
                    if "x" in call_args:
                        call_args["x"] = x
                    else:
                        # 尝试找到第一个 tensor 参数
                        call_args["x"] = x
                    out = inst(**call_args)
                else:
                    out = inst(x)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            # 需要外部状态的三类表现：
            #   AttributeError                —— forward 读了自己没创建的属性
            #   TypeError + 状态槽是 None      —— None + Tensor / None 下标
            #   RuntimeError 明说要注入          —— 如 branch_sum: 需要注入 trend_pred
            # 都来自 __init__ 里置 None 的「状态槽」（等装配器在消费段交接），本门无从构造。
            hit = [s for s in state_slots if s in msg]
            if isinstance(e, AttributeError) or hit or ("NoneType" in msg and state_slots):
                return ProbeResult(
                    "needs_state",
                    f"forward 需要外部状态 {hit or state_slots}（{type(e).__name__}: {msg[:140]}）；"
                    f"本门不判失败，交由分段表的 provides/consumes 与 fwm_state 检查",
                    input_shape=want_in, expected_shape=want_out, state_slots=state_slots)
            if isinstance(e, TypeError):
                return ProbeResult(
                    "error",
                    f"前向接口不符：{type(e).__name__}: {msg}。组件必须是 forward(self, x)，"
                    f"只接收一个张量参数",
                    input_shape=want_in, expected_shape=want_out)
            return ProbeResult("error",
                               f"按声明输入 {want_in} 前向失败：{type(e).__name__}: {msg[:300]}",
                               input_shape=want_in, expected_shape=want_out)

        note = ""
        if isinstance(out, tuple):
            note = f"（返回 {len(out)} 元组，取第 1 个）"
            out = out[0]
        if not torch.is_tensor(out):
            return ProbeResult("error", f"输出不是张量：{type(out).__name__}", want_in, None, want_out)
        got = tuple(out.shape)
        if got != want_out:
            return ProbeResult(
                "shape_mismatch",
                f"按声明输入 {want_in} 前向，实际输出 {got}，但声明输出是 {want_out}{note}",
                want_in, got, want_out)
        if not bool(torch.isfinite(out).all()):
            return ProbeResult("error", f"输出含 NaN/Inf（输入 {want_in}）", want_in, got, want_out)
        extra = {"outputs": [tuple(o.shape) for o in (out,)] if not note else None}
        return ProbeResult("ok", f"{want_in} -> {got} 前向形状一致{note}",
                           want_in, got, want_out, extra=extra or {})

    def as_check(self, comp_cls, contract: str, name: str = "",
                 check_name: str = "shape_run", forward_args: dict | None = None):
        """探测并把结果包成 ContractCheck（供 contract_checks 直接并入 cand.checks）。"""
        return self.to_check(self.probe(comp_cls, contract, name, forward_args=forward_args),
                             check_name)

    def to_check(self, res: ProbeResult, check_name: str = "shape_run"):
        """ProbeResult -> ContractCheck（已探测过时用，避免重复实例化）。"""
        from .artifacts import ContractCheck
        prefix = {"ok": "", "shape_mismatch": "形状不符：", "error": "",
                  "needs_state": "跳过（需要外部状态）：",
                  "not_probeable": "跳过（形状不可解析）："}.get(res.status, "")
        return ContractCheck(check_name, res.passed, prefix + res.detail,
                             skipped=res.skipped)
