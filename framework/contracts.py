"""张量形状约束的解析与规范性校验（阶段一、阶段二共用的确定性部分）。

一条形状约束写成 ``(B,L,C)->(B*C,L)``，意思是「这个组件吃进 (B,L,C)、吐出 (B*C,L)」，
是组件输入输出形状的唯一可机读写法：

- ``parse_contract``   切成箭头两侧的维度元组，并把别名归一（patch_num/p -> Np、d_model -> d）
- ``contract_concerns`` 校验维度符号是否来自标准集

后者是必需的：LLM 偶尔会自造 ``CD<->CI``、``CI->CD``、``(B,L',d)`` 这类符号，
它们不是形状，静态上就无法比较 —— 相邻段永远接不上，装配阶段必然失败；
而阶段一原先只校验槽位/role/backbone，写错的形状约束会被放行，
代价是整轮组件生成白做。
"""

from __future__ import annotations

# 标准维度符号：batch / 通道 / 序列长 / patch 数 / 隐维 / 预测长，通道折叠写 B*C
STANDARD_DIMS = frozenset({"B", "C", "L", "Np", "d", "H", "B*C"})

_DIM_ALIASES = {
    "b": "B", "batch": "B", "bs": "B",
    "c": "C", "enc_in": "C", "nvars": "C", "n_vars": "C", "nvar": "C", "channels": "C",
    "l": "L", "seq_len": "L", "seqlen": "L", "length": "L", "t": "L", "time": "L",
    "np": "Np", "n_p": "Np", "patch_num": "Np", "num_patches": "Np", "n": "Np", "p": "Np",
    "d": "d", "d_model": "d", "dmodel": "d", "dim": "d",
    "h": "H", "pred_len": "H", "predlen": "H", "horizon": "H", "target_window": "H",
    "b*c": "B*C", "bc": "B*C", "b_c": "B*C", "bxc": "B*C",
}


def canon_dim(token: str) -> str:
    """把 LLM 混用的维度别名归一到标准符号（Np/patch_num、d/d_model 视为同一维）。"""
    t = token.strip().replace(" ", "")
    return _DIM_ALIASES.get(t.lower(), t)


def parse_contract(s):
    """'(B,C,L)->(B*C,Np,d)' -> (('B','C','L'), ('B*C','Np','d'))；无法解析返回 (None, None)。"""
    if not s or "->" not in s:
        return None, None
    a, b = s.split("->", 1)

    def norm(x):
        return tuple(canon_dim(t) for t in x.strip("() ").split(",") if t.strip())

    src, dst = norm(a), norm(b)
    if not src or not dst:          # 某一侧为空（如 '()->(B,L)'）视为不可解析
        return None, None
    return src, dst


def _is_literal_dim(token: str) -> bool:
    """允许写死具体数值的维度（如 (B,C,7)->(B,C,H)），不算自造符号。"""
    return token.lstrip("-").isdigit()


def single_contract_concerns(name: str, contract: str) -> list[str]:
    """校验单条形状约束：能否解析、符号是否标准。供「一个组件承担多种输入输出形状」的逐段校验复用。"""
    src, dst = parse_contract(contract or "")
    if src is None:
        return [f"[{name}] 形状约束无法解析（应形如 (B,L,C)->(B*C,L)）：{contract!r}"]
    bad = sorted({t for t in src + dst
                  if t not in STANDARD_DIMS and not _is_literal_dim(t)})
    if bad:
        return [f"[{name}] 形状约束用了非标准维度符号 {bad}；"
                f"只允许 B/C/L/Np/d/H（通道独立折叠写 B*C，已知常量可直接写数字）"]
    return []


def contract_concerns(components) -> list[str]:
    """校验一组组件的形状约束声明；返回问题列表（空 = 全部合规）。

    只做两件客观的事：能否解析、符号是否标准。语义是否合理由数值验证负责。
    """
    concerns = []
    for c in components:
        concerns += single_contract_concerns(c.name, getattr(c, "contract", "") or "")
    return concerns
