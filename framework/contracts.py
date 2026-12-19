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

# 标准维度符号：batch / 通道 / 序列长 / patch 数 / patch 长 / 隐维 / 预测长，通道折叠写 B*C
STANDARD_DIMS = frozenset({"B", "C", "L", "Np", "P", "d", "H", "B*C"})

_DIM_ALIASES = {
    "b": "B", "batch": "B", "bs": "B",
    "c": "C", "enc_in": "C", "nvars": "C", "n_vars": "C", "nvar": "C", "channels": "C",
    "l": "L", "seq_len": "L", "seqlen": "L", "length": "L", "t": "L", "time": "L",
    "np": "Np", "n_p": "Np", "patch_num": "Np", "num_patches": "Np", "n": "Np",
    "p": "P", "patch_len": "P", "plen": "P", "patch": "P",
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


def check_contract_continuity(components, glue_descriptions: list[str] = None) -> list[str]:
    """检查相邻组件的 contract 是否衔接，不衔接处应有 glue 覆盖。

    思路：把组件按原始语义顺序排列（input_transform → embedding → encoder → decoder → output_transform），
    依次检查相邻组件的输出形状 → 下一个组件的输入形状是否一致。如果不一致，说明中间有 glue 段，
    但 glue 描述不精确时 LLM 可能在阶段二写错 FWM。这个检查提前暴露问题。

    concern 文本会引用现有的 glue 描述，指引 LLM 改写成精确的 (形状)->(形状) 格式。

    注意：
    - 这只做维度标签层面的比较，不做数值比较
    - B*C 和 B,C 被视为可转换（折叠/展开），不算断点
    - 有数字维时无法精确比较，跳过
    - glue 描述为空时只报 warn 级别
    """
    concerns = []
    if len(components) < 2:
        return concerns

    # 按标准槽位顺序排序
    slot_order = ["input_transform", "embedding", "encoder", "decoder", "output_transform"]
    ordered = []
    for s in slot_order:
        for c in components:
            if c.slot == s:
                ordered.append(c)
                break

    if len(ordered) < 2:
        return concerns

    for i in range(len(ordered) - 1):
        cur = ordered[i]
        nxt = ordered[i + 1]
        cur_src, cur_dst = parse_contract(cur.contract or "")
        nxt_src, nxt_dst = parse_contract(nxt.contract or "")
        if cur_dst is None or nxt_src is None:
            continue  # 其中一个不可解析，跳过

        # 判断 cur_dst 和 nxt_src 是否一致（允许 B*C ↔ (B,C) 转换）
        def _compatible(a, b):
            """判断两个维度元组是否兼容（同一形状的不同写法）。"""
            if a == b:
                return True
            # B*C 与 (B,C) 相互转换
            if len(a) == 1 and a[0] == "B*C" and len(b) == 2 and b[0] == "B" and b[1] == "C":
                return True
            if len(b) == 1 and b[0] == "B*C" and len(a) == 2 and a[0] == "B" and a[1] == "C":
                return True
            return False

        if not _compatible(cur_dst, nxt_src):
            # 不兼容 —— 中间缺少 glue
            needed_shape = f"{cur_dst}->{nxt_src}"

            # 先检查 glue 列表是否已经精确覆盖了这个 gap
            gap_covered = False
            if glue_descriptions:
                for g in glue_descriptions:
                    # glue 条目可能是 "(B,L,C)->(B,C,L)" 或 "permute (B,L,C)->(B,C,L)" 等形式
                    g_clean = g.strip()
                    # 尝试从 glue 条目中提取形状对
                    for sep in ["->", "→"]:
                        if sep in g_clean:
                            # 忽略操作名前缀（如 "permute "）
                            # 取箭头前后各一段，尝试解析
                            parts = g_clean.split(sep)
                            if len(parts) == 2:
                                left = parts[0].strip().split()[-1] if " " in parts[0].strip() else parts[0].strip()
                                right = parts[1].strip()
                                # 补括号（LLM 有时省略）
                                if not left.startswith("("): left = "(" + left
                                if not left.endswith(")"): left = left + ")"
                                if not right.startswith("("): right = "(" + right
                                if not right.endswith(")"): right = right + ")"
                                g_src, g_dst = parse_contract(f"{left}->{right}")
                                if g_src is not None and g_dst is not None:
                                    if _compatible(cur_dst, g_src) and _compatible(g_dst, nxt_src):
                                        gap_covered = True
                                    break
                    if gap_covered:
                        break

            if gap_covered:
                continue  # glue 已覆盖此 gap

            gap_info = f"{cur.name} 输出 {cur_dst} → {nxt.name} 输入 {nxt_src}"
            # 从现有 glue 列表中查找是否有部分匹配的条目
            hint = ""
            if glue_descriptions:
                matching_glue = []
                for idx, g in enumerate(glue_descriptions):
                    # 如果 glue 描述中提到了这两个组件名或相关维度
                    if cur.name.lower() in g.lower() or nxt.name.lower() in g.lower():
                        matching_glue.append((idx + 1, g))
                if matching_glue:
                    glue_refs = "、".join(f"第{g[0]}条（{g[1][:40]}）" for g in matching_glue)
                    hint = (
                        f"你的 glue 列表中已有相关描述：{glue_refs}，但需要改写成精确的形状变化格式，"
                        f"例如「{needed_shape}」，而不是仅用文字描述。"
                    )
                else:
                    hint = (
                        f"请在 glue 中补充描述这段形状变换，格式为「{needed_shape}」"
                        f"（精确的 (输入形状)->(输出形状)，括号和箭头不能省略）。"
                    )
            else:
                hint = (
                    f"请在 glue 中补充描述这段形状变换，格式为「{needed_shape}」"
                    f"（精确的 (输入形状)->(输出形状)，括号和箭头不能省略）。"
                )
            concerns.append(
                f"相邻组件形状不衔接：{gap_info}。{hint}"
            )

    return concerns
