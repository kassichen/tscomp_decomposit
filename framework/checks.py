"""确定性检查（论文强调 LLM 不能直接改共享状态，验证门由确定性 harness 执行）。

每个检查返回一个 ContractCheck。它们是「验证门」：
语法、registry 注册、槽位是否合法、输入输出形状/dtype、运行时冒烟；
以及 allow-domain 的静态白名单检查。
"""

from __future__ import annotations

import importlib
import py_compile
from pathlib import Path
from typing import Any, Callable

from .artifacts import ContractCheck

# 注：torch 只在真正做数值检查时用（shape/finite/smoke），改为函数内延迟导入，
# 这样 `import framework` 与 `python -m framework.llm --check` 不要求装 torch。


def check_syntax(module_path: str) -> ContractCheck:
    try:
        py_compile.compile(module_path, doraise=True)
        return ContractCheck("syntax", True, f"{module_path} 语法通过")
    except Exception as e:  # noqa: BLE001
        return ContractCheck("syntax", False, str(e))


def check_import(module_path: str, class_name: str) -> ContractCheck:
    try:
        spec = importlib.util.spec_from_file_location("_comp", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        getattr(mod, class_name)
        return ContractCheck("import", True, f"{class_name} 导入成功")
    except Exception as e:  # noqa: BLE001
        return ContractCheck("import", False, str(e))


def check_registry(workspace, name: str) -> ContractCheck:
    ok = name in workspace
    return ContractCheck("registry", ok,
                         f"{name} 已注册" if ok else f"{name} 未注册")


def check_shape(component, dummy_input, expected_shape: tuple, name: str = "shape") -> ContractCheck:
    import torch
    try:
        component.eval()
        with torch.no_grad():
            out = component(dummy_input)
        # 组件 forward 可能返回 tuple（如 (x, n_vars)）
        if isinstance(out, tuple):
            out = out[0]
        got = tuple(out.shape)
        ok = (got == tuple(expected_shape))
        return ContractCheck(name, ok, f"期望 {tuple(expected_shape)} 实际 {got}")
    except Exception as e:  # noqa: BLE001
        return ContractCheck(name, False, str(e))


def check_finite(component, dummy_input) -> ContractCheck:
    import torch
    try:
        component.eval()
        with torch.no_grad():
            out = component(dummy_input)
        if isinstance(out, tuple):
            out = out[0]
        ok = bool(torch.isfinite(out).all())
        return ContractCheck("finite", ok, f"输出有限: {ok}")
    except Exception as e:  # noqa: BLE001
        return ContractCheck("finite", False, str(e))


def check_smoke(component, dummy_input) -> ContractCheck:
    import torch
    try:
        component.eval()
        with torch.no_grad():
            component(dummy_input)
        return ContractCheck("smoke", True, "forward 可执行")
    except Exception as e:  # noqa: BLE001
        return ContractCheck("smoke", False, str(e))
