"""独立等价测试入口（对应方案 Step 1/2）。

用法：cd decompositions/patchtst && python test_end2end.py [--batch 4] [--seed 0]
退出码 0 = 等价通过；1 = 存在漂移。
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "components"), str(HERE / "source_model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import build_config  # noqa: E402
from verify import run_component_golden, run_end2end, run_gradient  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    configs = build_config()
    print("[Step 1] 端到端重组等价 (RQ2)")
    e2e = run_end2end(configs, seed=args.seed, batch=args.batch)
    print(f"  allclose(atol=1e-5, rtol=1e-4) : {'PASS' if e2e['pass'] else 'FAIL'}")
    print(f"  max|Δ| = {e2e['max_abs_diff']:.3e}")
    print(f"  最大相对误差 = {e2e['max_rel_err']:.3e}")

    print("[Step 2] 组件级参考漂移表 (RQ1)")
    table = run_component_golden(configs, seed=args.seed, batch=args.batch)
    for row in table:
        print(f"  {row['component']:<22} max|Δ|={row['max_abs_diff']:.3e}  "
              f"{'PASS' if row['pass'] else 'FAIL'}")

    print("[Step 4] 梯度一致性 (train 模式，同 RNG 状态)")
    grad = run_gradient(configs, seed=args.seed, batch=args.batch, mode="train")
    print(f"  loss 差 = {grad['loss_diff']:.3e}   梯度 allclose: "
          f"{grad['n_pass']}/{grad['n_params']} 参数   max|Δgrad| = {grad['max_grad_diff']:.3e}")

    ok = e2e["pass"] and all(r["pass"] for r in table) and grad["pass"]
    print("\n等价性总判据:", "通过 ✔" if ok else "失败 ✘")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
