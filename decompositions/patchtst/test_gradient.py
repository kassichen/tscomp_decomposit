"""独立梯度一致性测试（对应方案 Step 4）。

用法：cd decompositions/patchtst && python test_gradient.py [--batch 2] [--seed 0] [--mode train|eval]
退出码 0 = 梯度一致；1 = 存在不一致。
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "components"), str(HERE / "source_model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import build_config  # noqa: E402
from verify import run_gradient  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    args = parser.parse_args()

    configs = build_config()
    res = run_gradient(configs, seed=args.seed, batch=args.batch, mode=args.mode)

    print(f"[Step 4] 梯度一致性 (mode={res['mode']})")
    print(f"  loss_orig = {res['loss_orig']:.6f}   loss_reasm = {res['loss_reasm']:.6f}   "
          f"|Δloss| = {res['loss_diff']:.3e}")
    print(f"  梯度 allclose(1e-5/1e-4): {res['n_pass']}/{res['n_params']} 参数   "
          f"max|Δgrad| = {res['max_grad_diff']:.3e}")
    if not res["pass"]:
        for r in res["rows"]:
            if not r["pass"]:
                print(f"  FAIL {r['param']}  {r.get('note') or r['max_abs_diff']}")

    print("\n梯度一致性:", "通过 ✔" if res["pass"] else "失败 ✘")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
