"""确定性 dump：实例化原模型，输出 state_dict 的 {key: shape} 完整清单。

权重结构（key 名 + 形状）是模型的固有属性，与训练无关；本脚本实例化模型后
直接 dump，是「客观事实」的来源，不经 LLM、也不硬编码。

用法：
  python dump_state_dict.py                     # 随机初始化 dump 结构
  python dump_state_dict.py --checkpoint checkpoints/patchtst_etth1.pt   # 载入训练权重（结构一样）
输出 fixtures/state_dict_shapes.json  =  {"key": [shape dims]}
"""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # TSCOMP_decomposer（framework 包的父目录）
for p in (str(ROOT), str(HERE / "source_model"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.PatchTST import Model  # noqa: E402
from config import build_config  # noqa: E402
from framework import write_json  # noqa: E402


def dump_shapes(checkpoint: str = None) -> dict:
    """提取「权重结构」= state_dict 的 key 名 + 形状（非数值）。

    checkpoint 是训练好的原模型权重文件（train.py 产出）。这里只取 key+shape，
    数值（训练浮点值）不用——结构由架构决定、与训练无关，阶段三加载权重时才用数值。
    传 checkpoint 只为让结构与阶段三同一份模型，保持前后一致。
    """
    configs = build_config()
    model = Model(configs)
    if checkpoint and Path(checkpoint).exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    # state_dict 含参数 + buffer（如 BatchNorm running stats、position embedding）
    return {k: list(v.shape) for k, v in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    shapes = dump_shapes(args.checkpoint)
    out = Path(args.out) if args.out else (HERE / "fixtures" / "state_dict_shapes.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, shapes)

    print(f"共 {len(shapes)} 个 state_dict key：")
    for k, s in shapes.items():
        print(f"  {k}  {tuple(s)}")
    print(f"\n已写 -> {out}")


if __name__ == "__main__":
    main()
