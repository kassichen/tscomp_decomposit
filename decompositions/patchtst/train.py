"""自包含训练脚本：训练 source_model 里的 PatchTST，存 checkpoint 到项目内。

不依赖 TSCOMP 仓库：模型来自 source_model/，数据来自 data/ETTh1.csv，
权重存 checkpoints/。训练出的权重用于后续"权重结构划分 + 严格 allclose"验证。

用法：cd decompositions/patchtst && python train.py [--epochs N]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for p in (str(HERE / "source_model"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.PatchTST import Model  # noqa: E402
from config import build_config  # noqa: E402


def load_windows(data: np.ndarray, seq: int, pred: int, b1: int, b2: int):
    seg = data[b1:b2]
    X, Y = [], []
    for i in range(0, len(seg) - seq - pred + 1):
        X.append(seg[i:i + seq])
        Y.append(seg[i + seq:i + seq + pred])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    configs = build_config()  # 与拆解/验证用的同一份配置（d_model=128 等）

    df = pd.read_csv(HERE / "data" / "ETTh1.csv")
    data = df.iloc[:, 1:].values.astype(np.float32)  # [N, enc_in]，去掉 date 列

    seq, pred = configs.seq_len, configs.pred_len
    # 标准切分：train=前12个月，val=后4个月（本脚本只用 train 训练）
    b1, b2 = 0, 12 * 30 * 24
    Xtr, Ytr = load_windows(data, seq, pred, b1, b2)

    model = Model(configs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossfn = nn.MSELoss()

    n = len(Xtr)
    # 一次性转成 torch 张量，循环里用 torch 索引（避免 numpy<->torch 混用）
    Xtr = torch.from_numpy(Xtr)
    Ytr = torch.from_numpy(Ytr)
    print(f"训练集窗口数={n}, device={device}, epochs={args.epochs}")
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        total, cnt = 0.0, 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = Xtr[idx].to(device)
            yb = Ytr[idx].to(device)
            opt.zero_grad()
            out = model(xb, None, None, None)  # 模型内部 RevIN，输出已反标准化 [B,pred,C]
            loss = lossfn(out, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            cnt += len(idx)
        print(f"  epoch {ep:2d}: mse={total / cnt:.6f}")

    ckpt = HERE / "checkpoints" / "patchtst_etth1.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"checkpoint 已保存 -> {ckpt}")


if __name__ == "__main__":
    main()
