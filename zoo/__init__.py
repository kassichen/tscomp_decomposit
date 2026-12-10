"""zoo: 10 个时序预测模型的拆解对比实验。

模型一律：(B, L, C) -> (B, H, C)，只保留与长程预测直接相关的分支，
去掉原仓库里训练/推理无关的代码（如 PatchTST 的 imputation/classification 头）。
"""
