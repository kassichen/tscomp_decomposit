# 先粗后细：粗粒度组件池拆解、可组合性验证与 MSE 归因（整理交付包）

本目录按实验阶段重新整理了全部源码、拆解组件、验证脚本、实验数据与组会汇报材料，不含任何临时缓存（`__pycache__`）或密钥文件，可直接打包分享。

---

## 目录结构导览

```text
deliverable_package/
├── README.md                              # 本目录说明
├── 01_source_models_10/                   # 【原生源码】被拆解的 10 个模型源代码 + TSLib layers 依赖
│   ├── dlinear.py                         # 仓库原生 DLinear
│   ├── patchtst.py                        # 仓库原生 PatchTST
│   ├── Autoformer.py                      # TSLib Autoformer
│   ├── TimesNet.py / TimeMixer.py / iTransformer.py /
│   │   Nonstationary_Transformer.py / Informer.py / FEDformer.py / Crossformer.py
│   └── layers/                            # TSLib 依赖层源码
│
├── 02_decomposed_components_10/           # 【阶段一】10 模型 × 5 固定槽位拆解产物与两层验收
│   ├── dlinear/ ... crossformer/          # 每个模型独立文件夹（含 code/ 拆解组件源码 + 00~04 JSON）
│   ├── prompts/                           # 固定 5 槽位粗粒度提示词（explore / planner / decomposer）
│   ├── harness.py / schemas.py            # 三步拆解流水线与数据结构定义
│   ├── verify_coarse.py                   # 通用准入校验（5 槽位覆盖、加载、实例化、权重迁移）
│   ├── verify_coarse_two_layer.py         # 两层三指标验收脚本（L1 逐槽位 + L2 整模回装）
│   └── two_layer_summary.json             # 10 模型 × 50 槽位两层验收汇总成绩单
│
├── 03_autoformer_leaf_composability/      # 【阶段二】Autoformer 叶子 → 主链复合组件可组合性验证
│   ├── verify_autoformer_composability.py # Test0~TestF 可组合性验证 + AST 代码调用链审计脚本
│   ├── autoformer_composability_report.json # 8 项实验数值结果（max|Δ| = 0.00e+00）与 AST 审计结果
│   └── original_13_components/            # 原 Autoformer 13 组件拆解源码（#1~#13 对照参考）
│
├── 04_phase3_mse_sweep/                   # 【阶段三】5 槽位粗粒度池 144 组合 MSE 遍历与箱线图归因
│   ├── run_coarse_mse_sweep.py            # 4×3×3×2×2 = 144 全因子遍历与箱线图绘图脚本
│   ├── deep_attribution.py                # 补充：控制变量配对替换、离群检测与二阶交互分析脚本
│   ├── sweep_results.csv / .json          # 全部 144 组组合的 Val/Test MSE 与 MAE
│   ├── slot_attribution.json              # 各槽位维度 ANOVA η²、均值极差与最优选项统计
│   ├── fig_phase3_mse_boxplots.png        # 5 槽位 MSE 箱线图 + 维度影响力排序图
│   └── fig_phase3_deep_attribution.png    # 浅紫色系深度归因补充图（备查）
│
└── 05_report_and_speech/                  # 【汇报材料】离线 HTML 报告 + 插图
    ├── coarse-equivalence-report.html     # 组会汇报 HTML（双击直接浏览器离线打开）
    ├── fig_coarse_matrix.png              # 图 2：10 模型 × 5 槽位 + L2 回装数值验收矩阵
    ├── fig_autoformer_13components.jpg    # 图 3：Autoformer 预测主链 13 组件结构图
    ├── fig_autoformer_nesting.png         # 图 4：Autoformer 嵌套关系与 AST 调用链审计图
    ├── fig_phase3_mse_boxplots.png        # 图 5：144 组合 MSE 箱线图与影响力排序
    └── _shared/                           # 离线字体资源
```

---

## 快速查看建议

1. **直接看汇报页**：打开 `05_report_and_speech/coarse-equivalence-report.html`（已包含全部离线字体和图片，断网也能正常看）。
2. **查 10 个原生模型源码**：见 `01_source_models_10/`。
3. **查每个模型拆解出的 5 槽位组件代码**：见 `02_decomposed_components_10/<模型名>/code/`，对应两层三指标结果见 `04_two_layer_verify.json` 与 `two_layer_summary.json`。
4. **查 Autoformer 叶子拼装检验**：见 `03_autoformer_leaf_composability/`。
5. **查 144 组合遍历数据与箱线图**：见 `04_phase3_mse_sweep/`。
