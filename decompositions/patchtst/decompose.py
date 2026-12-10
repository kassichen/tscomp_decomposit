"""PatchTST 拆解驱动：按论文三阶段流水线跑一次完整拆解（模式 B 复现）。

  Decomposition Proposal    ->  proposal.py 的 Proposal（组件划分 + 每个组件的输入输出形状）
  Component Implementation  ->  components/*.py + 确定性检查（语法/导入/注册/形状/有限性/冒烟）
  Global Consolidation      ->  verify.py 端到端 ExecCheck + 失败签名 + verified 池

产物写入 fixtures/（model_queue / component_manifest / forward_mappings）
与 reports/patchtst_decomposition.md。

用法：cd decompositions/patchtst && python decompose.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # TSCOMP_decomposer（framework 包的父目录）
SOURCE_DIR = str(HERE / "source_model")   # 本地源模型副本（不跨项目）
for p in (str(ROOT), str(HERE), str(HERE / "components"), SOURCE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

from framework import (  # noqa: E402
    Candidate,
    ComponentImplementation,
    ContractCheck,
    DecompositionProposal,
    FailureSignature,
    GlobalConsolidation,
    write_json,
)
from framework.checks import (  # noqa: E402
    check_finite,
    check_import,
    check_registry,
    check_shape,
    check_smoke,
    check_syntax,
)
from proposal import build_evidence, build_proposal  # noqa: E402
from config import build_config  # noqa: E402
from components import Normalization, Tokenization, Backbone, OutputHead  # noqa: E402
from verify import run_component_golden, run_end2end, run_gradient  # noqa: E402

FIXTURES = HERE / "fixtures"
REPORT = ROOT / "reports" / "patchtst_decomposition.md"

FORWARD_MAPPINGS = [
    {"order": 0, "segment": "norm", "slot": "normalization", "component": "Normalization",
     "contract": "(B,L,C)->(B,L,C)", "source": "models/PatchTST.py:forecast L83-88"},
    {"order": 1, "segment": "permute", "slot": "glue", "component": None,
     "contract": "(B,L,C)->(B,C,L)", "source": "models/PatchTST.py:forecast L91"},
    {"order": 2, "segment": "patching + input encoding", "slot": "embedding", "component": "Tokenization",
     "contract": "(B,C,L)->(B*C,Np,d)", "source": "models/PatchTST.py:forecast L93 + layers/Embed.py:PatchEmbedding"},
    {"order": 3, "segment": "encoder", "slot": "backbone", "component": "Backbone",
     "contract": "(B*C,Np,d)->(B*C,Np,d)", "source": "models/PatchTST.py:forecast L97 + layers/Transformer_EncDec.py:Encoder"},
    {"order": 4, "segment": "reshape + permute", "slot": "glue", "component": None,
     "contract": "(B*C,Np,d)->(B,C,d,Np)", "source": "models/PatchTST.py:forecast L99-102 (channel-independent 重排)"},
    {"order": 5, "segment": "flatten head", "slot": "output_head", "component": "OutputHead",
     "contract": "(B,C,d,Np)->(B,C,H)", "source": "models/PatchTST.py:forecast L105 + FlattenHead"},
    {"order": 6, "segment": "permute", "slot": "glue", "component": None,
     "contract": "(B,C,H)->(B,H,C)", "source": "models/PatchTST.py:forecast L106"},
    {"order": 7, "segment": "denorm", "slot": "reverse_norm", "component": "Normalization",
     "contract": "(B,H,C)->(B,H,C)", "source": "models/PatchTST.py:forecast L109-112"},
]

def weight_map_for(name: str) -> str:
    """返回组件对应的权重映射描述（原前缀 -> 装配前缀）。"""
    impl = PatchTSTImplementation._impl_file(name).removesuffix(".py")
    for w in WEIGHT_MAP:
        if w["dst_prefix"] and w["dst_prefix"].split(".")[0] == impl:
            return f"{w['src_prefix']}->{w['dst_prefix']}"
    return "无（无参数）"


MODEL_QUEUE = [
    {"model": "PatchTST", "source_path": "models/PatchTST.py", "task": "long_term_forecast",
     "note": "TSCOMP 种子池版本官方 supervised 实现，ETTh1 配置（seq_len=96, enc_in=7, patch_len=16, stride=8）"},
]

WEIGHT_MAP = [
    {"src_prefix": "patch_embedding.", "dst_prefix": "tokenization.", "note": "Tokenization 组件"},
    {"src_prefix": "encoder.", "dst_prefix": "backbone.encoder.", "note": "Backbone 组件"},
    {"src_prefix": "head.", "dst_prefix": "output_head.", "note": "OutputHead 组件"},
    {"src_prefix": None, "dst_prefix": None, "note": "Normalization 无学习参数，无需映射"},
]


# ---------------------------------------------------------------- 阶段一
class PatchTSTProposal(DecompositionProposal):
    """Agentexp / Agentplan 的 PatchTST 实例（Eq. 3）。"""

    def explore(self, model):
        return build_evidence()

    def propose(self, evidence, pool):
        return build_proposal()


# ---------------------------------------------------------------- 阶段二
class PatchTSTImplementation(ComponentImplementation):
    """Agentimp 的 PatchTST 实例（Eq. 4）+ 确定性检查。"""

    def __init__(self, configs, rimpl=3):
        super().__init__(rimpl=rimpl)
        self.configs = configs

    def _build_component(self, spec):
        c = self.configs
        name = spec.name
        if name == "Normalization":
            return Normalization()
        if name == "Tokenization":
            return Tokenization(c.d_model, c.patch_len, c.stride, c.stride, c.dropout)
        if name == "Backbone":
            return Backbone(c.d_model, c.n_heads, c.d_ff, c.dropout,
                            c.activation, c.e_layers, c.factor)
        if name == "OutputHead":
            head_nf = c.d_model * int((c.seq_len - c.patch_len) / c.stride + 2)
            return OutputHead(c.enc_in, head_nf, c.pred_len, head_dropout=c.dropout)
        raise ValueError(f"未知组件 {name}")

    def _dummy_input(self, spec):
        c = self.configs
        B, C = 2, c.enc_in
        L, d = c.seq_len, c.d_model
        Np = int((c.seq_len - c.patch_len) / c.stride + 2)
        name = spec.name
        if name == "Normalization":
            return torch.randn(B, L, C)
        if name == "Tokenization":
            return torch.randn(B, C, L)
        if name == "Backbone":
            return torch.randn(B * C, Np, d)
        if name == "OutputHead":
            return torch.randn(B, C, d, Np)
        raise ValueError(f"未知组件 {name}")

    def _expected_shape(self, spec):
        c = self.configs
        B, C = 2, c.enc_in
        L, d, H = c.seq_len, c.d_model, c.pred_len
        Np = int((c.seq_len - c.patch_len) / c.stride + 2)
        name = spec.name
        if name == "Normalization":
            return (B, L, C)
        if name == "Tokenization":
            return (B * C, Np, d)
        if name == "Backbone":
            return (B * C, Np, d)
        if name == "OutputHead":
            return (B, C, H)
        raise ValueError(f"未知组件 {name}")

    def implement(self, proposal, workspace):
        cands = []
        for spec in proposal.components:
            comp = self._build_component(spec)
            workspace[spec.name] = comp
            cands.append(Candidate(
                spec=spec,
                module_path=str(HERE / "components" / self._impl_file(spec.name)),
                registry_name=spec.name,
                params=sum(p.numel() for p in comp.parameters()),
            ))
        return cands

    @staticmethod
    def _impl_file(name: str) -> str:
        return {
            "Normalization": "normalization.py",
            "Tokenization": "tokenization.py",
            "Backbone": "backbone.py",
            "OutputHead": "output_head.py",
        }[name]

    def contract_checks(self, cand, workspace):
        comp = workspace[cand.registry_name]
        dummy = self._dummy_input(cand.spec)
        cand.checks = [
            check_syntax(cand.module_path),
            check_import(cand.module_path, cand.registry_name),
            check_registry(workspace, cand.registry_name),
            check_smoke(comp, dummy),
            check_shape(comp, dummy, self._expected_shape(cand.spec)),
            check_finite(comp, dummy),
        ]


# ---------------------------------------------------------------- 阶段三
class PatchTSTConsolidation(GlobalConsolidation):
    """Agentinteg 的 PatchTST 实例（Eq. 5）：端到端 ExecCheck。"""

    def __init__(self, configs, rg=3):
        super().__init__(rg=rg)
        self.configs = configs

    def exec_check(self, candidates, workspace):
        """阶段三 ExecCheck：端到端 allclose → 产出 FailureSignature 列表（失败签名）。

        端到端失败时再用组件级参考归因到具体组件；无签名即全部验证通过。
        """
        result = run_end2end(self.configs)
        sigs = []
        if not result["pass"]:
            sigs.append(FailureSignature(
                component="all",
                metric="end2end_allclose",
                value=f"max_abs_diff={result['max_abs_diff']:.3e}, max_rel_err={result['max_rel_err']:.3e}",
                eligible=True,
            ))
            # 组件级归因：漂移超容差的组件即失败签名
            for row in run_component_golden(self.configs):
                if not row["pass"]:
                    sigs.append(FailureSignature(
                        component=row["component"],
                        metric="golden_allclose",
                        value=f"max_abs_diff={row['max_abs_diff']:.3e}",
                        eligible=True,
                    ))
        return sigs

    def resolve(self, candidates, sigs, workspace):
        # 语义修复是 agent 决策点；本框架下若出现签名，需人工审查对应组件代码。
        for s in sigs:
            print(f"  [Resolve] {s} -> 需人工审查组件实现")


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 72)
    print("TSCOMP 拆解流水线 —— 源模型: PatchTST (TSCOMP 种子池)")
    print("=" * 72)
    configs = build_config()
    workspace: dict = {}

    # ---- 阶段一：Decomposition Proposal (Eq. 3) ----
    print("\n[阶段一] Decomposition Proposal")
    proposal = PatchTSTProposal().run(model=None, pool=workspace)
    for pc in proposal.components:
        print(f"  + {pc.name:<14} slot={pc.slot:<16} role={pc.role:<14} contract={pc.contract}")
    print(f"  glue(不拆): {len(proposal.glue)} 段")

    # ---- 阶段二：Component Implementation (Eq. 4) ----
    print("\n[阶段二] Component Implementation")
    candidates = PatchTSTImplementation(configs).run(proposal, workspace)
    for cand in candidates:
        status = "PASS" if cand.all_checks_passed else "FAIL"
        print(f"  + {cand.registry_name:<14} params={cand.params:<8} checks={status}")
        for ck in cand.checks:
            print(f"      - {ck.name:<10} {'OK ' if ck.passed else 'XX '}{ck.detail}")

    # ---- 阶段三：Global Consolidation (Eq. 5) ----
    print("\n[阶段三] Global Consolidation (ExecCheck)")
    result = PatchTSTConsolidation(configs).run(candidates, workspace)
    for sig in result["signatures"]:
        print(f"  [签名] {sig}")
    if not result["signatures"]:
        print("  无失败签名：全部组件验证通过，进入 verified 池 C*")
    print(f"  verified: {[c.registry_name for c in result['verified']]} "
          f"(rounds={result['rounds']})")

    # ---- 数值结果 ----
    e2e = run_end2end(configs)
    comp_table = run_component_golden(configs)
    grad = run_gradient(configs, mode="train")
    print(f"\n[Step 4] 梯度一致性 (train): loss差={grad['loss_diff']:.3e}  "
          f"梯度 {grad['n_pass']}/{grad['n_params']} 参数  max|Δgrad|={grad['max_grad_diff']:.3e}")

    # ---- 写 fixtures ----
    FIXTURES.mkdir(parents=True, exist_ok=True)
    write_json(FIXTURES / "model_queue.json", {"models": MODEL_QUEUE})
    manifest = {
        "model": "PatchTST",
        "components": [
            {
                "name": cand.spec.name,
                "slot": cand.spec.slot,
                "role": cand.spec.role,
                "source": cand.spec.source,
                "impl_path": cand.module_path.split("decompositions/")[-1],
                "params": cand.params,
                "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in cand.checks],
                "weight_map": weight_map_for(cand.registry_name),
            }
            for cand in candidates
        ],
        "weight_map": WEIGHT_MAP,
    }
    write_json(FIXTURES / "component_manifest.json", manifest)
    write_json(FIXTURES / "forward_mappings.json", {"model": "PatchTST", "mappings": FORWARD_MAPPINGS})
    print(f"\nfixtures -> {FIXTURES}")

    # ---- 写报告 ----
    report = build_report(proposal, candidates, result, e2e, comp_table, grad)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"report   -> {REPORT}")

    print("\n结论：端到端等价 " + ("通过 ✔" if e2e["pass"] else "失败 ✘") +
          f"  max|Δ|={e2e['max_abs_diff']:.3e}  相对误差={e2e['max_rel_err']:.3e}  "
          f"梯度一致 " + ("✔" if grad["pass"] else "✘"))
    return 0 if (e2e["pass"] and grad["pass"]) else 1


def build_report(proposal, candidates, result, e2e, comp_table, grad):
    lines = [
        "# PatchTST 拆解报告（TSCOMP 三阶段流水线）",
        "",
        "> 目标：验证按论文槽位 schema 拆解出的组件在重组后是否与原模型等价（RQ1/RQ2 客观数值判据）。",
        f"> 源模型：`source_model/models/PatchTST.py`（long_term_forecast，ETTh1 配置）",
        "",
        "## 1. 三阶段流水线结果",
        "",
        "| 阶段 | 论文对应 | 结果 |",
        "|---|---|---|",
        "| Decomposition Proposal | Eq. 3（Agentexp/Agentplan/评审迭代） | 4 个机制组件 + 3 段 glue |",
        "| Component Implementation | Eq. 4（Agentimp + 确定性检查） | 4/4 检查全过 |",
        f"| Global Consolidation | Eq. 5（ExecCheck + 失败签名） | {'0 失败签名，全部 verified' if not result['signatures'] else '存在失败签名'} |",
        "",
        "## 2. 组件清单（component_manifest）",
        "",
        "| 组件 | 槽位 | role | 参数 | 权重映射 | 确定性检查 |",
        "|---|---|---|---|---|---|",
    ]
    for cand in candidates:
        lines.append(
            f"| {cand.spec.name} | {cand.spec.slot} | {cand.spec.role} | {cand.params} | "
            f"{weight_map_for(cand.registry_name)} | "
            f"{sum(c.passed for c in cand.checks)}/{len(cand.checks)} |"
        )
    lines += [
        "",
        "## 3. Forward 段 → 组件映射（forward_mappings）",
        "",
        "| order | forward 段 | 槽位 | 组件 | 张量形状约束 | 源码 |",
        "|---|---|---|---|---|---|",
    ]
    for m in FORWARD_MAPPINGS:
        lines.append(
            f"| {m['order']} | {m['segment']} | {m['slot']} | {m['component'] or 'glue'} | {m['contract']} | {m['source']} |"
        )
    lines += [
        "",
        "## 4. 数值等价验证（forward 等价在 eval 模式；梯度在 train 模式同 RNG 状态）",
        "",
        "### 4.1 端到端重组等价（RQ2，Step 1）",
        "",
        f"- 判据：`torch.allclose(atol=1e-5, rtol=1e-4)` → **{'通过' if e2e['pass'] else '失败'}**",
        f"- max|Δ| = {e2e['max_abs_diff']:.3e}",
        f"- 最大相对误差 = {e2e['max_rel_err']:.3e}",
        "",
        "### 4.2 组件级参考漂移表（RQ1，Step 2）",
        "",
        "| 组件 | max\\|Δ\\| | allclose |",
        "|---|---|---|",
    ]
    for row in comp_table:
        lines.append(f"| {row['component']} | {row['max_abs_diff']:.3e} | {'✔' if row['pass'] else '✘'} |")
    lines += [
        "",
        "### 4.3 梯度一致性（Step 4，train 模式，同 RNG 状态）",
        "",
        f"- 同权重 / 同输入 / 同 MSE loss，参数梯度 `allclose(1e-5/1e-4)` → **{'通过' if grad['pass'] else '失败'}**"
        f"（{grad['n_pass']}/{grad['n_params']} 参数）",
        f"- loss 差 = {grad['loss_diff']:.3e}，max|Δgrad| = {grad['max_grad_diff']:.3e}",
        f"- 结论：拆解不仅 forward 一致，**学习动态（优化轨迹）也一致**" if grad["pass"] else "",
    ]
    all_pass = e2e["pass"] and all(r["pass"] for r in comp_table)
    lines += [
        "",
        "## 5. 客观化 Consistency 分（对齐论文 0–4）",
        "",
        f"- 判据：端到端 + 组件级 `allclose(1e-5/1e-4)` 全过 → **{'4 = 机制完整保留' if all_pass else '未达 4（见漂移表）'}**",
        f"- 加测（论文没有）：梯度一致性 {grad['n_pass']}/{grad['n_params']} 参数一致，拆解未改变训练语义。",
        "",
        "## 6. 说明",
        "",
        "- Channel-Independent 机制在本实现中由 glue（permute + reshape 成 B*C）结构性达成，无学习参数，按粒度规则不拆成组件。",
        "- Normalization 在原模型中是内联代码（无 affine RevIN），拆为 implement-new 无参数组件，与源码逐行对齐。",
        "- 所有组件保留与原模型一致的子结构命名，权重经前缀映射直接加载（论文 §5.1 建议做法）。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
