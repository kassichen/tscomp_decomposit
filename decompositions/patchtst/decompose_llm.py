"""两对照实验驱动：LLM 阶段一（Proposal）+ LLM 阶段二（Implementation）。

  实验组 (--group exp) : 阶段一划分权重结构（weight_keys，覆盖检查），阶段二输入权重结构约束
  对照组 (--group ctrl): 阶段一不划分权重结构，阶段二不输入，自由实现

阶段三验证暂缓（对照组的验证单独设计）。

用法：
  python decompose_llm.py --group exp --mock      # 离线回放人工参考，验证全链路
  python decompose_llm.py --group exp             # 真实调用 LLM
  python decompose_llm.py --group ctrl            # 对照组

产物：
  fixtures/llm_proposal_{group}.json          —— 阶段一 Proposal（exp 含 weight_keys）
  fixtures/llm_forward_mappings_{group}.json  —— 阶段二 forwardMappings
  generated_components/{group}/*.py           —— 阶段二 LLM 生成的组件代码
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (str(ROOT), str(HERE), str(HERE / "components"), str(HERE / "source_model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework import LLMClient, MockClient, to_json, write_json  # noqa: E402
from framework.llm_stage1 import LLMDecompositionProposal  # noqa: E402
from framework.llm_stage2 import LLMComponentImplementation  # noqa: E402
from framework.runlog import RecordingLLM, RunRecorder  # noqa: E402
from framework.shape_probe import ShapeProbe  # noqa: E402
from llm_proposal import read_source_files  # noqa: E402
from proposal import build_evidence, build_proposal  # noqa: E402
from config import build_config  # noqa: E402

FIXTURES = HERE / "fixtures"
GEN_DIR = HERE / "generated_components"
RUNS = ROOT / "reports" / "runs"

# 人工参考（仅用于 mock 离线回放与对照，不是验证判据）
COMPONENT_FILES = {
    "Normalization": "normalization.py",
    "Tokenization": "tokenization.py",
    "Backbone": "backbone.py",
    "OutputHead": "output_head.py",
}
SLOT_FOR_NAME = {
    "Normalization": "normalization",
    "Tokenization": "embedding",
    "Backbone": "backbone",
    "OutputHead": "output_head",
}
MANUAL_FORWARD_MAPPINGS = [
    {"segment": "norm", "slot": "normalization", "component": "Normalization",
     "contract": "(B,L,C)->(B,L,C)", "op": None},
    {"segment": "permute", "slot": "glue", "component": None,
     "contract": "(B,L,C)->(B,C,L)", "op": [{"op": "permute", "dims": [0, 2, 1]}]},
    {"segment": "patching+input encoding", "slot": "embedding", "component": "Tokenization",
     "contract": "(B,C,L)->(B*C,Np,d)", "op": None},
    {"segment": "encoder", "slot": "backbone", "component": "Backbone",
     "contract": "(B*C,Np,d)->(B*C,Np,d)", "op": None},
    {"segment": "reshape+permute", "slot": "glue", "component": None,
     "contract": "(B*C,Np,d)->(B,C,d,Np)",
     "op": [{"op": "reshape", "shape": ["B", "C", "Np", "d"]},
            {"op": "permute", "dims": [0, 1, 3, 2]}]},
    {"segment": "flatten head", "slot": "output_head", "component": "OutputHead",
     "contract": "(B,C,d,Np)->(B,C,H)", "op": None},
    {"segment": "permute", "slot": "glue", "component": None,
     "contract": "(B,C,H)->(B,H,C)", "op": [{"op": "permute", "dims": [0, 2, 1]}]},
    {"segment": "denorm", "slot": "reverse_norm", "component": "Normalization",
     "contract": "(B,H,C)->(B,H,C)", "op": None},
]


def load_state_dict_shapes(checkpoint: str) -> dict:
    """取原模型的权重结构（key -> shape）。

    优先实例化原模型后确定性 dump（需 torch）；若本机没装 torch，则回退到仓库里
    已经提交的同一份快照 fixtures/state_dict_shapes.json ——权重结构是模型固有属性、
    与训练无关，复用快照不改变实验语义，只省掉一次重复计算。
    """
    try:
        from dump_state_dict import dump_shapes
    except ImportError as exc:
        snap = FIXTURES / "state_dict_shapes.json"
        if not snap.exists():
            raise SystemExit(
                f"无法 dump 权重结构：{exc}；且 {snap} 不存在。请先 pip install torch"
            ) from exc
        shapes = json.loads(snap.read_text(encoding="utf-8"))
        print(f"[回退] 本机无 torch（{exc}），改用仓库快照 "
              f"fixtures/state_dict_shapes.json（{len(shapes)} 个 key）")
        return shapes
    return dump_shapes(checkpoint)


def manual_weight_partition(shapes: dict) -> dict[str, list[str]]:
    """人工参考的权重划分（仅 mock 回放用）：按子模块前缀归到 4 个组件。"""
    return {
        "Normalization": [],
        "Tokenization": [k for k in shapes if k.startswith("patch_embedding.")],
        "Backbone": [k for k in shapes if k.startswith("encoder.")],
        "OutputHead": [k for k in shapes if k.startswith("head.")],
    }


def read_reference_impls() -> dict[str, str]:
    """手写组件代码作为「同槽位参考实现」（论文 Agent 4 的输入之一），按组件名和槽位双键。"""
    refs = {}
    comp_dir = HERE / "components"
    for name, file in COMPONENT_FILES.items():
        code = (comp_dir / file).read_text(encoding="utf-8")
        refs[name] = code
        refs[SLOT_FOR_NAME[name]] = code
    return refs


def build_mock_responses(use_weight_structure: bool, state_dict_shapes: dict) -> list[str]:
    """离线回放：阶段一/二都返回人工参考产物。"""
    responses = [to_json(build_evidence())]
    prop = build_proposal()
    if use_weight_structure:
        part = manual_weight_partition(state_dict_shapes)
        for c in prop.components:
            c.weight_keys = part.get(c.name, [])
    responses.append(to_json(prop))
    # 阶段二调用顺序：implement() 先逐个生成组件代码，run() 再逐个语义评审（无问题）
    for name in prop.components:
        code = (HERE / "components" / COMPONENT_FILES[name.name]).read_text(encoding="utf-8")
        responses.append(to_json({"code": code}))
    for _ in prop.components:
        responses.append(to_json({"concerns": []}))
    responses.append(to_json({"mappings": MANUAL_FORWARD_MAPPINGS}))
    return responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["exp", "ctrl"], default="exp")
    parser.add_argument("--mock", action="store_true", help="离线回放人工参考，不联网")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--provider", choices=["anthropic", "openai"], default=None,
                        help="接口协议：anthropic=Messages API；openai=Chat Completions"
                             "（默认读 LLM_PROVIDER 环境变量或 llm_config.json）")
    parser.add_argument("--api-key", type=str, default=None,
                        help="LLM 的 API key（默认读 LLM_API_KEY / OPENAI_API_KEY / ANTHROPIC_AUTH_TOKEN）")
    parser.add_argument("--base-url", type=str, default=None,
                        help="兼容端点（默认读 LLM_BASE_URL / OPENAI_BASE_URL / ANTHROPIC_BASE_URL）")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="单次回复的输出上限（默认取 llm_config.json / 环境变量；"
                             "deepseek-chat 上限 8192，deepseek-reasoner 可到 64K）")
    parser.add_argument("--thinking-budget", type=int, default=10000,
                        help="限制 thinking 预算 token 数（避免思考吃满 max_tokens 导致正文为空）")
    parser.add_argument("--profile", choices=["fast", "paper"], default="fast",
                        help="fast=优化版（固定内容前置以命中前缀缓存 + 组件并发）；"
                             "paper=保持优化前的 prompt 顺序与串行执行，"
                             "用于和论文/历史结果逐字对照")
    parser.add_argument("--workers", type=int, default=4,
                        help="阶段二「组件生成 / 语义评审 / 修复」的并发度（1=串行；仅 --profile fast 生效）")
    parser.add_argument("--rp", type=int, default=3)
    parser.add_argument("--checkpoint", type=str,
                        default=str(HERE / "checkpoints" / "patchtst_etth1.pt"))
    parser.add_argument("--run-id", default=None,
                        help="本次 run 的记录目录名（默认时间戳；产物在 reports/runs/<run_id>/）")
    args = parser.parse_args()

    use_ws = args.group == "exp"
    group = args.group + ("-mock" if args.mock else "")   # 文件名用 group：mock 与真实产物隔离
    print("=" * 72)
    print(f"两对照实验 —— 组别: {args.group}  (权重结构: {'固定' if use_ws else '不固定'})")
    if args.profile == "fast":
        print(f"运行模式: fast  (prompt 前缀缓存布局 + 阶段二并发 {args.workers} 路)")
    else:
        print("运行模式: paper (原始 prompt 顺序 + 串行，可与此前结果逐字对照)")
    print("=" * 72)

    # ---- 权重结构（实验组）：确定性 dump 完整 key+shape 清单 ----
    # args.checkpoint = 训练好的原模型权重文件（train.py 产出，checkpoints/patchtst_etth1.pt）
    # dump_shapes 只取「key 名 + 形状」（结构），数值阶段三才用；对照组(ctrl)不 dump。
    state_dict_shapes = None
    if use_ws:
        state_dict_shapes = load_state_dict_shapes(args.checkpoint)
        print(f"[确定性 dump] state_dict 共 {len(state_dict_shapes)} 个 key")
        write_json(FIXTURES / "state_dict_shapes.json", state_dict_shapes)

    # ---- LLM 客户端 ----
    if args.mock:
        llm = MockClient(build_mock_responses(use_ws, state_dict_shapes or {}))
        print("[mock] 离线回放人工参考（不联网）")
    else:
        llm = LLMClient(base_url=args.base_url, api_key=args.api_key,
                        model=args.model, max_tokens=args.max_tokens,
                        thinking_budget=args.thinking_budget,
                        provider=args.provider)
        print(f"[LLM] provider={llm.provider}  model={llm.model}")
        print(f"       端点={llm._endpoint()}")
        if llm.provider == "openai":
            print("[提示] OpenAI 协议下 thinking 预算不生效；若正文为空请调大 --max-tokens")

    # source_files = {文件路径: 文件全文}，读自 source_model/ 的 4 个源文件
    # （models/PatchTST.py + layers/Embed.py + Transformer_EncDec.py + SelfAttention_Family.py）
    # 作为「源码」拼进阶段一/二 的 prompt，是 agent 的阅读材料。
    source_files = read_source_files()

    # ---- 过程记录 + 形状门 ----
    # 记录：每次 LLM 往返、每一版组件代码、每次分段表尝试都落到 reports/runs/<run_id>/
    # 形状门：阶段二生成完即按声明的输入形状真跑一遍 forward，形状不符当轮修复
    rec = RunRecorder(RUNS, run_id=args.run_id,
                      manifest={"kind": "patchtst_decompose", "group": group,
                                "profile": args.profile, "workers": args.workers,
                                "mock": bool(args.mock), "shape_gate": True})
    llm = RecordingLLM(llm, rec, ctx={"model": "PatchTST", "model_key": group})
    pcfg = build_config()
    # mock 是「离线回放人工参考」的管线自测，人工参考的构造签名（如 OutputHead(n_vars,nf,...)）
    # 本就不遵循 LLM 的 __init__(configs) 约定，跑形状门只会报无关的实例化错；真实 run 才开。
    probe = None if args.mock else ShapeProbe(
        {"B": 4, "C": pcfg.enc_in, "L": pcfg.seq_len, "H": pcfg.pred_len,
         "d": pcfg.d_model,
         "Np": int((pcfg.seq_len - pcfg.patch_len) / pcfg.stride + 2)},
        build_config)

    # ---- 阶段一：LLM Proposal（实验组划分权重结构 + 覆盖检查）----
    print("\n[阶段一] LLM Decomposition Proposal")
    stage1 = LLMDecompositionProposal(
        llm=llm, source_files=source_files, model_name="PatchTST", rp=args.rp,
        use_weight_structure=use_ws, state_dict_shapes=state_dict_shapes,
    )
    workspace: dict = {}        # 共享工作区，用来存放已经注册的组件


    proposal = stage1.run(model=None, pool=workspace)
    # explore(model) --识别机制（evidence）:
    #                   把源码全文拼进 prompt, 
    #                   JSON 对模型组件的语言文字描述结构化成字典
    # propose(evidence,pool) --规划组件 ：
    #                   prompt = 识别出来的机制 + 5 个槽位（CombinationTS 五阶段：input_transform / embedding / encoder / decoder / output_transform，带张量约束） + 粒度规则（拆解的约束，文字文本形式） +（实验组）41 个 key 清单，
    #                   LLM 返回 JSON → _parse_proposal 转成 Proposal对象，包含模型名，组件声明列表，纯形状变换段，评审记录
    # review(proposal) -- 确定性校验 ：对llm拆解出来的组件校验，槽位标签是否在5个规定的里面（input_transform / embedding / encoder / decoder / output_transform），对组件的代码来源标签role做检验（inplement-new，reuse）
    # refine(proposal,evidence,concerns) --带问题重新规划:
    #                   prompt = 原 propose prompt + 组件机制 + 未通过的确定性校验

    """
    源码(source_files) ──explore(LLM)──▶ Evidence ──propose(LLM)──▶ Proposal
                                                                   │
                                                    review(确定性) 有问题？
                                                     ↓ 是            ↓ 否
                                              refine(LLM 重新规划)   返回 proposal
                                                     └──▶ 再 review
    """

    print(to_json(proposal))
    FIXTURES.mkdir(parents=True, exist_ok=True) # 定义的Path对象
    write_json(FIXTURES / f"llm_proposal_{group}.json", proposal)
    assigned = sum(len(c.weight_keys) for c in proposal.components)
    if use_ws:
        print(f"  权重覆盖：{assigned}/{len(state_dict_shapes)} key 已划分")

    # ---- 阶段二：LLM Implementation（生成组件代码 + forwardMappings）----
    print("\n[阶段二] LLM Component Implementation")
    # 清理 output_dir：避免上次 run 的旧组件文件（组件名每次可能不同）混入
    out_dir = GEN_DIR / group
    if out_dir.exists():
        shutil.rmtree(out_dir)
    # 初始化生成组件代码的对象
    stage2 = LLMComponentImplementation(
        llm=llm, source_files=source_files, model_name="PatchTST",
        use_weight_structure=use_ws, state_dict_shapes=state_dict_shapes,
        reference_impls=read_reference_impls(),
        output_dir=out_dir,
        prompt_layout="cached" if args.profile == "fast" else "legacy",
        max_workers=args.workers if args.profile == "fast" else 1,
        shape_probe=probe, recorder=rec,
        record_ctx={"model": "PatchTST", "model_key": group},
    )

    
    # implement(): llm逐个生成组件代码->写文件->importlib加载（把llm返回的代码字符串转成能调用的类）-> 得到candidate列表
    # code_review(): llm评审代码是否准确实现组件机制->返回问题列表
    # repair(): llm 带问题重新生成代码->覆盖文件->重新加载
    # contract_checks():确定性检查：语法/导入/注册

    # prompt拼装6个函数：
    # _impl_system() / _impl_user(spec)：生成组件代码的 prompt
    # _fwm_system() / _fwm_user(proposal, failures)：生成 forwardMappings 的 prompt，后续根据forwardMappings拼装组件回模型
    # _review_system() / _review_user(cand)：语意评审prompt

    # _generate_component(spec, extra)：调用llm生成单个组件代码
    # _write_component(name, code)：把代码字符串写成 .py 文件
    # _load_component(path, name)：importlib 动态加载 .py，取出类（staticmethod）
    # generate_forward_mappings(proposal)： 
    #                   llm生成forward每段映射， list[ForwardMapping] —— 一个 ForwardMapping 对象的列表，每个对象描述"原模型 forward 的一段映射到哪"
    #                   forwardmapping: forward段名，功能槽位，组件名，张量约束
    # check_forward_mappings(proposal)： 确定性兜底检查（槽位/组件引用/glue/glue 算子/
    #   glue 形状推演/覆盖/段间衔接/首末边界/组件形状与提案一致/跨段状态闭合/状态声明完整性）
    
    candidates = stage2.run(proposal, workspace)
    # 输入proposal阶段1的拆解方案，要拆解的组件字典
    # list[Candidate] —— 每个组件一个 Candidate 对象，记录"这个组件的实现情况"
    # condidate对象属性： 阶段一的组件声明对象，生成的组件代码文件路径，组件名，参数数，语法/导入/注册检验结果

    """
    ① implement  →  一次性生成所有组件的候选（Candidate 列表）
    ② 对每个候选：
    contract_checks  →  确定性检查（语法/导入/注册）
    code_review      →  LLM 语义评审 → concerns
    ↓ while 循环（≤ rimpl 轮）：
        只要「检查没过 或 有评审问题」就：
        repair（带问题重新生成代码）→ 再检查 → 再评审
    ③ 返回所有候选
    """

    for cand in candidates:
        status = "PASS" if cand.all_checks_passed else "FAIL"
        print(f"  + {cand.registry_name:<14} params={cand.params:<8} checks={status}")
        for ck in cand.checks:
            print(f"      - {ck.name:<10} {'OK ' if ck.passed else 'XX '}{ck.detail}")
    # 持久化 weight_map（原模型 key → 组件内部 key），阶段三加载权重用
    weight_maps = {c.registry_name: c.weight_map for c in candidates}
    write_json(FIXTURES / f"llm_weight_map_{group}.json", weight_maps)
    # 调 LLM 生成 forward 每段映射；不通过也照样写入文件（对照组常败在这一步，失败本身是实验数据）
    fwm, fwm_ok = [], True
    try:
        fwm = stage2.generate_forward_mappings(proposal)
    except RuntimeError as exc:
        fwm_ok = False
        fwm = list(stage2.forward_mappings)      # 最后一次尝试的产出
        print(f"  [未通过] {exc}")
    for m in fwm:
        print(f"  * {m.segment:<22} slot={m.slot:<16} component={m.component}")
    print("  forwardMappings 确定性兜底检查：")
    fwm_checks = stage2.check_forward_mappings(proposal)
    for ck in fwm_checks:
        print(f"      - {ck.name:<24} {'OK ' if ck.passed else 'XX '}{ck.detail[:120]}")
    write_json(FIXTURES / f"llm_forward_mappings_{group}.json",
               {"passed": fwm_ok and all(c.passed for c in fwm_checks),
                "mappings": [vars(m) for m in fwm]})

    # 汇总阶段一二结果（供报告 / 工作汇报）
    write_json(FIXTURES / f"stage2_{group}.json", {
        "weight_coverage": {"assigned": assigned, "total": len(state_dict_shapes or {})},
        "components": [
            {"name": c.registry_name, "params": c.params,
             "checks": [{"name": ck.name, "passed": ck.passed, "detail": ck.detail} for ck in c.checks]}
            for c in candidates
        ],
        "fwm_checks": [{"name": ck.name, "passed": ck.passed, "detail": ck.detail} for ck in fwm_checks],
        "usage": dict(getattr(llm, "usage_totals", {})),
    })

    print(f"\n产物：fixtures/llm_proposal_{group}.json / "
          f"llm_forward_mappings_{group}.json / generated_components/{group}/")
    if hasattr(llm, "usage_summary"):
        print(llm.usage_summary())

    # 过程记录：proposal / 分段表 / 阶段二汇总 一并存进本次 run 目录
    rec.save_json(f"{group}/proposal.json",
                  json.loads((FIXTURES / f"llm_proposal_{group}.json").read_text(encoding="utf-8")))
    rec.save_json(f"{group}/fwm/final.json",
                  json.loads((FIXTURES / f"llm_forward_mappings_{group}.json").read_text(encoding="utf-8")))
    rec.save_json(f"{group}/report.json", {
        "model": "PatchTST", "key": group, "stage": "done",
        "components": [{"name": c.registry_name, "params": c.params,
                        "checks": [{"name": ck.name, "passed": ck.passed,
                                    "skipped": ck.skipped, "detail": ck.detail}
                                   for ck in c.checks]} for c in candidates],
        "fwm_passed": fwm_ok and all(c.passed for c in fwm_checks),
        "usage": dict(getattr(llm, "usage_totals", {})),
        "seconds": None})
    rec.write_manifest(results=[{"group": group, "fwm_passed": fwm_ok and all(c.passed for c in fwm_checks),
                                 "n_components": len(candidates),
                                 "shape_gate_failed": sum(
                                     1 for c in candidates for ck in c.checks
                                     if ck.name == "shape_run" and not ck.passed),
                                 "usage": dict(getattr(llm, "usage_totals", {}))}])
    rec.close()
    print(f"[记录] {rec.dir}")
    return 0

    

if __name__ == "__main__":
    sys.exit(main())
