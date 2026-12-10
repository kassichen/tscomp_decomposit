"""汇总报告生成：读三阶段的 fixtures，产出一份 markdown 报告（供工作汇报）。

用法：python report.py --group exp  （默认 exp；也可 ctrl / exp-mock 等）

读的 fixtures（缺失则相应章节标"未生成"）：
  llm_proposal_{group}.json       —— 阶段一 proposal
  stage2_{group}.json             —— 阶段二 checks / 权重覆盖 / fwm 检查
  llm_forward_mappings_{group}.json
  llm_weight_map_{group}.json
  stage3_instantiate_{group}.json —— 阶段三实例化
  stage3_load_{group}.json        —— 阶段三加载权重
  stage3_verify_{group}.json      —— 阶段三数值验证
输出：reports/experiment_report_{group}.md
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
REPORTS = HERE.parent.parent / "reports"


def _load(name):
    p = FIXTURES / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _md_table(headers, rows):
    # 单元格里的 | 转义成 \|，避免撑破 markdown 表格
    def esc(c):
        return str(c).replace("|", "\\|")

    lines = ["| " + " | ".join(esc(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        lines.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(lines)


def _short_error(err: str) -> str:
    """把原始 PyTorch 报错压缩成一句简短中文原因。"""
    if not err:
        return ""
    if "statistics not set" in err or "statistic" in err:
        return "统计量未传递（norm/denorm 拆两组件）"
    if "size of tensor" in err or "must match" in err or "shape" in err.lower():
        return "形状失配（glue 与组件接口不一致）"
    if "reshape" in err or "unfold" in err:
        return "形状失配（组件期望输入不符）"
    return err[:40]


def build_report(group: str) -> str:
    prop = _load(f"llm_proposal_{group}.json")
    stage2 = _load(f"stage2_{group}.json")
    fwm = _load(f"llm_forward_mappings_{group}.json")
    wmap = _load(f"llm_weight_map_{group}.json")
    inst = _load(f"stage3_instantiate_{group}.json")
    loadr = _load(f"stage3_load_{group}.json")
    verify = _load(f"stage3_verify_{group}.json")

    L = [f"# 两对照实验报告 —— {group} 组", ""]

    # 阶段一
    L += ["## 阶段一 Decomposition Proposal", ""]
    if prop:
        rows = [[c.get("name"), c.get("slot"), c.get("role"),
                 len(c.get("weight_keys", [])), c.get("source_module") or "inline"]
                for c in prop.get("components", [])]
        L.append(_md_table(["组件", "槽位", "role", "weight_keys 数", "source_module"], rows))
        if stage2 and stage2.get("weight_coverage"):
            wc = stage2["weight_coverage"]
            L.append(f"\n- 权重覆盖：**{wc['assigned']}/{wc['total']}** key 已划分")
        L.append("\n> **说明**：阶段一 LLM 读源码识别机制、规划出组件划分。"
                 "上表列出每个组件的名称、槽位、role、对应原模型子模块（source_module，inline 表示内联代码）"
                 "及拥有的权重 key 数；权重覆盖 N/N 表示原模型所有参数都被划分到某个组件。")
    else:
        L.append("_未生成_")
    L.append("")

    # 阶段二
    L += ["## 阶段二 Component Implementation", ""]
    if stage2:
        rows = [[c["name"], c["params"],
                 f"{sum(ch['passed'] for ch in c['checks'])}/{len(c['checks'])}",
                 "PASS" if all(ch["passed"] for ch in c["checks"]) else "FAIL"]
                for c in stage2.get("components", [])]
        L.append(_md_table(["组件", "参数数", "确定性检查", "结果"], rows))
        if stage2.get("fwm_checks"):
            frows = [[f["name"], "OK" if f["passed"] else "XX"] for f in stage2["fwm_checks"]]
            L.append("\n**forwardMappings 确定性检查**\n")
            L.append(_md_table(["检查", "结果"], frows))
        L.append("\n> **说明**：阶段二 LLM 按阶段一的组件声明生成每个组件的代码（.py 文件），"
                 "由确定性检查（语法/导入/注册）把关，LLM 不能绕过；同时生成 forwardMappings——"
                 "原模型 forward 每一段映射到组件或 glue 的装配分段表（见下一节）。")
    else:
        L.append("_未生成_")
    L.append("")

    # forwardMappings
    L += ["## 阶段二 forwardMappings", ""]
    if fwm:
        rows = [[m.get("segment"), m.get("slot"), m.get("component") or "glue"]
                for m in fwm.get("mappings", [])]
        L.append(_md_table(["forward 段", "槽位", "组件"], rows))
        L.append("\n> **说明**：这张表是「原模型 forward 每一步 → 谁负责」的装配分段表。"
                 "列表顺序 = 装配顺序；`组件` 为空表示该段是 glue（只做 reshape/permute 这类纯形状变换，不算组件），"
                 "装配时由 glue 的 op 操作把相邻组件接起来。")
    else:
        L.append("_未生成_")
    L.append("")

    # 阶段三
    L += ["## 阶段三 数值验证", ""]
    L.append("> **说明**：阶段三把组件实例化、按 forwardMappings 装配回完整模型、加载原模型权重，"
             "再做两条数值验证——端到端 allclose（Step 1，整体是否等价）+ 组件级参考（Step 2，逐组件定位漂移）。")
    L.append("")
    if inst:
        rows = [[n, r.get("params"), "OK" if r.get("ok") else "FAIL: " + str(r.get("error", ""))[:60]]
                for n, r in inst.items()]
        L.append("### 实例化\n")
        L.append(_md_table(["组件", "参数数", "结果"], rows))
        L.append("")
    if loadr:
        rows = [[n, r.get("aligned"), r.get("loaded"),
                 "OK" if r.get("loaded") else str(r.get("error", ""))[:60]]
                for n, r in loadr.items()]
        L.append("### 加载权重\n")
        L.append(_md_table(["组件", "aligned", "loaded", "说明"], rows))
        L.append("")
    if verify:
        e2e = verify.get("end2end", {})
        L.append("### 端到端 allclose（Step 1）\n")
        if e2e.get("error"):
            L.append(f"- 结果：**FAIL（装配失败）** —— {e2e['error']}")
        else:
            L.append(f"- 判据 `allclose(1e-5/1e-4)`：**{'PASS' if e2e.get('pass') else 'FAIL'}**")
            L.append(f"- max|Δ| = {e2e.get('max_abs_diff') or 0:.3e}")
            L.append(f"- 最大相对误差 = {e2e.get('max_rel_err') or 0:.3e}")
        L.append("")
        comps = verify.get("components", [])
        if comps:
            L.append("### 组件级参考漂移表（Step 2）\n")
            rows = []
            for c in comps:
                if c.get("error"):
                    rows.append([c["component"], "—", "FAIL", _short_error(c["error"])])
                else:
                    rows.append([c["component"], f"{c['max_abs_diff']:.3e}",
                                 "PASS" if c["pass"] else "FAIL", ""])
            L.append(_md_table(["组件", "maxΔ", "结果", "说明"], rows))
            # 说明：inline 组件不在漂移表内
            L.append("\n> 注：inline 组件（如 norm/denorm）在原模型中是内联代码、没有独立子模块，"
                     "无法挂 forward_hook 做组件级验证，故不在本表内；其语义漂移由端到端 FAIL 的报错暴露"
                     "（如 `statistics not set`）。")
    else:
        L.append("_未生成_")
    L.append("")

    # 结果说明
    L += ["## 结果说明", "", "### 指标含义", ""]
    L.append("- **端到端 allclose（Step 1）**：把组件按 forwardMappings 重新装配成 f_c，与原模型 M 在"
            "相同权重、相同输入下比较输出。FAIL 说明重组后与原模型数值不等价（拆解引入语义漂移）。")
    L.append("- **组件级参考漂移表（Step 2）**：逐组件比较「组件输出」vs「原模型对应段的参考中间张量」。"
            "PASS = 该组件逐位忠实（max|Δ|=0）；FAIL = 该组件接口失配或机制实现有偏差。")
    L.append("- **权重 aligned**：组件参数结构（key/形状）能否与原模型一一对应；aligned=True 表示权重可直灌。")
    L.append("")
    L += ["### 本次结果摘要", ""]
    if verify and verify.get("components"):
        comps = verify.get("components", [])
        n_pass = sum(1 for c in comps if c.get("pass"))
        L.append(f"- 组件级参考：{n_pass} 个组件逐位 PASS，{len(comps) - n_pass} 个组件 FAIL。")
    if loadr:
        n_aligned = sum(1 for r in loadr.values() if r.get("aligned"))
        L.append(f"- 权重加载：{n_aligned}/{len(loadr)} 组件 aligned。")
    if verify and verify.get("end2end"):
        e2e = verify["end2end"]
        if e2e.get("error"):
            L.append(f"- 端到端：**FAIL（装配失败）** —— {e2e['error']}")
        elif e2e.get("pass"):
            L.append("- 端到端：PASS（拆解重组后与原模型数值等价）。")
        else:
            L.append(f"- 端到端：FAIL（max|Δ|={e2e.get('max_abs_diff')}，存在数值漂移）。")
    L.append("")
    L += ["### 常见失败模式", ""]
    L.append("- **statistics not set**：norm/denorm 被拆成两个组件，统计量（mean/stdev）无法跨组件传递，"
            "反标准化失效（inline 代码拆成组件时常见的语义断裂）。")
    L.append("- **shape 失配（如 7 vs 14、7 vs 96）**：forwardMappings 的 glue 操作（permute/reshape）与"
            "组件 forward 的输入形状不一致——LLM 的装配分段表和组件实现接口没对齐。")
    L.append("")

    # 结论
    L += ["## 结论", ""]
    if verify and verify.get("end2end"):
        e2e = verify["end2end"]
        if e2e.get("error"):
            L.append("- 装配失败（组件接口失配），无法完成端到端数值等价验证；组件级漂移表见上。")
        elif e2e.get("pass"):
            L.append("- 端到端等价通过，LLM 拆解在数值上准确还原了原模型。")
        else:
            L.append("- 端到端等价 **未通过**（存在语义漂移），组件级漂移表见上，可定位漂移来源。")
    else:
        L.append("- 阶段三未运行（`python stage3.py --group {}`）。".format(group))
    return "\n".join(L) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="exp")
    args = parser.parse_args()
    report = build_report(args.group)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"experiment_report_{args.group}.md"
    out.write_text(report, encoding="utf-8")
    print(f"报告已生成 -> {out}")


if __name__ == "__main__":
    main()
