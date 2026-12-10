"""把参考拆解结果与 LLM 运行结果合并成一张对比表（zoo/results/summary.csv）。"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

NOTES = {
    "MLP": "本轮 PASS：形状门+修复闭环补齐通道折叠段（上轮链断）",
    "DLinear": "并行两路+相加无法用线性链表达；新增状态声明检查也未收敛",
    "Transformer": "last_timestep 用 reshape [B,-1] 冒充取最后时刻，装配期折成 3072 维报错",
    "iTransformer": "本轮 PASS：分段表逐字复制组件声明形状（上轮改写了输入形状）",
    "GRU": "last_timestep 用 reshape [B*C,-1] 折成 3072 维，linear_head 维度不符",
    "PatchTST": "flatten_head 展平维序 Np·d vs d·Np，权重按转置读取，max|Δ|=2.47",
}


def code_versions(run_id: str, key: str) -> int:
    """该模型本次 run 里存下的组件代码版本数（v1 首版 + 每次修复一版）。"""
    d = RESULTS.parent / "runs" / str(run_id) / key / "components"
    if not d.is_dir():
        return 0
    return sum(1 for _ in d.glob("*/v*.py"))


def main():
    ref = {r["model"]: r for r in json.loads(
        (RESULTS / "reference_results.json").read_text(encoding="utf-8"))}
    rows = []
    for name, r in ref.items():
        p = RESULTS / f"llm_{r['key']}.json"
        llm = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        v = llm.get("verify") or {}
        u = llm.get("usage") or {}
        g = llm.get("shape_gate") or {}
        rows.append({
            "model": r["model"],
            "components": r["n_components"],
            "glue": r["n_glue"],
            "params": r["params"]["components"],
            "ref_max_abs_diff": r["end2end"]["max_abs_diff"],
            "ref_pass": r["pass"],
            "llm_stage": llm.get("stage", ""),
            "llm_max_abs_diff": v.get("max_abs_diff", ""),
            "llm_pass": v.get("pass"),
            "llm_shape_ok": g.get("ok", ""),
            "llm_shape_failed": g.get("failed", ""),
            "llm_shape_skipped": g.get("skipped", ""),
            "llm_versions": code_versions(llm.get("run_id", ""), r["key"]),
            "llm_calls": u.get("calls", ""),
            "llm_seconds": llm.get("seconds", ""),
            "llm_run_id": llm.get("run_id", ""),
            "llm_note": NOTES.get(r["model"], ""),
        })
    rows.sort(key=lambda x: x["model"])
    out = RESULTS / "summary.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
