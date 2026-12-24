"""Phase 2: Autoformer 叶子组件 -> 主链复合组件 可组合性（Composability）验证脚本。

在原 Autoformer 13 组件拆解产物（component_equivalence/runs/autoformer_20261204_022534，只读）上验证：
  - Test A: #6 (ProgressiveEncoderLayer) ≡ #4 (AutoCorrelationBlock) -> #1 -> #5 (ConvFeedForward) -> #1 (残差接线)
  - Test B: #8 (AutoformerEncoder)       ≡ #6 × e_layers -> #7 (SeasonalLayerNorm)
  - Test C: #8 (AutoformerEncoder)       ≡ 纯叶子 (#4,#1,#5,#1) × e_layers -> #7
  - Test D: #9 (ProgressiveDecoderLayer) ≡ #4(self)->#1 -> #4(cross)->#1 -> #5->#1 + trend_proj
  - Test E: #10 (AutoformerDecoder)      ≡ #9 × d_layers -> #7 -> out_proj (含趋势累加)
  - Test F: 整模预测前向                 ≡ 纯叶子拼装整模 (#2 -> #3 -> 叶子#8 -> 叶子#10 -> #11)

同时审计各组件源码中的真实 import/调用链 vs 逻辑包含关系，区分“逻辑对应”与“代码复用”。
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ORIG_RUN = REPO_ROOT / "component_equivalence" / "runs" / "autoformer_20261204_022534"
COMP_DIR = ORIG_RUN / "code" / "components"

sys.path.insert(0, str(HERE))
import verify_coarse as vc  # noqa: E402


def load_comp(filename: str, cls_name: str):
    if str(COMP_DIR) not in sys.path:
        sys.path.insert(0, str(COMP_DIR))
    mod = vc.load_module(COMP_DIR / filename, unique_name=f"af_leaf_{Path(filename).stem}")
    return getattr(mod, cls_name)


def transfer_by_prefix(comp: nn.Module, orig_sd: dict[str, torch.Tensor], prefix: str = "", remaps: dict[str, str] | None = None) -> list[str]:
    remaps = remaps or {}
    load_dict = {}
    unmapped = []
    comp_sd = comp.state_dict()
    for k, v in comp_sd.items():
        cand = k
        for old, new in remaps.items():
            cand = cand.replace(old, new)
        full = prefix + cand
        if full in orig_sd and orig_sd[full].shape == v.shape:
            load_dict[k] = orig_sd[full]
        else:
            unmapped.append(k)
    if comp_sd:
        comp.load_state_dict(load_dict, strict=len(unmapped) == 0)
    return unmapped


def audit_code_nesting() -> dict[str, Any]:
    """Inspect AST of all 13 Autoformer component files to separate logical nesting vs actual code imports."""
    audit = {}
    comp_files = sorted(COMP_DIR.glob("*.py"))
    comp_stems = {p.stem for p in comp_files}
    for p in comp_files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imports = []
        sibling_imports = []
        private_classes = []
        public_classes = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
                    if alias.name in comp_stems:
                        sibling_imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                imports.append(mod)
                if mod in comp_stems or mod.split(".")[-1] in comp_stems:
                    sibling_imports.append(mod)
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    private_classes.append(node.name)
                else:
                    public_classes.append(node.name)
        audit[p.name] = {
            "public_classes": public_classes,
            "private_inline_classes": private_classes,
            "sibling_component_imports": sorted(set(sibling_imports)),
            "reuses_leaf_via_import": len(sibling_imports) > 0,
        }
    return audit


def main() -> None:
    native_model, inputs, cfg = vc.build_native_model("autoformer", seed=42)
    orig_sd = native_model.state_dict()

    x_enc = inputs["x_enc"]
    x_mark_enc = inputs["x_mark_enc"]
    x_dec = inputs["x_dec"]
    x_mark_dec = inputs["x_mark_dec"]

    # Capture native intermediate tensors via hooks (must return None so outputs aren't overwritten)
    cap: dict[str, Any] = {}

    def _save(key: str, pick=None):
        def _hook(_m, _i, o):
            cap[key] = o if pick is None else pick(o)
        return _hook

    hooks = [
        native_model.enc_embedding.register_forward_hook(_save("enc_emb")),
        native_model.dec_embedding.register_forward_hook(_save("dec_emb")),
        native_model.encoder.register_forward_hook(_save("encoder_out", lambda o: o[0])),
        native_model.decoder.register_forward_hook(_save("decoder_out")),
    ]
    for idx, layer in enumerate(native_model.encoder.attn_layers):
        hooks.append(layer.register_forward_hook(_save(f"enc_layer_{idx}", lambda o: o[0])))
    for idx, layer in enumerate(native_model.decoder.layers):
        hooks.append(layer.register_forward_hook(_save(f"dec_layer_{idx}")))

    with torch.no_grad():
        native_forecast = native_model(x_enc, x_mark_enc, x_dec, x_mark_dec)
    for h in hooks:
        h.remove()

    # Load all component classes from original run
    SeriesDecomposition = load_comp("series_decomposition.py", "SeriesDecomposition")
    ForecastDualInitialization = load_comp("forecast_dual_initialization.py", "ForecastDualInitialization")
    DataEmbeddingWithoutPosition = load_comp("data_embedding_without_position.py", "DataEmbeddingWithoutPosition")
    AutoCorrelationBlock = load_comp("auto_correlation_block.py", "AutoCorrelationBlock")
    ConvFeedForward = load_comp("conv_feed_forward.py", "ConvFeedForward")
    ProgressiveEncoderLayer = load_comp("progressive_encoder_layer.py", "ProgressiveEncoderLayer")
    SeasonalLayerNorm = load_comp("seasonal_layer_norm.py", "SeasonalLayerNorm")
    AutoformerEncoder = load_comp("autoformer_encoder.py", "AutoformerEncoder")
    ProgressiveDecoderLayer = load_comp("progressive_decoder_layer.py", "ProgressiveDecoderLayer")
    AutoformerDecoder = load_comp("autoformer_decoder.py", "AutoformerDecoder")
    DualBranchReconstruction = load_comp("dual_branch_reconstruction.py", "DualBranchReconstruction")

    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Audit raw #4 AutoCorrelationBlock bug before testing patched composability
    # ------------------------------------------------------------------
    raw_ac = AutoCorrelationBlock(cfg.d_model, cfg.n_heads, factor=cfg.factor, attention_dropout=cfg.dropout).eval()
    assert not transfer_by_prefix(raw_ac, orig_sd, prefix="encoder.attn_layers.0.attention.")
    raw_ac_error = None
    try:
        with torch.no_grad():
            _ = raw_ac(cap["enc_emb"], cap["enc_emb"], cap["enc_emb"], attn_mask=None)
    except Exception as e:
        raw_ac_error = f"{type(e).__name__}: {e}"
    results["Test0_raw_#4_standalone_check"] = {
        "formula": "Raw unpatched #4 (AutoCorrelationBlock) forward on 3D (B, L, d_model)",
        "checks": [],
        "raw_error": raw_ac_error,
        "all_pass": raw_ac_error is None,
        "diagnosis": (
            "原 #4 auto_correlation_block.py 第 31 行误写 `_, S, _, _ = values.shape`（在 3D->4D view 之前按 4D 解包），"
            "导致 #4 无法直接参与叶子拼装；而 #6/#8 在原报告中通过是因为它们在各自文件内私自重写了 `_AutoCorrelationLayer`，未调用 #4。"
        ),
    }

    # Audit raw #5 ConvFeedForward bug before testing patched composability
    raw_ffn = ConvFeedForward(cfg.d_model, cfg.d_ff, dropout=cfg.dropout, activation=cfg.activation).eval()
    assert not transfer_by_prefix(raw_ffn, orig_sd, prefix="encoder.attn_layers.0.")
    with torch.no_grad():
        raw_ffn_out = raw_ffn(cap["enc_emb"])
    raw_ffn_shape_ok = tuple(raw_ffn_out.shape) == tuple(cap["enc_emb"].shape)
    results["Test0b_raw_#5_standalone_check"] = {
        "formula": "Raw unpatched #5 (ConvFeedForward) output shape on (B, L, d_model)",
        "checks": [],
        "expected_shape": list(cap["enc_emb"].shape),
        "got_shape": list(raw_ffn_out.shape),
        "all_pass": raw_ffn_shape_ok,
        "diagnosis": (
            "原 #5 conv_feed_forward.py 第 23 行误写 `.transpose(-1, 2)`（3D 张量上 dim -1 == dim 2 为空操作），"
            "导致输出形状为 (B, d_model, L) 而非 (B, L, d_model)，无法与残差 `x + y` 相加；"
            "而 #6/#8 因私自内联 conv1/conv2 未调用 #5，掩盖了该叶子缺陷。"
        ),
    }

    # Build 1-line patched #4 and #5 classes in memory (DO NOT modify original files)
    ac_src = (COMP_DIR / "auto_correlation_block.py").read_text(encoding="utf-8")
    ac_ns: dict[str, Any] = {}
    exec(compile(ac_src.replace("_, S, _, _ = values.shape", "_, S, _ = values.shape"), "<ac_patched>", "exec"), ac_ns)
    PatchedAutoCorrelationBlock = ac_ns["AutoCorrelationBlock"]

    ffn_src = (COMP_DIR / "conv_feed_forward.py").read_text(encoding="utf-8")
    ffn_ns: dict[str, Any] = {}
    exec(compile(ffn_src.replace("transpose(-1, 2)", "transpose(-1, 1)"), "<ffn_patched>", "exec"), ffn_ns)
    PatchedConvFeedForward = ffn_ns["ConvFeedForward"]

    # ------------------------------------------------------------------
    # Build leaf-composed EncoderLayer helper: #4(patched) -> residual -> #1 -> #5(patched) -> residual -> #1
    # ------------------------------------------------------------------
    def build_leaf_enc_layer(layer_idx: int):
        ac = PatchedAutoCorrelationBlock(cfg.d_model, cfg.n_heads, factor=cfg.factor, attention_dropout=cfg.dropout).eval()
        ffn = PatchedConvFeedForward(cfg.d_model, cfg.d_ff, dropout=cfg.dropout, activation=cfg.activation).eval()
        decomp1 = SeriesDecomposition(cfg.moving_avg).eval()
        decomp2 = SeriesDecomposition(cfg.moving_avg).eval()
        u1 = transfer_by_prefix(ac, orig_sd, prefix=f"encoder.attn_layers.{layer_idx}.attention.")
        u2 = transfer_by_prefix(ffn, orig_sd, prefix=f"encoder.attn_layers.{layer_idx}.")
        assert not u1 and not u2, f"Unmapped encoder leaf weights: {u1}, {u2}"

        def forward_leaf(x):
            new_x, attn = ac(x, x, x, attn_mask=None)
            x, _ = decomp1(x + new_x)
            y = ffn(x)
            res, _ = decomp2(x + y)
            return res, attn

        return forward_leaf

    def build_comp_enc_layer(layer_idx: int):
        pel = ProgressiveEncoderLayer(
            cfg.d_model, cfg.n_heads, d_ff=cfg.d_ff, moving_avg=cfg.moving_avg,
            dropout=cfg.dropout, activation=cfg.activation, factor=cfg.factor, attention_dropout=cfg.dropout
        ).eval()
        u = transfer_by_prefix(pel, orig_sd, prefix=f"encoder.attn_layers.{layer_idx}.")
        assert not u, f"Unmapped #6 weights: {u}"
        return pel

    # ---- Test A: #6 ≡ #4 -> #1 -> #5 -> #1 (per encoder layer) ----
    test_a_checks = []
    cur_in = cap["enc_emb"]
    for i in range(cfg.e_layers):
        leaf_layer = build_leaf_enc_layer(i)
        comp_layer = build_comp_enc_layer(i)
        with torch.no_grad():
            out_leaf, _ = leaf_layer(cur_in)
            out_comp, _ = comp_layer(cur_in)
        test_a_checks.append(vc.compare_tensors(f"layer{i}: leaves(#4->#1->#5->#1) vs #6", out_leaf, out_comp))
        test_a_checks.append(vc.compare_tensors(f"layer{i}: leaves(#4->#1->#5->#1) vs native", out_leaf, cap[f"enc_layer_{i}"]))
        cur_in = cap[f"enc_layer_{i}"]
    results["TestA_enc_layer_leaves_to_#6"] = {
        "formula": "#6 (ProgressiveEncoderLayer) ≡ #4 (AutoCorrelationBlock) -> res+#1 -> #5 (ConvFeedForward) -> res+#1",
        "checks": test_a_checks,
        "all_pass": all(c["allclose"] for c in test_a_checks),
    }

    # ---- Test B & C: #8 ≡ #6 × e_layers -> #7  AND  #8 ≡ leaves × e_layers -> #7 ----
    comp_encoder = AutoformerEncoder(
        cfg.e_layers, cfg.d_model, cfg.n_heads, d_ff=cfg.d_ff, moving_avg=cfg.moving_avg,
        dropout=cfg.dropout, activation=cfg.activation, factor=cfg.factor, attention_dropout=cfg.dropout
    ).eval()
    u_enc = transfer_by_prefix(comp_encoder, orig_sd, prefix="encoder.")
    assert not u_enc, f"Unmapped #8 weights: {u_enc}"

    enc_norm = SeasonalLayerNorm(cfg.d_model).eval()
    u_en = transfer_by_prefix(enc_norm, orig_sd, prefix="encoder.norm.")
    assert not u_en, f"Unmapped #7 enc_norm weights: {u_en}"

    with torch.no_grad():
        out_comp_enc, _ = comp_encoder(cap["enc_emb"])

        # B: #6 × e_layers -> #7
        h_b = cap["enc_emb"]
        for i in range(cfg.e_layers):
            h_b, _ = build_comp_enc_layer(i)(h_b)
        h_b = enc_norm(h_b)

        # C: pure leaves × e_layers -> #7
        h_c = cap["enc_emb"]
        for i in range(cfg.e_layers):
            h_c, _ = build_leaf_enc_layer(i)(h_c)
        h_c = enc_norm(h_c)

    results["TestB_enc_stack_#6_to_#8"] = {
        "formula": "#8 (AutoformerEncoder) ≡ #6 × e_layers -> #7 (SeasonalLayerNorm)",
        "checks": [
            vc.compare_tensors("#6×2->#7 vs #8", h_b, out_comp_enc),
            vc.compare_tensors("#6×2->#7 vs native encoder", h_b, cap["encoder_out"]),
        ],
        "all_pass": bool(torch.allclose(h_b, out_comp_enc, atol=1e-5, rtol=1e-5)),
    }
    results["TestC_enc_stack_pure_leaves_to_#8"] = {
        "formula": "#8 (AutoformerEncoder) ≡ (#4->#1->#5->#1) × e_layers -> #7",
        "checks": [
            vc.compare_tensors("pure_leaves×2->#7 vs #8", h_c, out_comp_enc),
            vc.compare_tensors("pure_leaves×2->#7 vs native encoder", h_c, cap["encoder_out"]),
        ],
        "all_pass": bool(torch.allclose(h_c, out_comp_enc, atol=1e-5, rtol=1e-5)),
    }

    # ---- Test D: #9 (ProgressiveDecoderLayer) ≡ #4(self)->#1 -> #4(cross)->#1 -> #5->#1 + trend_proj ----
    def build_leaf_dec_layer(layer_idx: int):
        sa = PatchedAutoCorrelationBlock(cfg.d_model, cfg.n_heads, factor=cfg.factor, attention_dropout=cfg.dropout).eval()
        ca = PatchedAutoCorrelationBlock(cfg.d_model, cfg.n_heads, factor=cfg.factor, attention_dropout=cfg.dropout).eval()
        ffn = PatchedConvFeedForward(cfg.d_model, cfg.d_ff, dropout=cfg.dropout, activation=cfg.activation).eval()
        d1 = SeriesDecomposition(cfg.moving_avg).eval()
        d2 = SeriesDecomposition(cfg.moving_avg).eval()
        d3 = SeriesDecomposition(cfg.moving_avg).eval()
        t_proj = nn.Conv1d(cfg.d_model, cfg.c_out, kernel_size=3, stride=1, padding=1, padding_mode="circular", bias=False).eval()
        assert not transfer_by_prefix(sa, orig_sd, prefix=f"decoder.layers.{layer_idx}.self_attention.")
        assert not transfer_by_prefix(ca, orig_sd, prefix=f"decoder.layers.{layer_idx}.cross_attention.")
        assert not transfer_by_prefix(ffn, orig_sd, prefix=f"decoder.layers.{layer_idx}.")
        assert not transfer_by_prefix(t_proj, orig_sd, prefix=f"decoder.layers.{layer_idx}.projection.")

        def forward_leaf(x, cross):
            x = x + sa(x, x, x)[0]
            x, trend1 = d1(x)
            x = x + ca(x, cross, cross)[0]
            x, trend2 = d2(x)
            y = ffn(x)
            x, trend3 = d3(x + y)
            residual_trend = trend1 + trend2 + trend3
            residual_trend = t_proj(residual_trend.permute(0, 2, 1)).transpose(1, 2)
            return x, residual_trend

        return forward_leaf

    pdl = ProgressiveDecoderLayer(
        cfg.d_model, cfg.c_out, cfg.n_heads, d_ff=cfg.d_ff, moving_avg=cfg.moving_avg,
        dropout=cfg.dropout, activation=cfg.activation, factor=cfg.factor, attention_dropout=cfg.dropout
    ).eval()
    assert not transfer_by_prefix(pdl, orig_sd, prefix="decoder.layers.0.")

    with torch.no_grad():
        leaf_d_s, leaf_d_t = build_leaf_dec_layer(0)(cap["dec_emb"], cap["encoder_out"])
        comp_d_s, comp_d_t = pdl(cap["dec_emb"], cap["encoder_out"])
        nat_d_s, nat_d_t = cap["dec_layer_0"]

    test_d_checks = [
        vc.compare_tensors("dec_layer0 seasonal: leaves vs #9", leaf_d_s, comp_d_s),
        vc.compare_tensors("dec_layer0 trend: leaves vs #9", leaf_d_t, comp_d_t),
        vc.compare_tensors("dec_layer0 seasonal: leaves vs native", leaf_d_s, nat_d_s),
        vc.compare_tensors("dec_layer0 trend: leaves vs native", leaf_d_t, nat_d_t),
    ]
    results["TestD_dec_layer_leaves_to_#9"] = {
        "formula": "#9 (ProgressiveDecoderLayer) ≡ #4(self)->#1 -> #4(cross)->#1 -> #5->#1 + trend_proj",
        "checks": test_d_checks,
        "all_pass": all(c["allclose"] for c in test_d_checks),
    }

    # ---- Test E: #10 (AutoformerDecoder) ≡ #9 × d_layers -> #7 -> out_proj ----
    comp_decoder = AutoformerDecoder(
        cfg.d_layers, cfg.d_model, cfg.c_out, cfg.n_heads, d_ff=cfg.d_ff, moving_avg=cfg.moving_avg,
        dropout=cfg.dropout, activation=cfg.activation, factor=cfg.factor, attention_dropout=cfg.dropout
    ).eval()
    assert not transfer_by_prefix(comp_decoder, orig_sd, prefix="decoder.")

    dec_norm = SeasonalLayerNorm(cfg.d_model).eval()
    assert not transfer_by_prefix(dec_norm, orig_sd, prefix="decoder.norm.")
    dec_out_proj = nn.Linear(cfg.d_model, cfg.c_out, bias=True).eval()
    assert not transfer_by_prefix(dec_out_proj, orig_sd, prefix="decoder.projection.")

    init_comp = ForecastDualInitialization(cfg.moving_avg, cfg.label_len, cfg.pred_len).eval()
    with torch.no_grad():
        seasonal_init, trend_init = init_comp(x_enc, x_dec)
        comp_dec_s, comp_dec_t = comp_decoder(cap["dec_emb"], cap["encoder_out"], trend=trend_init)

        # Stack #9 -> #7 -> dec_out_proj
        x_s, t_acc = cap["dec_emb"], trend_init
        x_s, delta_t = pdl(x_s, cap["encoder_out"])
        t_acc = t_acc + delta_t
        x_s = dec_out_proj(dec_norm(x_s))

        # Pure leaves -> #7 -> dec_out_proj
        xl_s, tl_acc = cap["dec_emb"], trend_init
        xl_s, delta_tl = build_leaf_dec_layer(0)(xl_s, cap["encoder_out"])
        tl_acc = tl_acc + delta_tl
        xl_s = dec_out_proj(dec_norm(xl_s))

    nat_dec_s, nat_dec_t = cap["decoder_out"]
    test_e_checks = [
        vc.compare_tensors("dec_stack seasonal: #9->#7->proj vs #10", x_s, comp_dec_s),
        vc.compare_tensors("dec_stack trend: #9+acc vs #10", t_acc, comp_dec_t),
        vc.compare_tensors("dec_stack seasonal: pure_leaves->#7->proj vs native", xl_s, nat_dec_s),
        vc.compare_tensors("dec_stack trend: pure_leaves+acc vs native", tl_acc, nat_dec_t),
    ]
    results["TestE_dec_stack_to_#10"] = {
        "formula": "#10 (AutoformerDecoder) ≡ #9 × d_layers -> #7 -> out_proj (and pure leaves)",
        "checks": test_e_checks,
        "all_pass": all(c["allclose"] for c in test_e_checks),
    }

    # ---- Test F: Full End-to-End Pure-Leaf Autoformer Reassembly ----
    enc_emb_comp = DataEmbeddingWithoutPosition(cfg.enc_in, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout).eval()
    dec_emb_comp = DataEmbeddingWithoutPosition(cfg.dec_in, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout).eval()
    assert not transfer_by_prefix(enc_emb_comp, orig_sd, prefix="enc_embedding.")
    assert not transfer_by_prefix(dec_emb_comp, orig_sd, prefix="dec_embedding.")
    recon_comp = DualBranchReconstruction(cfg.pred_len).eval()

    with torch.no_grad():
        s_init, t_init = init_comp(x_enc, x_dec)
        e_in = enc_emb_comp(x_enc, x_mark_enc)
        h = e_in
        for i in range(cfg.e_layers):
            h, _ = build_leaf_enc_layer(i)(h)
        e_out = enc_norm(h)

        d_in = dec_emb_comp(s_init, x_mark_dec)
        d_s, d_t = build_leaf_dec_layer(0)(d_in, e_out)
        d_s = dec_out_proj(dec_norm(d_s))
        d_t = t_init + d_t
        leaf_forecast = recon_comp(d_s, d_t)

    f_check = vc.compare_tensors("full_model_pure_leaf_assembly vs native_autoformer", leaf_forecast, native_forecast)
    results["TestF_full_pure_leaf_forecast"] = {
        "formula": "Autoformer ≡ #2 -> #3 -> leaves(#8) -> leaves(#10) -> #11",
        "checks": [f_check],
        "all_pass": bool(f_check["allclose"]),
    }

    report = {
        "source_run": str(ORIG_RUN),
        "config": vars(cfg),
        "composability_tests": results,
        "code_nesting_audit": audit_code_nesting(),
        "summary": {
            "all_tests_pass": all(v["all_pass"] for v in results.values()),
            "max_abs_across_all_checks": max(
                c["max_abs"] for v in results.values() for c in v["checks"] if c["max_abs"] is not None
            ),
        },
    }

    out_path = HERE / "autoformer_composability_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for k, v in results.items():
        if v["checks"]:
            max_d = max(c["max_abs"] for c in v["checks"])
            print(f"[{'PASS' if v['all_pass'] else 'FAIL'}] {k:34s} max|Δ|={max_d:.2e}")
        else:
            print(f"[{'PASS' if v['all_pass'] else 'FAIL'}] {k:34s} err={v.get('raw_error')}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
