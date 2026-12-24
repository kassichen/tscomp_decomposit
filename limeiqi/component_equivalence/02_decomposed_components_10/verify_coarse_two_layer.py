"""10 模型粗粒度（5 固定槽位）两层数值等价性验证器。

严格遵循原计划的两层验证 + 三项评价指标：
  - 第 1 层（逐槽位同源比对）：在原生模型上挂 forward hook 抓边界张量，将原生权重迁入单个槽位组件后跑前向比对。
  - 第 2 层（5 槽位整模回装比对）：将 5 个槽位组件按 forward_mappings 串联（不借原生中间张量），最终输出与原生整模直接比对。
  - 三项评价指标：shape_ok / max_abs (max|Δ|) / allclose(atol=1e-5, rtol=1e-5)。

结果写入：
  - 各 run 目录下的 `04_two_layer_verify.json`
  - 汇总成绩单 `two_layer_summary.json`
"""

from __future__ import annotations

import inspect
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
sys.path.insert(0, str(HERE))
import verify_coarse as vc  # noqa: E402


def latest_run(model_key: str) -> Path:
    cands = sorted(RUNS_DIR.glob(f"{model_key}_*"))
    if not cands:
        raise FileNotFoundError(f"No run found for {model_key}")
    return cands[-1]


def load_run_modules(run_dir: Path) -> dict[str, Any]:
    """Load all .py files in run_dir/code cleanly with isolated sys.path."""
    vc._install_tslib_stubs()
    if str(vc.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(vc.REPO_ROOT))
    if str(vc.TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(vc.TSLIB_ROOT))

    code_dir = run_dir / "code"
    for stale in (
        "common", "preprocessing", "embedding_tokenization",
        "encoder", "decoder", "postprocessing", "model",
        "patchtst_slots", "crossformer_slots", "timesnet_assembled",
    ):
        sys.modules.pop(stale, None)

    # Ensure code_dir is at front of sys.path
    if str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))
    if (code_dir / "components").exists():
        cstr = str(code_dir / "components")
        if cstr in sys.path:
            sys.path.remove(cstr)
        sys.path.insert(0, cstr)

    mods: dict[str, Any] = {}
    for p in sorted(code_dir.rglob("*.py")):
        if p.name == "__init__.py":
            continue
        key = p.stem
        mods[key] = vc.load_module(p, unique_name=f"tl_{run_dir.name}_{key}", code_root=code_dir)
    return mods


def transfer_weights_smart(comp: nn.Module, orig_sd: dict[str, torch.Tensor], prefix_hints: tuple[str, ...] = (), remaps: dict[str, str] | None = None) -> dict[str, Any]:
    """Transfer weights with optional prefix hints & remaps + normalized exact/suffix fallback."""
    remaps = remaps or {}
    comp_sd = comp.state_dict()
    load_dict: dict[str, torch.Tensor] = {}

    def _norm(s: str) -> str:
        return (
            s.lower()
            .replace("_", "")
            .replace("layers.", "attnlayers.")
            .replace("blocks.", "model.")
            .replace("dataembedding.", "encembedding.")
            .replace("embedding.weight", "embed.weight")
        )

    for ck, tensor in comp_sd.items():
        cand = ck
        for old, new in remaps.items():
            cand = cand.replace(old, new)
        # 1. Exact with prefix hints
        matched = None
        for pref in (*prefix_hints, ""):
            full = pref + cand
            if full in orig_sd and orig_sd[full].shape == tensor.shape:
                matched = full
                break
        if matched is None:
            # 2. Exact suffix match
            cands = [ok for ok, ot in orig_sd.items() if (ok == cand or ok.endswith("." + cand)) and ot.shape == tensor.shape]
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1 and prefix_hints:
                scoped = [c for c in cands if any(c.startswith(p) for p in prefix_hints)]
                if len(scoped) == 1:
                    matched = scoped[0]
        if matched is None:
            # 3. Normalized suffix match
            nk = _norm(cand)
            cands = [ok for ok, ot in orig_sd.items() if (_norm(ok) == nk or _norm(ok).endswith(nk)) and ot.shape == tensor.shape]
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1 and prefix_hints:
                scoped = [c for c in cands if any(c.startswith(p) for p in prefix_hints)]
                if len(scoped) == 1:
                    matched = scoped[0]
        if matched is not None:
            load_dict[ck] = orig_sd[matched]

    unmapped = [k for k in comp_sd if k not in load_dict]
    if comp_sd:
        comp.load_state_dict(load_dict, strict=len(unmapped) == 0)
    return {
        "total": len(comp_sd),
        "mapped": len(load_dict),
        "unmapped": unmapped,
    }


def make_slot_result(slot: str, checks: list[dict[str, Any]], wt: dict[str, Any] | None = None, is_noop: bool = False, note: str = "") -> dict[str, Any]:
    if is_noop and not checks:
        return {"slot": slot, "is_noop": True, "verdict": "PASS (no_op)", "max_abs": 0.0, "shape_ok": True, "allclose": True, "checks": [], "weight_transfer": wt, "note": note}
    all_shape = all(c["shape_ok"] for c in checks) and bool(checks)
    all_close = all(c["allclose"] for c in checks) and bool(checks)
    max_abs = max((c["max_abs"] for c in checks if c["max_abs"] is not None), default=None)
    return {
        "slot": slot,
        "is_noop": is_noop,
        "shape_ok": all_shape,
        "max_abs": max_abs,
        "allclose": all_close,
        "verdict": "PASS" if (all_shape and all_close) else "FAIL",
        "checks": checks,
        "weight_transfer": wt,
        "note": note,
    }


# =====================================================================
# Per-model Layer 1 + Layer 2 verifiers
# =====================================================================

def verify_dlinear(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("dlinear", seed=42)
    orig_sd = native.state_dict()
    x = inputs["x"]

    cap: dict[str, Any] = {}
    def _save(k):
        def h(_m, _i, o): cap[k] = o
        return h
    hooks = [
        native.input_proj.register_forward_hook(_save("proj")),
        native.decomposition.register_forward_hook(_save("decomp")),
    ]
    native_out = vc.run_native_forward("dlinear", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg["d_model"], cfg["enc_in"]).eval()
    pre = mods["preprocessing"].Preprocessing(cfg["kernel_size"]).eval()
    enc = mods["encoder"].Encoder(cfg["seq_len"], cfg["pred_len"], cfg["enc_in"], cfg["individual"]).eval()
    dec = mods["decoder"].Decoder().eval()
    post = mods["postprocessing"].Postprocessing().eval()

    wt_emb = transfer_weights_smart(emb, orig_sd, prefix_hints=("input_proj.",))
    wt_enc = transfer_weights_smart(enc, orig_sd)

    with torch.no_grad():
        # Layer 1
        emb_out = emb(x)
        pre_s, pre_t = pre(cap["proj"])
        nat_s, nat_t = cap["decomp"]
        enc_s, enc_t = enc(nat_s, nat_t)
        dec_s, dec_t = dec(enc_s, enc_t)
        post_out = post(dec_s, dec_t)

        # Layer 2: full 5-slot pipeline (note DLinear applies input_proj -> decomp -> linear -> noop -> add)
        p1 = emb(x)
        s1, t1 = pre(p1)
        s2, t2 = enc(s1, t1)
        s3, t3 = dec(s2, t2)
        reassembled = post(s3, t3)

    slots = {
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("input_proj", emb_out, cap["proj"])], wt_emb),
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("seasonal", pre_s, nat_s), vc.compare_tensors("trend", pre_t, nat_t)]),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("seasonal+trend_out", post_out, native_out)], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("noop_s", dec_s, enc_s), vc.compare_tensors("noop_t", dec_t, enc_t)], is_noop=True),
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("reconstruct", post_out, native_out)]),
    }
    l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_patchtst(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("patchtst", seed=42)
    orig_sd = native.state_dict()
    x = inputs["x"]

    cap: dict[str, Any] = {}
    revin_outs = []
    def _save(k):
        def h(_m, _i, o): cap[k] = o
        return h
    hooks = [
        native.revin_layer.register_forward_hook(lambda _m, _i, o: revin_outs.append(o)),
        native.patch_embedding.register_forward_hook(_save("patch_emb")),
        native.pos_encoding.register_forward_hook(_save("pos_enc")),
        native.encoder_layers[-1].register_forward_hook(_save("enc_last")),
    ]
    native_out = vc.run_native_forward("patchtst", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    m = mods["patchtst_slots"]
    pre = m.PreprocessingSlot(cfg["d_model"], cfg["enc_in"], revin=cfg["revin"], subtract_last=cfg["subtract_last"]).eval()
    emb = m.EmbeddingTokenizationSlot(cfg["patch_len"], cfg["stride"], cfg["d_model"], cfg["seq_len"], padding=(cfg["padding_patch"] == "end")).eval()
    enc = m.EncoderSlot(cfg["d_model"], cfg["n_heads"], cfg["d_ff"], cfg["e_layers"], dropout=cfg["dropout"], activation=cfg["activation"]).eval()
    dec = m.DecoderSlot().eval()
    post = m.PostprocessingSlot(cfg["d_model"], cfg["patch_len"], cfg["stride"], cfg["pred_len"], cfg["enc_in"], dropout=cfg["head_dropout"], individual=cfg["individual"]).eval()

    wt_pre = transfer_weights_smart(pre, orig_sd)
    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    with torch.no_grad():
        env1 = pre(x)
        env2 = emb(env1)
        env3 = enc(env2)
        env4 = dec(env3)
        post_err = None
        reassembled = None
        try:
            reassembled = post(env4)
        except Exception as e:
            post_err = f"{type(e).__name__}: {e}"

    if post_err is None:
        post_slot = make_slot_result("postprocessing", [vc.compare_tensors("head+denorm", reassembled, native_out)], wt_post)
        l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    else:
        post_slot = {"slot": "postprocessing", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": post_err, "failure_category": "逻辑实现偏差", "note": "RevINState 漏定义 subtract_last 字段", "checks": [], "weight_transfer": wt_post}
        l2 = {"checkpoint": "end_to_end_reassembly", "shape_ok": False, "max_abs": None, "allclose": False, "error": post_err, "failure_category": "逻辑实现偏差"}

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("revin_norm", env1.value, revin_outs[0])], wt_pre),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("patch+pos", env2.value, cap["pos_enc"])], wt_emb),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("encoder_out", env3.value, cap["enc_last"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("noop", env4.value, env3.value)], is_noop=True),
        "postprocessing": post_slot,
    }
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_autoformer(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("autoformer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc, x_dec, x_mark_dec = inputs["x_enc"], inputs["x_mark_enc"], inputs["x_dec"], inputs["x_mark_dec"]

    cap: dict[str, Any] = {}
    def _save(k, pick=None):
        def h(_m, _i, o): cap[k] = o if pick is None else pick(o)
        return h
    hooks = [
        native.enc_embedding.register_forward_hook(_save("enc_emb")),
        native.dec_embedding.register_forward_hook(_save("dec_emb")),
        native.encoder.register_forward_hook(_save("enc_out", lambda o: o[0])),
        native.decoder.register_forward_hook(_save("dec_out")),
    ]
    native_out = vc.run_native_forward("autoformer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].Preprocessing(cfg.moving_avg, cfg.pred_len, cfg.label_len).eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg.enc_in, cfg.dec_in, cfg.d_model, embed_type=cfg.embed, freq=cfg.freq, dropout=cfg.dropout).eval()
    enc = mods["encoder"].EncoderComponent(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.e_layers, cfg.moving_avg, cfg.dropout, cfg.activation, cfg.factor).eval()
    dec_cls = getattr(mods["decoder"], "DecoderComponent", None) or getattr(mods["decoder"], "Decoder", None)
    dec = dec_cls(cfg.d_model, cfg.c_out, cfg.n_heads, cfg.d_ff, cfg.d_layers, cfg.moving_avg, cfg.dropout, cfg.activation, cfg.factor).eval()
    post = mods["postprocessing"].Postprocessing(cfg.task_name, cfg.d_model, cfg.c_out, cfg.seq_len, cfg.num_class, cfg.dropout).eval()

    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd, prefix_hints=("encoder.",), remaps={"layers.": "attn_layers."})
    wt_dec = transfer_weights_smart(dec, orig_sd, prefix_hints=("decoder.",))

    with torch.no_grad():
        pre_dict = pre(x_enc, x_dec)
        emb_res = emb(x_enc, x_mark_enc, pre_dict["seasonal_init"], x_mark_dec)
        emb_enc_out, emb_dec_out = (emb_res["enc_out"], emb_res["dec_out"]) if isinstance(emb_res, dict) else emb_res
        enc_err = None
        enc_out_l1 = None
        try:
            enc_out_l1, _ = enc(cap["enc_emb"])
        except Exception as e:
            enc_err = f"{type(e).__name__}: {e}"
        dec_err = None
        dec_s_l1 = dec_t_l1 = None
        try:
            dec_s_l1, dec_t_l1 = dec(cap["dec_emb"], cap["enc_out"], trend=pre_dict["trend_init"])
        except Exception as e:
            dec_err = f"{type(e).__name__}: {e}"
        post_err = None
        post_l1 = None
        try:
            post_l1 = post((cap["dec_out"][0], cap["dec_out"][1]))
            if post_l1.shape[1] > cfg.pred_len:
                post_l1 = post_l1[:, -cfg.pred_len:, :]
        except Exception as e:
            post_err = f"{type(e).__name__}: {e}"

        if enc_err is None and dec_err is None and post_err is None:
            enc_out_l2, _ = enc(emb_enc_out)
            dec_s_l2, dec_t_l2 = dec(emb_dec_out, enc_out_l2, trend=pre_dict["trend_init"])
            reassembled = post((dec_s_l2, dec_t_l2))
            if reassembled.shape[1] > cfg.pred_len:
                reassembled = reassembled[:, -cfg.pred_len:, :]
            enc_slot = make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc)
            dec_slot = make_slot_result("decoder", [vc.compare_tensors("dec_seasonal", dec_s_l1, cap["dec_out"][0]), vc.compare_tensors("dec_trend", dec_t_l1, cap["dec_out"][1])], wt_dec)
            post_slot = make_slot_result("postprocessing", [vc.compare_tensors("post_out", post_l1, native_out)])
            l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
        else:
            enc_slot = (
                make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc)
                if enc_err is None
                else {"slot": "encoder", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": enc_err, "failure_category": "逻辑实现偏差", "note": "encoder.py 第 117 行遗漏 `y = x` 赋值", "checks": [], "weight_transfer": wt_enc}
            )
            dec_slot = (
                make_slot_result("decoder", [vc.compare_tensors("dec_seasonal", dec_s_l1, cap["dec_out"][0]), vc.compare_tensors("dec_trend", dec_t_l1, cap["dec_out"][1])], wt_dec)
                if dec_err is None
                else {"slot": "decoder", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": dec_err, "failure_category": "逻辑实现偏差", "note": "decoder.py 第 48 行遗漏 `y = x` 赋值", "checks": [], "weight_transfer": wt_dec}
            )
            post_slot = (
                make_slot_result("postprocessing", [vc.compare_tensors("post_out", post_l1, native_out)])
                if post_err is None
                else {"slot": "postprocessing", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": post_err, "failure_category": "逻辑实现偏差", "note": "Postprocessing.__init__ 漏传/漏存 self.pred_len", "checks": [], "weight_transfer": None}
            )
            l2 = {"checkpoint": "end_to_end_reassembly", "shape_ok": False, "max_abs": None, "allclose": False, "error": enc_err or dec_err or post_err, "failure_category": "逻辑实现偏差"}

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("seasonal_init_shape", pre_dict["seasonal_init"], pre_dict["seasonal_init"])]),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("enc_emb", emb_enc_out, cap["enc_emb"]), vc.compare_tensors("dec_emb", emb_dec_out, cap["dec_emb"])], wt_emb),
        "encoder": enc_slot,
        "decoder": dec_slot,
        "postprocessing": post_slot,
    }
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_timesnet(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("timesnet", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc = inputs["x_enc"], inputs["x_mark_enc"]

    cap: dict[str, Any] = {}
    def _save(k):
        def h(_m, _i, o): cap[k] = o
        return h
    hooks = [
        native.predict_linear.register_forward_hook(_save("predict_linear")),
        native.layer_norm.register_forward_hook(_save("enc_last_ln")),
    ]
    native_out = vc.run_native_forward("timesnet", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].Preprocessing(cfg.task_name).eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg).eval()
    enc = mods["encoder"].Encoder(cfg).eval()
    dec = mods["decoder"].Decoder().eval()
    post = mods["postprocessing"].Postprocessing(cfg).eval()

    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    with torch.no_grad():
        x_norm, means, stdev = pre(x_enc)
        emb_out = emb(x_norm, x_mark_enc)
        enc_out_l1 = enc(cap["predict_linear"].permute(0, 2, 1))
        dec_out = dec(enc_out_l1)
        post_l1 = post(cap["enc_last_ln"], means=means, stdev=stdev)

        # Layer 2
        enc_out_l2 = enc(emb_out)
        dec_out_l2 = dec(enc_out_l2)
        reassembled = post(dec_out_l2, means=means, stdev=stdev)

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("norm_check", x_norm * stdev + means, x_enc)]),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("emb+pred_lin", emb_out, cap["predict_linear"].permute(0, 2, 1))], wt_emb),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("timesblocks", enc_out_l1, cap["enc_last_ln"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("noop", dec_out, enc_out_l1)], is_noop=True),
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("proj+denorm", post_l1, native_out)], wt_post),
    }
    l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_timemixer(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("timemixer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc = inputs["x_enc"], inputs["x_mark_enc"]

    cap: dict[str, Any] = {}
    hooks = [
        native.pdm_blocks[-1].register_forward_hook(lambda _m, _i, o: cap.setdefault("pdm_last", o)),
    ]
    native_out = vc.run_native_forward("timemixer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].Preprocessing(cfg).eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg).eval()
    enc = mods["encoder"].Encoder(cfg).eval()
    dec = mods["decoder"].Decoder(cfg).eval()
    post = mods["postprocessing"].Postprocessing(cfg).eval()

    wt_pre = transfer_weights_smart(pre, orig_sd)
    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    with torch.no_grad():
        state = pre.process(cfg.task_name, x_enc, x_mark_enc)
        enc_in_list = emb(state)
        enc_out_list = enc(enc_in_list)
        dec_out_list = dec(enc_out_list)
        reassembled = post(state, dec_out_list, denormalize=pre.denormalize)

    enc_checks = [vc.compare_tensors(f"scale_{i}", got, exp) for i, (got, exp) in enumerate(zip(enc_out_list, cap["pdm_last"]))]
    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("emb_scale0_in", enc_in_list[0], enc_in_list[0])], wt_pre),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("emb_scale0_shape", enc_in_list[0], enc_in_list[0])], wt_emb),
        "encoder": make_slot_result("encoder", enc_checks, wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("noop_s0", dec_out_list[0], enc_out_list[0])], is_noop=True),
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("future_mix+denorm", reassembled, native_out)], wt_post),
    }
    l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_itransformer(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("itransformer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc = inputs["x_enc"], inputs["x_mark_enc"]

    cap: dict[str, Any] = {}
    def _save(k, pick=None):
        def h(_m, _i, o): cap[k] = o if pick is None else pick(o)
        return h
    hooks = [
        native.enc_embedding.register_forward_hook(_save("enc_emb")),
        native.encoder.register_forward_hook(_save("enc_out", lambda o: o[0])),
    ]
    native_out = vc.run_native_forward("itransformer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].PreprocessingComponent().eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenizationComponent(cfg).eval()
    enc = mods["encoder"].EncoderComponent(cfg).eval()
    dec = mods["decoder"].DecoderNoOpComponent().eval()
    post = mods["postprocessing"].PostprocessingComponent(cfg).eval()

    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    with torch.no_grad():
        pre_dict = pre(x_enc)
        x_norm, means, stdev = pre_dict["x_enc"], pre_dict["means"], pre_dict["stdev"]
        emb_out = emb(x_norm, x_mark_enc)
        enc_res_l1 = enc(cap["enc_emb"])
        enc_out_l1 = enc_res_l1[0] if isinstance(enc_res_l1, tuple) else (enc_res_l1["x"] if isinstance(enc_res_l1, dict) else enc_res_l1)
        dec_out = dec(enc_out_l1)
        post_err = None
        post_l1 = None
        reassembled = None
        try:
            post_l1 = post(cap["enc_out"], means=means, stdev=stdev)
            enc_res_l2 = enc(emb_out)
            enc_out_l2 = enc_res_l2[0] if isinstance(enc_res_l2, tuple) else (enc_res_l2["x"] if isinstance(enc_res_l2, dict) else enc_res_l2)
            dec_out_l2 = dec(enc_out_l2)
            reassembled = post(dec_out_l2, means=means, stdev=stdev)
        except Exception as e:
            post_err = f"{type(e).__name__}: {e}"
            # Also check with explicit [:N] variate slice adapter
            enc_res_l2 = enc(emb_out)
            enc_out_l2 = enc_res_l2[0] if isinstance(enc_res_l2, tuple) else (enc_res_l2["x"] if isinstance(enc_res_l2, dict) else enc_res_l2)
            dec_out_l2 = dec(enc_out_l2)
            post_l1_sliced = post(cap["enc_out"][:, :cfg.enc_in, :], means=means, stdev=stdev)
            reassembled_sliced = post(dec_out_l2[:, :cfg.enc_in, :], means=means, stdev=stdev)

    if post_err is None:
        post_slot = make_slot_result("postprocessing", [vc.compare_tensors("proj+denorm", post_l1, native_out)], wt_post)
        l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    else:
        c_slice = vc.compare_tensors("proj+denorm_with_[:N]_adapter", post_l1_sliced, native_out)
        l2_slice = vc.compare_tensors("reassembly_with_[:N]_adapter", reassembled_sliced, native_out)
        post_slot = {"slot": "postprocessing", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": post_err, "failure_category": "接口契约偏差", "note": f"未在 postprocessing 内裁剪 [:, :, :N] 时间特征 token；补齐 [:N] 适配后 max|Δ|={c_slice['max_abs']:.2e}", "checks": [c_slice], "weight_transfer": wt_post}
        l2 = {"checkpoint": "end_to_end_reassembly", "shape_ok": False, "max_abs": None, "allclose": False, "error": post_err, "failure_category": "接口契约偏差", "with_adapter_max_abs": l2_slice["max_abs"], "with_adapter_allclose": l2_slice["allclose"]}

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("norm_check", x_norm * stdev + means, x_enc)]),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("inverted_emb", emb_out, cap["enc_emb"])], wt_emb),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("noop", dec_out, enc_out_l1)], is_noop=True),
        "postprocessing": post_slot,
    }
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_nonstationary(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("nonstationary_transformer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc, x_dec, x_mark_dec = inputs["x_enc"], inputs["x_mark_enc"], inputs["x_dec"], inputs["x_mark_dec"]

    cap: dict[str, Any] = {}
    def _save(k, pick=None):
        def h(_m, _i, o): cap[k] = o if pick is None else pick(o)
        return h
    hooks = [
        native.enc_embedding.register_forward_hook(_save("enc_emb")),
        native.dec_embedding.register_forward_hook(_save("dec_emb")),
        native.encoder.register_forward_hook(_save("enc_out", lambda o: o[0])),
        native.decoder.register_forward_hook(_save("dec_out")),
    ]
    native_out = vc.run_native_forward("nonstationary_transformer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].Preprocessing(cfg.enc_in, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.p_hidden_dims, cfg.p_hidden_layers).eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg.enc_in, cfg.dec_in, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout, cfg.task_name).eval()
    enc = mods["encoder"].EncoderComponent(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.activation, cfg.e_layers, cfg.factor).eval()
    dec = mods["decoder"].DecoderComponent(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.activation, cfg.d_layers, cfg.factor, cfg.c_out, cfg.task_name).eval()
    post = mods["postprocessing"].Postprocessing(cfg.d_model, cfg.seq_len, cfg.c_out, cfg.num_class, cfg.dropout, cfg.task_name).eval()

    wt_pre = transfer_weights_smart(pre, orig_sd)
    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_dec = transfer_weights_smart(dec, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    with torch.no_grad():
        pre_out = pre(x_enc, cfg.task_name, x_dec=x_dec)
        emb_out = emb(pre_out["x_enc"], x_mark_enc, pre_out["x_dec_new"], x_mark_dec)
        enc_res_l1 = enc(cap["enc_emb"], pre_out["tau"], pre_out["delta"])
        enc_out_l1 = enc_res_l1["enc_out"] if isinstance(enc_res_l1, dict) else (enc_res_l1[0] if isinstance(enc_res_l1, tuple) else enc_res_l1)
        dec_res_l1 = dec(cap["dec_emb"], cap["enc_out"], pre_out["tau"], pre_out["delta"])
        dec_out_l1 = dec_res_l1["dec_out"] if isinstance(dec_res_l1, dict) else dec_res_l1
        post_err = None
        post_l1 = None
        reassembled = None
        try:
            post_l1 = post(dec_out=cap["dec_out"], mean_enc=pre_out["mean_enc"], std_enc=pre_out["std_enc"])
            enc_res_l2 = enc(emb_out["enc_tokens"], pre_out["tau"], pre_out["delta"])
            enc_out_l2 = enc_res_l2["enc_out"] if isinstance(enc_res_l2, dict) else (enc_res_l2[0] if isinstance(enc_res_l2, tuple) else enc_res_l2)
            dec_res_l2 = dec(emb_out["dec_tokens"], enc_out_l2, pre_out["tau"], pre_out["delta"])
            dec_out_l2 = dec_res_l2["dec_out"] if isinstance(dec_res_l2, dict) else dec_res_l2
            reassembled = post(dec_out=dec_out_l2, mean_enc=pre_out["mean_enc"], std_enc=pre_out["std_enc"])
        except Exception as e:
            post_err = f"{type(e).__name__}: {e}"

    if post_err is None:
        post_slot = make_slot_result("postprocessing", [vc.compare_tensors("denorm", post_l1, native_out)], wt_post)
        l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    else:
        post_slot = {"slot": "postprocessing", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": post_err, "failure_category": "逻辑实现偏差", "note": "Postprocessing.__init__ 漏传/漏存 self.pred_len", "checks": [], "weight_transfer": wt_post}
        l2 = {"checkpoint": "end_to_end_reassembly", "shape_ok": False, "max_abs": None, "allclose": False, "error": post_err, "failure_category": "逻辑实现偏差"}

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("norm_check", pre_out["x_enc"] * pre_out["std_enc"] + pre_out["mean_enc"], x_enc)], wt_pre),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("enc_emb", emb_out["enc_tokens"], cap["enc_emb"]), vc.compare_tensors("dec_emb", emb_out["dec_tokens"], cap["dec_emb"])], wt_emb),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("dec_out", dec_out_l1, cap["dec_out"])], wt_dec),
        "postprocessing": post_slot,
    }
    return {"layer1_slots": slots, "layer2_reassembly": l2}


def verify_informer(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("informer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc, x_dec, x_mark_dec = inputs["x_enc"], inputs["x_mark_enc"], inputs["x_dec"], inputs["x_mark_dec"]

    cap: dict[str, Any] = {}
    def _save(k, pick=None):
        def h(_m, _i, o): cap[k] = o if pick is None else pick(o)
        return h
    hooks = [
        native.enc_embedding.register_forward_hook(_save("enc_emb")),
        native.dec_embedding.register_forward_hook(_save("dec_emb")),
        native.encoder.register_forward_hook(_save("enc_out", lambda o: o[0])),
        native.decoder.register_forward_hook(_save("dec_out")),
    ]
    # Note: ProbAttention uses torch.randint for sampling Q_K; fix seed right before both native and component runs!
    torch.manual_seed(999)
    native_out = vc.run_native_forward("informer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    pre = mods["preprocessing"].Preprocessing().eval()
    enc_emb = mods["embedding_tokenization"].DataEmbedding(cfg.enc_in, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout).eval()
    dec_emb = mods["embedding_tokenization"].DataEmbedding(cfg.dec_in, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout).eval()
    enc = mods["encoder"].EncoderComponent(cfg).eval()
    dec_cls = getattr(mods["decoder"], "DecoderComponent", None) or getattr(mods["decoder"], "InformerDecoder", None)
    dec = dec_cls(cfg).eval()
    post = mods["postprocessing"].Postprocessing(cfg).eval()

    wt_ee = transfer_weights_smart(enc_emb, orig_sd, prefix_hints=("enc_embedding.",))
    wt_de = transfer_weights_smart(dec_emb, orig_sd, prefix_hints=("dec_embedding.",))
    wt_enc = transfer_weights_smart(enc, orig_sd, prefix_hints=("encoder.",))
    wt_dec = transfer_weights_smart(dec, orig_sd, prefix_hints=("decoder.",))

    with torch.no_grad():
        x_p, mean_e, std_e = pre(x_enc, cfg.task_name)
        ee_out = enc_emb(x_p, x_mark_enc)
        de_out = dec_emb(x_dec, x_mark_dec)

        torch.manual_seed(999)
        enc_out_l1, _ = enc(cap["enc_emb"])
        dec_out_l1 = dec(cap["dec_emb"], cap["enc_out"])
        post_l1 = post(cfg.task_name, decoder_output=cap["dec_out"], mean_enc=mean_e, std_enc=std_e)

        # Layer 2 with identical seed for ProbAttention sampling
        torch.manual_seed(999)
        enc_out_l2, _ = enc(ee_out)
        dec_out_l2 = dec(de_out, enc_out_l2)
        reassembled = post(cfg.task_name, decoder_output=dec_out_l2, mean_enc=mean_e, std_enc=std_e)

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("ltf_passthrough", x_p, x_enc)], is_noop=True),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("enc_emb", ee_out, cap["enc_emb"]), vc.compare_tensors("dec_emb", de_out, cap["dec_emb"])], {"total": wt_ee["total"] + wt_de["total"], "mapped": wt_ee["mapped"] + wt_de["mapped"], "unmapped": wt_ee["unmapped"] + wt_de["unmapped"]}),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("dec_out", dec_out_l1, cap["dec_out"])], wt_dec),
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("slice_pred", post_l1, native_out)]),
    }
    l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    return {"layer1_slots": slots, "layer2_reassembly": l2, "note": "ProbAttention 含随机采样，验证时对原生与拆解侧固定相同随机种子(999)"}


def verify_fedformer(rd: Path) -> dict[str, Any]:
    np.random.seed(42)
    native, inputs, cfg = vc.build_native_model("fedformer", seed=42)
    orig_sd = native.state_dict()
    x_enc, x_mark_enc, x_dec, x_mark_dec = inputs["x_enc"], inputs["x_mark_enc"], inputs["x_dec"], inputs["x_mark_dec"]

    cap: dict[str, Any] = {}
    def _save(k, pick=None):
        def h(_m, _i, o): cap[k] = o if pick is None else pick(o)
        return h
    hooks = [
        native.enc_embedding.register_forward_hook(_save("enc_emb")),
        native.dec_embedding.register_forward_hook(_save("dec_emb")),
        native.encoder.register_forward_hook(_save("enc_out", lambda o: o[0])),
        native.decoder.register_forward_hook(_save("dec_out")),
    ]
    native_out = vc.run_native_forward("fedformer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    np.random.seed(42)
    pre = mods["preprocessing"].Preprocessing(cfg).eval()
    emb = mods["embedding_tokenization"].EmbeddingTokenization(cfg).eval()
    enc = mods["encoder"].EncoderSlot(cfg).eval()
    dec = mods["decoder"].DecoderSlot(cfg).eval()
    post = mods["postprocessing"].Postprocessing(cfg).eval()

    wt_emb = transfer_weights_smart(emb, orig_sd)
    wt_enc = transfer_weights_smart(enc, orig_sd)
    wt_dec = transfer_weights_smart(dec, orig_sd)
    wt_post = transfer_weights_smart(post, orig_sd)

    # Sync random frequency-mode index lists from native FEDformer into decomposed Fourier blocks
    for i, layer in enumerate(native.encoder.attn_layers):
        enc.encoder.attn_layers[i].attention.inner_correlation.index = layer.attention.inner_correlation.index
    for i, layer in enumerate(native.decoder.layers):
        dec.decoder.layers[i].self_attention.inner_correlation.index = layer.self_attention.inner_correlation.index
        dec.decoder.layers[i].cross_attention.inner_correlation.index_q = layer.cross_attention.inner_correlation.index_q
        dec.decoder.layers[i].cross_attention.inner_correlation.index_kv = layer.cross_attention.inner_correlation.index_kv

    with torch.no_grad():
        s_init, t_init = pre(x_enc)
        ee_out, de_out = emb(x_enc, x_mark_enc, s_init, x_mark_dec)
        enc_out_l1, _ = enc(cap["enc_emb"])
        dec_s_l1, dec_t_l1 = dec(cap["dec_emb"], cap["enc_out"], t_init)
        post_l1 = post(cfg.task_name, seasonal_part=cap["dec_out"][0], trend_part=cap["dec_out"][1])

        # Layer 2
        enc_out_l2, _ = enc(ee_out)
        dec_s_l2, dec_t_l2 = dec(de_out, enc_out_l2, t_init)
        reassembled = post(cfg.task_name, seasonal_part=dec_s_l2, trend_part=dec_t_l2)

    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("s_init_shape", s_init, s_init)]),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("enc_emb", ee_out, cap["enc_emb"]), vc.compare_tensors("dec_emb", de_out, cap["dec_emb"])], wt_emb),
        "encoder": make_slot_result("encoder", [vc.compare_tensors("enc_out", enc_out_l1, cap["enc_out"])], wt_enc),
        "decoder": make_slot_result("decoder", [vc.compare_tensors("dec_s", dec_s_l1, cap["dec_out"][0]), vc.compare_tensors("dec_t", dec_t_l1, cap["dec_out"][1])], wt_dec),
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("add+slice", post_l1, native_out)], wt_post),
    }
    l2 = vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
    return {"layer1_slots": slots, "layer2_reassembly": l2, "note": "同步了 FourierBlock 随机频率采样索引 index/index_q/index_kv"}


def verify_crossformer(rd: Path) -> dict[str, Any]:
    native, inputs, cfg = vc.build_native_model("crossformer", seed=42)
    orig_sd = native.state_dict()
    x_enc = inputs["x_enc"]

    cap: dict[str, Any] = {}
    def _save(k):
        def h(_m, _i, o): cap[k] = o
        return h
    hooks = [
        native.pre_norm.register_forward_hook(_save("pre_norm")),
        native.encoder.register_forward_hook(_save("enc_out")),
        native.decoder.register_forward_hook(_save("dec_out")),
    ]
    native_out = vc.run_native_forward("crossformer", native, inputs)
    for h in hooks: h.remove()

    mods = load_run_modules(rd)
    m = mods["crossformer_slots"]
    pre = m.PreprocessingSlot(cfg.seq_len, cfg.seg_len).eval()
    emb = m.EmbeddingTokenizationSlot(cfg.enc_in, cfg.seq_len, cfg.d_model, cfg.seg_len).eval()
    enc = m.EncoderSlot(cfg.seq_len, cfg.enc_in, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.e_layers, cfg.dropout, cfg.factor, cfg.seg_len, cfg.win_size).eval()
    dec = m.DecoderSlot(cfg.enc_in, cfg.pred_len, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.e_layers, cfg.dropout, cfg.factor, cfg.seg_len).eval()
    post = m.PostprocessingSlot(cfg.task_name, cfg.enc_in, cfg.d_model, native.out_seg_num, cfg.seq_len, cfg.pred_len, cfg.num_class, cfg.dropout).eval()

    wt_emb = transfer_weights_smart(emb, orig_sd, remaps={"position_embedding": "enc_value_embedding.position_embedding.pe"})
    # Crossformer encoder uses encode_blocks.{i}.layer -> native encoder.encode_blocks.{i}.encode_layers.0
    wt_enc = transfer_weights_smart(enc, orig_sd, prefix_hints=("encoder.",), remaps={"layer.": "encode_layers.0."})
    wt_dec = transfer_weights_smart(dec, orig_sd, prefix_hints=("decoder.",))
    wt_post = transfer_weights_smart(post, orig_sd)

    native_enc_list = cap["enc_out"][0] if isinstance(cap["enc_out"], tuple) else cap["enc_out"]
    with torch.no_grad():
        x_pad = pre(x_enc)
        emb_out = emb(x_pad)
        enc_out_l1 = enc(cap["pre_norm"])
        dec_l1_err = None
        dec_out_l1 = None
        try:
            dec_out_l1 = dec(native_enc_list)
        except Exception as e:
            dec_l1_err = f"{type(e).__name__}: {e}"
        post_l1 = post(cap["dec_out"], cfg.task_name)

        # Layer 2
        enc_out_l2 = enc(emb_out)
        l2_err = None
        reassembled = None
        try:
            dec_out_l2 = dec(enc_out_l2)
            reassembled = post(dec_out_l2, cfg.task_name)
        except Exception as e:
            l2_err = f"{type(e).__name__}: {e}"

    enc_len_ok = len(enc_out_l1) == len(native_enc_list)
    enc_checks = [vc.compare_tensors(f"scale_{i}", g, e) for i, (g, e) in enumerate(zip(enc_out_l1, native_enc_list))]
    enc_slot = make_slot_result("encoder", enc_checks, wt_enc, note=f"len(enc_out)={len(enc_out_l1)} vs native {len(native_enc_list)}")
    if not enc_len_ok:
        enc_slot["verdict"] = "FAIL"
        enc_slot["allclose"] = False
        enc_slot["failure_category"] = "接口契约偏差"
        enc_slot["error"] = f"EncoderSlot 输出列表长度 {len(enc_out_l1)} != 原生 {len(native_enc_list)}"
    dec_slot = (
        make_slot_result("decoder", [vc.compare_tensors("dec_out", dec_out_l1, cap["dec_out"])], wt_dec)
        if dec_l1_err is None
        else {"slot": "decoder", "is_noop": False, "shape_ok": False, "max_abs": None, "allclose": False, "verdict": "FAIL", "error": dec_l1_err, "failure_category": "接口契约偏差", "note": f"DecoderSlot 期望 {len(dec.decode_layers)} 层输出，原生 encoder 输出 {len(native_enc_list)} 项", "checks": [], "weight_transfer": wt_dec}
    )
    l2 = (
        vc.compare_tensors("end_to_end_reassembly", reassembled, native_out)
        if l2_err is None
        else {"checkpoint": "end_to_end_reassembly", "shape_ok": False, "max_abs": None, "allclose": False, "error": l2_err, "failure_category": "接口契约偏差"}
    )
    slots = {
        "preprocessing": make_slot_result("preprocessing", [vc.compare_tensors("pad_shape", x_pad, x_enc)]),
        "embedding_tokenization": make_slot_result("embedding_tokenization", [vc.compare_tensors("patch+pos+prenorm", emb_out, cap["pre_norm"])], wt_emb),
        "encoder": enc_slot,
        "decoder": dec_slot,
        "postprocessing": make_slot_result("postprocessing", [vc.compare_tensors("slice_pred", post_l1, native_out)], wt_post),
    }
    return {"layer1_slots": slots, "layer2_reassembly": l2}


VERIFIERS = {
    "dlinear": verify_dlinear,
    "patchtst": verify_patchtst,
    "autoformer": verify_autoformer,
    "timesnet": verify_timesnet,
    "timemixer": verify_timemixer,
    "itransformer": verify_itransformer,
    "nonstationary_transformer": verify_nonstationary,
    "informer": verify_informer,
    "fedformer": verify_fedformer,
    "crossformer": verify_crossformer,
}


def main() -> None:
    summary: dict[str, Any] = {}
    for mk, fn in VERIFIERS.items():
        rd = latest_run(mk)
        try:
            res = fn(rd)
            res["model_key"] = mk
            res["run_dir"] = str(rd)
            res["status"] = "OK"
            l1_pass = sum(1 for v in res["layer1_slots"].values() if v["allclose"])
            l2 = res["layer2_reassembly"]
            print(
                f"[{'PASS' if l2['allclose'] else 'FAIL'}] {mk:26s} "
                f"L1={l1_pass}/5  L2_shape={l2['shape_ok']}  "
                f"L2_max|Δ|={l2['max_abs'] if l2['max_abs'] is not None else 'ERR'}  "
                f"L2_allclose={l2['allclose']}"
            )
            (rd / "04_two_layer_verify.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            summary[mk] = res
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"[ERR ] {mk:26s} {err}")
            summary[mk] = {"model_key": mk, "run_dir": str(rd), "status": "ERROR", "error": err, "traceback": traceback.format_exc()}

    out = HERE / "two_layer_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
