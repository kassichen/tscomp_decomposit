"""对 limeiqi 三步流水线的产物做整模数值验证（复现 limeiqi 的 per-model verifier 哲学）。

- 权重迁移：limeiqi 的 transfer_weights_smart（三级降级匹配）
- 接线：按生成的 forward_mappings 语义逐模型手工接线（limeiqi 本身就是 per-model 手写 verifier）
- 判据：与我们的框架完全一致的随机输入 + allclose(atol=1e-5, rtol=1e-4)
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zoo.configs import build as build_configs  # noqa: E402
from zoo.runner import _forward_model  # noqa: E402

RUNS = ROOT / "limeiqi_repro" / "runs"
MODELS = ["tsmixer", "dlinear", "nlinear", "patchtst", "itransformer"]


def transfer_weights_smart(comp: nn.Module, orig_sd: dict):
    """limeiqi verify_coarse_two_layer.transfer_weights_smart 的等价实现。"""
    comp_sd = comp.state_dict()
    load_dict = {}

    def _norm(s):
        return s.lower().replace("_", "").replace("layers.", "attnlayers.").replace(
            "blocks.", "model.").replace("dataembedding.", "encembedding.").replace(
            "embedding.weight", "embed.weight")

    for ck, tensor in comp_sd.items():
        cands = [ok for ok, ot in orig_sd.items()
                 if (ok == ck or ok.endswith("." + ck)) and ot.shape == tensor.shape]
        if len(cands) == 1:
            load_dict[ck] = orig_sd[cands[0]]
            continue
        nk = _norm(ck)
        cands = [ok for ok, ot in orig_sd.items()
                 if (_norm(ok) == nk or _norm(ok).endswith(nk)) and ot.shape == tensor.shape]
        if len(cands) == 1:
            load_dict[ck] = orig_sd[cands[0]]
    unmapped = [k for k in comp_sd if k not in load_dict]
    if comp_sd:
        comp.load_state_dict(load_dict, strict=False)
    return {"total": len(comp_sd), "mapped": len(load_dict), "unmapped": unmapped}


def load_classes(model: str) -> dict[str, type]:
    code_dir = RUNS / model / "code"
    classes = {}
    for p in sorted(code_dir.rglob("*.py")):
        try:
            spec = importlib.util.spec_from_file_location(f"lq_{model}_{p.stem}_{abs(hash(str(p)))}", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for name, obj in vars(mod).items():
                if isinstance(obj, type) and issubclass(obj, nn.Module) and obj.__module__ == mod.__name__:
                    classes.setdefault(p.stem, {}).setdefault(name, obj)
        except Exception as e:  # noqa: BLE001
            classes.setdefault(p.stem, {})["__error__"] = f"{type(e).__name__}: {e}"
    return classes


def pick(classes, stem, preferred=None):
    bucket = classes.get(stem, {})
    if preferred and preferred in bucket:
        return bucket[preferred]
    for name, obj in bucket.items():
        if name != "__error__":
            return obj
    raise RuntimeError(f"无法加载槽位 {stem}: {bucket}")


def build_assembled(model: str, classes: dict, cfg, orig_sd: dict):
    """按 forward_mappings 语义逐模型接线，返回 (callable, weight_report)。"""
    wr = {}
    if model == "tsmixer":
        pre = pick(classes, "preprocessing")()
        emb = pick(classes, "embedding_tokenization")()
        enc = pick(classes, "encoder")(cfg)
        dec = pick(classes, "decoder")()
        post = pick(classes, "postprocessing")(cfg)
        wr["encoder"] = transfer_weights_smart(enc, orig_sd)
        wr["postprocessing"] = transfer_weights_smart(post, orig_sd)
        def f(x):
            h = pre(x); h = emb(h); h = enc(h); h = dec(h); return post(h)
        return f, wr

    if model == "nlinear":
        pre = pick(classes, "preprocessing")()
        emb = pick(classes, "embedding_tokenization")()
        enc = pick(classes, "encoder")(cfg.seq_len, cfg.pred_len)
        dec = pick(classes, "decoder")()
        post = pick(classes, "postprocessing")()
        wr["encoder"] = transfer_weights_smart(enc, orig_sd)
        def f(x):
            xc, seq_last = pre(x)
            xc = emb(xc)
            y = enc(xc.permute(0, 2, 1)).permute(0, 2, 1)  # FWM: permute -> (B,C,L), out (B,C,H)
            y = dec(y)
            return post(y, seq_last)
        return f, wr

    if model == "itransformer":
        pre = pick(classes, "preprocessing")(cfg)
        emb = pick(classes, "embedding_tokenization")(cfg)
        enc = pick(classes, "encoder")(cfg)
        dec = pick(classes, "decoder")(cfg)
        post = pick(classes, "postprocessing")(cfg)
        for n, m in [("emb", emb), ("enc", enc), ("post", post)]:
            wr[n] = transfer_weights_smart(m, orig_sd)
        def f(x):
            h = pre(x); h = emb(h); h = enc(h); h = dec(h); return post(h)
        return f, wr

    if model == "dlinear":
        # 生成为单个整模文件 Model(configs)
        m = pick(classes, "dlinear", "Model")(cfg)
        wr["model"] = transfer_weights_smart(m, orig_sd)
        return m, wr

    if model == "patchtst":
        # 按 FWM 手工接线：需要把 encoder 的 attn_layers / norm_layer 手动组装
        import torch.nn as nn
        pre_pack = classes.get("preprocessing", {})
        emb_pack = classes.get("embedding_tokenization", {})
        enc_pack = classes.get("encoder", {})
        dec_pack = classes.get("decoder", {})
        post_pack = classes.get("postprocessing", {})
        InstanceNorm = pre_pack["InstanceNormalization"]
        Denorm = pre_pack["Denormalization"]
        PatchEmbedding = emb_pack["PatchEmbedding"]
        Encoder = enc_pack["Encoder"]
        EncoderLayer = enc_pack["EncoderLayer"]
        AttentionLayer = enc_pack["AttentionLayer"]
        FullAttention = enc_pack["FullAttention"]
        Transpose = enc_pack["Transpose"]
        NoOp = dec_pack["NoOpDecoder"]
        FlattenHead = post_pack["FlattenHead"]

        pre = InstanceNorm()
        emb = PatchEmbedding(cfg.d_model, cfg.patch_len, cfg.stride, cfg.stride, cfg.dropout)
        enc = Encoder(
            [EncoderLayer(
                AttentionLayer(FullAttention(False, None, attention_dropout=cfg.dropout,
                                             output_attention=False), cfg.d_model, cfg.n_heads),
                cfg.d_model, cfg.d_ff, dropout=cfg.dropout, activation=cfg.activation)
             for _ in range(cfg.e_layers)],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(cfg.d_model), Transpose(1, 2)))
        dec = NoOp()
        Np = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
        post = FlattenHead(cfg.enc_in, Np * cfg.d_model, cfg.pred_len)
        denorm = Denorm()
        for m in (pre, emb, enc, dec, post, denorm):
            m.eval()
        for n, m in [("emb", emb), ("enc", enc), ("post", post)]:
            wr[n] = transfer_weights_smart(m, orig_sd)

        def f(x):
            xn, means, stdev = pre(x)                       # (B,L,C), (B,1,C), (B,1,C)
            enc_out, n_vars = emb(xn.permute(0, 2, 1))      # (B*C,Np,d), C
            enc_out, _ = enc(enc_out)                       # (B*C,Np,d)
            enc_out = dec(enc_out)
            # 对齐原模型 forecast: enc_out [B*C,Np,d] -> reshape [B,C,Np,d] -> permute [B,C,d,Np] -> flatten -> head
            z = enc_out.reshape(-1, cfg.enc_in, Np, cfg.d_model).permute(0, 1, 3, 2)  # (B,C,d,Np)
            y = post(z)                                     # (B,C,H)
            y = y.permute(0, 2, 1)                          # (B,H,C)
            return denorm(y, means, stdev, cfg.pred_len)
        return f, wr
    return None, wr


def main():
    results = []
    for name in MODELS:
        cfg = build_configs()
        torch.manual_seed(0)
        import importlib
        mod = importlib.import_module(f"zoo.models.{name}")
        model = mod.Model(cfg)
        model.eval()
        orig_sd = model.state_dict()
        g = torch.Generator().manual_seed(1)
        x = torch.randn(4, cfg.seq_len, cfg.enc_in, generator=g)

        rec = {"model": name, "pass": False, "max_abs_diff": None, "error": "", "weights": {}}
        try:
            with torch.no_grad():
                y0 = _forward_model(model, x)
            classes = load_classes(name)
            f, wr = build_assembled(name, classes, cfg, orig_sd)
            rec["weights"] = wr
            if f is None:
                rec["error"] = "未能完成装配（见 weights.note）"
            else:
                with torch.no_grad():
                    y1 = f(x)
                delta = (y0 - y1).abs()
                rec["max_abs_diff"] = delta.max().item()
                rec["shape_ok"] = tuple(y1.shape) == tuple(y0.shape)
                rec["pass"] = bool(torch.allclose(y0, y1, atol=1e-5, rtol=1e-4))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        results.append(rec)
        print(f"[{name:<13}] {'PASS' if rec['pass'] else 'FAIL':<5} "
              f"max|Δ|={rec['max_abs_diff']}  "
              + (f"err={rec['error']}" if rec["error"] else f"权重={ {k: (v['mapped'], v['total']) for k,v in rec['weights'].items() if isinstance(v,dict) and 'mapped' in v} }"),
              flush=True)
    (RUNS / "verify_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
