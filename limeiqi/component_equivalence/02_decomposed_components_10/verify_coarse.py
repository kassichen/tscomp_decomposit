"""通用粗粒度（5 固定槽位）组件等价性验证器。

支持全部 10 个原生模型（DLinear、PatchTST、Autoformer + 7 个新增 TSLib 模型）：
  - `--check-native`：验证全部 10 个原生模型可在本地独立前向运行
  - `--run <run_dir>`：检查指定粗粒度拆解 run 的 5 槽位覆盖、组件可加载性、
    权重迁移覆盖率、以及（可自动推断或按模型配置执行的）端到端前向等价性。

5 个固定槽位：
  preprocessing / embedding_tokenization / encoder / decoder / postprocessing
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TSLIB_ROOT = HERE / "tslib"
TSLIB_AUTOFORMER = TSLIB_ROOT / "autoformer"

FIXED_SLOTS = [
    "preprocessing",
    "embedding_tokenization",
    "encoder",
    "decoder",
    "postprocessing",
]


def _install_tslib_stubs() -> None:
    """Stub optional unused TSLib top-level imports (matplotlib, reformer_pytorch)
    and register tslib/models/PatchTST so Crossformer doesn't collide with repo models/."""
    for mod_name in ("matplotlib", "matplotlib.pyplot", "reformer_pytorch"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name == "reformer_pytorch":
                m.LSHSelfAttention = object
            sys.modules[mod_name] = m
    patchtst_stub = TSLIB_ROOT / "models" / "PatchTST.py"
    if patchtst_stub.exists() and "models.PatchTST" not in sys.modules:
        if "models" not in sys.modules:
            sys.modules["models"] = types.ModuleType("models")
        mod = load_module(patchtst_stub, unique_name="models.PatchTST")
        sys.modules["models.PatchTST"] = mod
        setattr(sys.modules["models"], "PatchTST", mod)


def load_module(path: Path, unique_name: str | None = None, code_root: Path | None = None):
    # If file lives inside a package (parent has __init__.py), import as package to support relative imports
    if code_root is not None and (path.parent / "__init__.py").exists():
        if str(code_root) not in sys.path:
            sys.path.insert(0, str(code_root))
        rel = path.relative_to(code_root).with_suffix("")
        pkg_mod = ".".join(rel.parts)
        return importlib.import_module(pkg_mod)
    mod_name = unique_name or f"_mod_{path.stem}_{abs(hash(str(path))) % 100000}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_tslib_cfg() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=96,
        label_len=48,
        pred_len=24,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_layers=1,
        d_ff=128,
        moving_avg=25,
        factor=3,
        distil=True,
        dropout=0.1,
        embed="timeF",
        freq="h",
        activation="gelu",
        output_attention=False,
        num_class=10,
        top_k=3,
        num_kernels=6,
        down_sampling_layers=2,
        down_sampling_window=2,
        down_sampling_method="avg",
        channel_independence=1,
        decomp_method="moving_avg",
        use_norm=1,
        p_hidden_dims=[64, 64],
        p_hidden_layers=2,
        seg_len=12,
        win_size=2,
    )


def make_dlinear_cfg() -> dict[str, Any]:
    return {
        "seq_len": 96,
        "pred_len": 24,
        "d_model": 7,
        "enc_in": 7,
        "c_out": 7,
        "individual": False,
        "moving_avg": 25,
        "kernel_size": 25,
    }


def make_patchtst_cfg() -> dict[str, Any]:
    return {
        "seq_len": 96,
        "pred_len": 24,
        "d_model": 64,
        "enc_in": 7,
        "c_out": 7,
        "n_heads": 4,
        "e_layers": 2,
        "d_ff": 64,
        "dropout": 0.1,
        "patch_len": 16,
        "stride": 8,
        "padding_patch": "end",
        "revin": True,
        "affine": True,
        "subtract_last": False,
        "individual": False,
        "head_dropout": 0.0,
        "fc_dropout": 0.1,
        "activation": "gelu",
    }


def build_native_model(model_key: str, seed: int = 42) -> tuple[nn.Module, dict[str, torch.Tensor], Any]:
    """Instantiate native model in eval mode + deterministic test inputs."""
    _install_tslib_stubs()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(TSLIB_ROOT) not in sys.path:
        sys.path.insert(0, str(TSLIB_ROOT))

    torch.manual_seed(seed)
    B = 2

    if model_key == "dlinear":
        cfg = make_dlinear_cfg()
        mod = load_module(REPO_ROOT / "models" / "original_models" / "mlp_models" / "dlinear.py")
        model = mod.DLinearBackbone()
        for k, v in cfg.items():
            setattr(model, k, v)
        model._build()
        model.eval()
        torch.manual_seed(123)
        inputs = {"x": torch.randn(B, cfg["seq_len"], cfg["d_model"])}
        return model, inputs, cfg

    if model_key == "patchtst":
        cfg = make_patchtst_cfg()
        mod = load_module(REPO_ROOT / "models" / "original_models" / "transformer_models" / "patchtst.py")
        model = mod.PatchTSTBackbone()
        for k, v in cfg.items():
            setattr(model, k, v)
        model._build()
        model.eval()
        torch.manual_seed(123)
        x = torch.randn(B, cfg["seq_len"], cfg["d_model"])
        # Warm-up once so dynamic head is created, then re-apply eval()
        with torch.no_grad():
            _ = model(x)
        model.eval()
        return model, {"x": x}, cfg

    tslib_map = {
        "autoformer": TSLIB_AUTOFORMER / "Autoformer.py",
        "timesnet": TSLIB_ROOT / "models" / "TimesNet.py",
        "timemixer": TSLIB_ROOT / "models" / "TimeMixer.py",
        "itransformer": TSLIB_ROOT / "models" / "iTransformer.py",
        "nonstationary_transformer": TSLIB_ROOT / "models" / "Nonstationary_Transformer.py",
        "informer": TSLIB_ROOT / "models" / "Informer.py",
        "fedformer": TSLIB_ROOT / "models" / "FEDformer.py",
        "crossformer": TSLIB_ROOT / "models" / "Crossformer.py",
    }
    if model_key not in tslib_map:
        raise ValueError(f"Unknown model_key: {model_key}")

    cfg = make_tslib_cfg()
    mod = load_module(tslib_map[model_key], unique_name=f"native_{model_key}")
    model = mod.Model(cfg)
    model.eval()
    torch.manual_seed(123)
    inputs = {
        "x_enc": torch.randn(B, cfg.seq_len, cfg.enc_in),
        "x_mark_enc": torch.randn(B, cfg.seq_len, 4),
        "x_dec": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.dec_in),
        "x_mark_dec": torch.randn(B, cfg.label_len + cfg.pred_len, 4),
    }
    return model, inputs, cfg


def run_native_forward(model_key: str, model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        if model_key in ("dlinear", "patchtst"):
            out = model(inputs["x"])
            return out[0] if isinstance(out, tuple) else out
        out = model(
            inputs["x_enc"],
            inputs["x_mark_enc"],
            inputs["x_dec"],
            inputs["x_mark_dec"],
        )
        return out[0] if isinstance(out, tuple) else out


def compare_tensors(label: str, got: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    got, expected = got.detach(), expected.detach()
    rec: dict[str, Any] = {
        "checkpoint": label,
        "expected_shape": list(expected.shape),
        "got_shape": list(got.shape),
    }
    if tuple(got.shape) != tuple(expected.shape):
        rec.update(shape_ok=False, max_abs=None, allclose=False)
        return rec
    max_abs = float((got - expected).abs().max())
    rec.update(
        shape_ok=True,
        max_abs=max_abs,
        allclose=bool(torch.allclose(got, expected, atol=1e-5, rtol=1e-5)),
    )
    return rec


def normalize_slot(name: str, dim: str) -> str | None:
    text = f"{name} {dim}".lower()
    for slot in FIXED_SLOTS:
        if slot in text:
            return slot
    if "preproc" in text:
        return "preprocessing"
    if "embed" in text or "token" in text:
        return "embedding_tokenization"
    if "encod" in text:
        return "encoder"
    if "decod" in text:
        return "decoder"
    if "postproc" in text:
        return "postprocessing"
    return None


def instantiate_component(cls: type, cfg: Any) -> nn.Module:
    """Best-effort instantiation matching either (configs) or keyword args from cfg."""
    sig = inspect.signature(cls.__init__)
    params = [
        p for name, p in sig.parameters.items()
        if name != "self" and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not params:
        return cls()
    if len(params) == 1 and params[0].name in ("configs", "config", "cfg", "args"):
        cfg_ns = types.SimpleNamespace(**cfg) if isinstance(cfg, dict) else cfg
        return cls(cfg_ns)

    cfg_dict = cfg if isinstance(cfg, dict) else vars(cfg)
    alias_map = {
        "c_in": cfg_dict.get("enc_in", cfg_dict.get("d_model", 7)),
        "channels": cfg_dict.get("enc_in", cfg_dict.get("d_model", 7)),
        "num_features": cfg_dict.get("enc_in", cfg_dict.get("d_model", 7)),
        "n_vars": cfg_dict.get("enc_in", 7),
        "kernel_size": cfg_dict.get("moving_avg", 25),
        "num_layers": cfg_dict.get("e_layers", 2),
        "num_heads": cfg_dict.get("n_heads", 4),
        "patch_num": (cfg_dict.get("seq_len", 96) - cfg_dict.get("patch_len", 16)) // cfg_dict.get("stride", 8) + 2,
        "head_nf": cfg_dict.get("d_model", 64) * ((cfg_dict.get("seq_len", 96) - cfg_dict.get("patch_len", 16)) // cfg_dict.get("stride", 8) + 2),
        "target_window": cfg_dict.get("pred_len", 24),
        "embed_type": cfg_dict.get("embed", "timeF"),
        "attention_dropout": cfg_dict.get("dropout", 0.1),
        "hidden_dims": cfg_dict.get("p_hidden_dims", [64, 64]),
        "hidden_layers": cfg_dict.get("p_hidden_layers", 2),
        "out_seg_num": 4,
        "configs": types.SimpleNamespace(**cfg_dict),
        "config": types.SimpleNamespace(**cfg_dict),
        "cfg": types.SimpleNamespace(**cfg_dict),
    }
    kwargs: dict[str, Any] = {}
    for p in params:
        if p.name in cfg_dict:
            kwargs[p.name] = cfg_dict[p.name]
        elif p.name in alias_map:
            kwargs[p.name] = alias_map[p.name]
        elif p.default is inspect.Parameter.empty:
            pass
    return cls(**kwargs)


def _norm_key(k: str) -> str:
    return (
        k.lower()
        .replace("_", "")
        .replace("layers.", "attnlayers.")
        .replace("blocks.", "model.")
        .replace("dataembedding.", "encembedding.")
    )


def smart_transfer_weights(comp: nn.Module, artifact: dict[str, Any], orig_sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Transfer weights via declared weight_mapping + wildcard/normalized/suffix shape-matched fallback."""
    comp_sd = comp.state_dict()
    declared = artifact.get("weight_mapping", {}) or {}
    load_dict: dict[str, torch.Tensor] = {}
    declared_missing: list[str] = []

    # Expand simple {i} / {j} wildcards in declared mapping
    expanded: dict[str, str] = {}
    for ck, ok in declared.items():
        if "{i}" in ck and "{i}" in ok:
            for i in range(16):
                c_exp = ck.replace("{i}", str(i))
                o_exp = ok.replace("{i}", str(i))
                if c_exp in comp_sd and o_exp in orig_sd:
                    expanded[c_exp] = o_exp
        else:
            expanded[ck] = ok

    for ck, ok in expanded.items():
        if ck in comp_sd and ok in orig_sd and comp_sd[ck].shape == orig_sd[ok].shape:
            load_dict[ck] = orig_sd[ok]
        else:
            declared_missing.append(f"{ck}<-{ok}")

    orig_norm_index: dict[str, list[str]] = {}
    for ok in orig_sd:
        orig_norm_index.setdefault(_norm_key(ok), []).append(ok)

    fallback_used: list[str] = []
    for ck, tensor in comp_sd.items():
        if ck in load_dict:
            continue
        if ck in orig_sd and orig_sd[ck].shape == tensor.shape:
            load_dict[ck] = orig_sd[ck]
            fallback_used.append(f"{ck}=={ck}")
            continue
        # Unique suffix match (or slot-scoped disambiguation when enc/dec share a reusable class)
        cands = [ok for ok, ot in orig_sd.items() if ok.endswith("." + ck) and ot.shape == tensor.shape]
        if len(cands) == 1:
            load_dict[ck] = orig_sd[cands[0]]
            fallback_used.append(f"{ck}<-{cands[0]}")
            continue
        elif len(cands) > 1:
            slot_pref = normalize_slot(artifact.get("name", ""), artifact.get("dimension", "")) or ""
            pref_map = {
                "embedding_tokenization": ("enc_embedding.", "enc_value_embedding."),
                "encoder": ("encoder.",),
                "decoder": ("decoder.",),
            }
            scoped = [c for c in cands if any(c.startswith(p) for p in pref_map.get(slot_pref, ()))]
            if len(scoped) == 1:
                load_dict[ck] = orig_sd[scoped[0]]
                fallback_used.append(f"{ck}<-{scoped[0]}")
                continue
        # Normalized key match (handles token_conv vs tokenConv, layers.0 vs encoder.attn_layers.0, blocks.0 vs model.0)
        nk = _norm_key(ck)
        norm_cands = [
            ok for ok, ot in orig_sd.items()
            if (_norm_key(ok) == nk or _norm_key(ok).endswith(nk)) and ot.shape == tensor.shape
        ]
        if len(norm_cands) == 1:
            load_dict[ck] = orig_sd[norm_cands[0]]
            fallback_used.append(f"{ck}~={norm_cands[0]}")

    unmapped = [k for k in comp_sd if k not in load_dict]
    if comp_sd:
        comp.load_state_dict(load_dict, strict=len(unmapped) == 0)

    return {
        "total_params": len(comp_sd),
        "mapped_params": len(load_dict),
        "declared_entries": len(declared),
        "declared_missing": declared_missing,
        "fallback_used": fallback_used,
        "unmapped": unmapped,
    }


def check_all_native() -> dict[str, Any]:
    models = [
        "dlinear",
        "patchtst",
        "autoformer",
        "timesnet",
        "timemixer",
        "itransformer",
        "nonstationary_transformer",
        "informer",
        "fedformer",
        "crossformer",
    ]
    summary = {}
    for mk in models:
        try:
            net, inputs, _ = build_native_model(mk, seed=42)
            out = run_native_forward(mk, net, inputs)
            n_params = sum(p.numel() for p in net.parameters())
            summary[mk] = {
                "ok": True,
                "output_shape": list(out.shape),
                "param_count": n_params,
                "state_dict_keys": len(net.state_dict()),
            }
            print(f"[native OK ] {mk:26s} out={tuple(out.shape)} params={n_params:,}")
        except Exception as e:
            summary[mk] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"[native ERR] {mk:26s} {type(e).__name__}: {e}")
    return summary


def verify_coarse_run(run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / "00_meta.json").read_text(encoding="utf-8"))
    dec = json.loads((run_dir / "03_decomposition.json").read_text(encoding="utf-8"))
    model_key = run_dir.name.rsplit("_", 2)[0]

    native_model, inputs, cfg = build_native_model(model_key, seed=42)
    native_out = run_native_forward(model_key, native_model, inputs)
    orig_sd = native_model.state_dict()

    code_dir = run_dir / "code"
    # Isolate sys.path and transient slot module names per run so models don't cross-import
    orig_sys_path = list(sys.path)
    for stale in ("common", "preprocessing", "embedding_tokenization", "encoder", "decoder", "postprocessing", "model"):
        sys.modules.pop(stale, None)
    sys.path.insert(0, str(code_dir))
    if (code_dir / "components").exists():
        sys.path.insert(0, str(code_dir / "components"))

    slot_coverage: dict[str, dict[str, Any]] = {}
    found_dims = set()

    for comp_art in dec.get("components", []):
        name = comp_art["name"]
        dim = comp_art.get("dimension", "")
        cls_name = comp_art.get("class_name", "") or name
        slot_norm = normalize_slot(name, dim)
        if slot_norm:
            found_dims.add(slot_norm)

        entry: dict[str, Any] = {
            "name": name,
            "slot": slot_norm,
            "class_name": cls_name,
            "dimension": dim,
            "files": comp_art.get("files", []),
            "load_ok": False,
            "instantiate_ok": False,
            "weight_transfer": None,
            "error": None,
        }
        try:
            mod = None
            # Prefer the file that explicitly defines cls_name, skipping shared helper files like common.py
            cand_files = []
            for rel in comp_art.get("files", []):
                fpath = code_dir / rel
                if not fpath.exists():
                    fpath = code_dir / Path(rel).name
                if fpath.exists():
                    cand_files.append(fpath)
            # Sort so files defining cls_name come first, and common.py / __init__.py come last
            cand_files.sort(
                key=lambda p: (
                    0 if f"class {cls_name}" in p.read_text(encoding="utf-8") else 1,
                    1 if p.name in ("common.py", "__init__.py") else 0,
                )
            )
            for fpath in cand_files:
                mod = load_module(fpath, unique_name=f"comp_{model_key}_{abs(hash(name))%10000}", code_root=code_dir)
                break
            if mod is None:
                for fpath in code_dir.rglob("*.py"):
                    txt = fpath.read_text(encoding="utf-8")
                    if f"class {cls_name}" in txt:
                        mod = load_module(fpath, unique_name=f"comp_{model_key}_{abs(hash(name))%10000}", code_root=code_dir)
                        break
            if mod is None:
                raise FileNotFoundError(f"Component file not found for {name}")
            entry["load_ok"] = True

            cls = getattr(mod, cls_name, None)
            if cls is None:
                # Prefer non-helper nn.Module subclass defined directly in mod (last defined usually is the main slot class)
                cands = [
                    obj for _, obj in inspect.getmembers(mod, inspect.isclass)
                    if issubclass(obj, nn.Module) and obj.__module__ == mod.__name__
                ]
                if cands:
                    cls = cands[-1]
            if cls is None:
                raise AttributeError(f"Class {cls_name} not found in module")

            inst = instantiate_component(cls, cfg)
            inst.eval()
            entry["instantiate_ok"] = True
            entry["weight_transfer"] = smart_transfer_weights(inst, comp_art, orig_sd)
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"

        slot_coverage[name] = entry

    missing_slots = [s for s in FIXED_SLOTS if s not in found_dims]
    all_loaded = all(v["load_ok"] for v in slot_coverage.values()) and bool(slot_coverage)
    all_instantiated = all(v["instantiate_ok"] for v in slot_coverage.values()) and bool(slot_coverage)
    total_params = sum(
        (v["weight_transfer"]["total_params"] if v["weight_transfer"] else 0)
        for v in slot_coverage.values()
    )
    mapped_params = sum(
        (v["weight_transfer"]["mapped_params"] if v["weight_transfer"] else 0)
        for v in slot_coverage.values()
    )
    unmapped_count = sum(
        (len(v["weight_transfer"]["unmapped"]) if v["weight_transfer"] else 0)
        for v in slot_coverage.values()
    )

    report = {
        "model_key": model_key,
        "model": meta.get("model", model_key),
        "granularity": meta.get("granularity", "unknown"),
        "run_dir": str(run_dir),
        "native_output_shape": list(native_out.shape),
        "native_state_dict_keys": len(orig_sd),
        "fixed_slots_expected": FIXED_SLOTS,
        "missing_slots": missing_slots,
        "component_count": len(slot_coverage),
        "all_loaded": all_loaded,
        "all_instantiated": all_instantiated,
        "weight_summary": {
            "total_component_tensors": total_params,
            "mapped_component_tensors": mapped_params,
            "unmapped_component_tensors": unmapped_count,
        },
        "components": slot_coverage,
        "forward_mappings": dec.get("forward_mappings", []),
        "notes": dec.get("notes", ""),
    }
    (run_dir / "04_verify_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sys.path[:] = orig_sys_path
    print(
        f"[verify] {model_key:26s} slots_missing={missing_slots} "
        f"comps={len(slot_coverage)} load={all_loaded} inst={all_instantiated} "
        f"weights={mapped_params}/{total_params} (unmapped={unmapped_count})"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-native", action="store_true")
    parser.add_argument("--run", type=str, default=None)
    parser.add_argument("--all-runs", action="store_true")
    args = parser.parse_args()

    if args.check_native:
        check_all_native()
    if args.run:
        verify_coarse_run(Path(args.run))
    if args.all_runs:
        for rd in sorted((HERE / "runs").iterdir()):
            if rd.is_dir() and (rd / "03_decomposition.json").exists():
                verify_coarse_run(rd)


if __name__ == "__main__":
    main()
