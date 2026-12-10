"""数值等价验证（Global Consolidation 的 ExecCheck 与组件级参考对比）。

- 端到端（方案 Step 1 / RQ2）：装配模型 f_c 与原模型 M 加载同一份权重，
  同一输入下 allclose(atol=1e-5, rtol=1e-4)，报告 max|Δ| 与相对误差。
- 组件级参考（方案 Step 2 / RQ1）：在原模型对应槽位处挂 forward_hook 捕获
参考中间张量，每个组件以参考输入单独运行，输出与参考对比，产出漂移表。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_DIR = str(HERE / "source_model")   # 本地源模型副本（不跨项目）
for p in (str(HERE), str(HERE / "components"), SOURCE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from models.PatchTST import Model
from reassemble import ReassembledPatchTST, remap_name, remap_state_dict

ATOL, RTOL = 1e-5, 1e-4


def _hook_pre(name, goldens):
    def fn(m, inp):
        goldens[name] = inp[0].detach().clone()
    return fn


def _hook_post(name, goldens):
    def fn(m, args, out):  # torch>=2.x: forward_hook(module, args, output)
        goldens[name] = (out[0] if isinstance(out, tuple) else out).detach().clone()
    return fn


def run_end2end(configs, seed=0, batch=2):
    """Step 1：端到端重组等价（RQ2 总判据）。"""
    torch.manual_seed(seed)
    M = Model(configs)
    f_c = ReassembledPatchTST(configs)
    f_c.load_state_dict(remap_state_dict(M.state_dict()))  # 同一份权重加载组件
    M.eval()
    f_c.eval()

    torch.manual_seed(seed + 123)
    x = torch.randn(batch, configs.seq_len, configs.enc_in)

    with torch.no_grad():
        y_orig = M.forward(x, None, None, None)
        y_reasm = f_c.forward(x, None, None, None)

    delta = (y_orig - y_reasm).abs()
    max_abs = delta.max().item()
    rel_err = (delta / (y_orig.abs() + 1e-8)).max().item()
    passed = bool(torch.allclose(y_orig, y_reasm, atol=ATOL, rtol=RTOL))
    return {
        "max_abs_diff": max_abs,
        "max_rel_err": rel_err,
        "pass": passed,
        "y_orig": y_orig,
        "y_reasm": y_reasm,
        "x": x,
        "model": M,
        "reassembled": f_c,
    }


def run_component_golden(configs, seed=0, batch=2):
    """Step 2：组件级参考基准（RQ1 定位漂移）。

    返回漂移表：每行一个组件 + max|Δ| + 是否过 allclose。
    """
    torch.manual_seed(seed)
    M = Model(configs)
    f_c = ReassembledPatchTST(configs)
    f_c.load_state_dict(remap_state_dict(M.state_dict()))
    M.eval()
    f_c.eval()

    torch.manual_seed(seed + 123)
    x = torch.randn(batch, configs.seq_len, configs.enc_in)

    # 在原模型对应槽位处捕获参考中间张量
    goldens = {}
    handles = [
        M.patch_embedding.register_forward_pre_hook(_hook_pre("tok_in", goldens)),
        M.patch_embedding.register_forward_hook(_hook_post("tok_out", goldens)),
        M.encoder.register_forward_pre_hook(_hook_pre("enc_in", goldens)),
        M.encoder.register_forward_hook(_hook_post("enc_out", goldens)),
        M.head.register_forward_pre_hook(_hook_pre("head_in", goldens)),
        M.head.register_forward_hook(_hook_post("head_out", goldens)),
    ]
    with torch.no_grad():
        y_orig = M.forward(x, None, None, None)
    for h in handles:
        h.remove()

    # 每个组件以参考输入单独运行
    with torch.no_grad():
        norm_out = f_c.normalization(x, mode="norm")
        tok_out, _ = f_c.tokenization(goldens["tok_in"])
        enc_out, _ = f_c.backbone(goldens["enc_in"])
        head_out = f_c.output_head(goldens["head_in"])
        denorm_out = f_c.normalization(goldens["head_out"].permute(0, 2, 1),
                                       mode="denorm", horizon=configs.pred_len)

    rows = [
        ("Normalization.norm", norm_out, goldens["tok_in"].permute(0, 2, 1)),
        ("Tokenization", tok_out, goldens["tok_out"]),
        ("Backbone", enc_out, goldens["enc_out"]),
        ("OutputHead", head_out, goldens["head_out"]),
        ("Normalization.denorm", denorm_out, y_orig),
    ]
    table = []
    for name, a, b in rows:
        d = (a - b).abs().max().item()
        ok = bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL))
        table.append({"component": name, "max_abs_diff": d, "pass": ok})
    return table


def run_gradient(configs, seed=0, batch=2, mode="train"):
    """Step 4：梯度一致性 —— 同权重 / 同输入 / 同 loss 下，比较两模型参数梯度。

    train 模式下用同一 RNG 状态跑两个 forward（dropout 掩码一致），
    证明不仅 forward 一致，学习动态（优化轨迹）也一致。
    """
    torch.manual_seed(seed)
    M = Model(configs)
    f_c = ReassembledPatchTST(configs)
    f_c.load_state_dict(remap_state_dict(M.state_dict()))
    if mode == "train":
        M.train()
        f_c.train()
    else:
        M.eval()
        f_c.eval()

    torch.manual_seed(seed + 123)
    x = torch.randn(batch, configs.seq_len, configs.enc_in)
    target = torch.randn(batch, configs.pred_len, configs.c_out)

    # 同一 RNG 状态：保证 train 模式下 dropout 掩码一致，forward 逐位相同
    rng = torch.get_rng_state()
    y_orig = M.forward(x, None, None, None)
    torch.set_rng_state(rng)
    y_reasm = f_c.forward(x, None, None, None)

    loss_fn = torch.nn.MSELoss()
    loss_orig = loss_fn(y_orig, target)
    loss_reasm = loss_fn(y_reasm, target)
    M.zero_grad()
    f_c.zero_grad()
    loss_orig.backward()
    loss_reasm.backward()

    grads_orig = dict(M.named_parameters())
    grads_reasm = dict(f_c.named_parameters())
    rows = []
    for k_orig, p_orig in grads_orig.items():
        k_new = remap_name(k_orig)
        if k_new is None:
            rows.append({"param": k_orig, "max_abs_diff": None, "pass": False,
                         "note": "未映射"})
            continue
        p_new = grads_reasm.get(k_new)
        if p_new is None or p_orig.grad is None or p_new.grad is None:
            rows.append({"param": k_orig, "max_abs_diff": None, "pass": False,
                         "note": "梯度缺失"})
            continue
        d = (p_orig.grad - p_new.grad).abs().max().item()
        rows.append({"param": k_orig, "max_abs_diff": d,
                     "pass": bool(torch.allclose(p_orig.grad, p_new.grad,
                                                 atol=ATOL, rtol=RTOL))})

    n_params = len(rows)
    n_pass = sum(1 for r in rows if r["pass"])
    max_grad_diff = max((r["max_abs_diff"] for r in rows if r["max_abs_diff"] is not None),
                        default=float("nan"))
    return {
        "mode": mode,
        "loss_orig": loss_orig.item(),
        "loss_reasm": loss_reasm.item(),
        "loss_diff": abs(loss_orig.item() - loss_reasm.item()),
        "n_params": n_params,
        "n_pass": n_pass,
        "max_grad_diff": max_grad_diff,
        "pass": n_pass == n_params,
        "rows": rows,
    }
