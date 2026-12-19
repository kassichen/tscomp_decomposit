# TSCOMP-Agent: Automated Decomposition of Time Series Forecasting Models

TSCOMP-Agent is a framework that autonomously decomposes complex time series forecasting models into semantically meaningful, independently verifiable components using LLM agents. It implements the three-stage decomposition pipeline from the TSCOMP methodology.

---

## Overview

The framework takes a model's source code and state_dict as input, and produces:

- **Stage 1 — Decomposition Proposal**: LLM reads model source, identifies independent computational mechanisms, outputs component partition with tensor shape contracts
- **Stage 2 — Component Implementation**: LLM generates executable PyTorch module code for each component + forward mappings (assembly table), verified by deterministic checks (syntax, import, registration, forward shape consistency)
- **Stage 3 — Reassembly & Numerical Verification**: Assembler builds the full model from components, loads original weights, and verifies with `torch.allclose(atol=1e-5, rtol=1e-4)`

### Five Standardized Slots

Components are mapped to a fixed set of orthogonal slots (following CombinationTS, ICML 2026):

| Slot | Reference Shape | Description |
|------|----------------|-------------|
| `input_transform` | `(B,L,C)->(B,L,C)` | Input transformation (RevIN, seasonal decomposition, detrending) |
| `embedding` | `(B,L,C)->(B*C,Np,d)` | View embedding — tokenization strategy (patch/variate/point-wise) |
| `encoder` | `(B*C,Np,d)->(B*C,Np,d)` | Token interaction (Attention/MLP/Identity) |
| `decoder` | `(B*C,Np,d)->(B,H,C)` | Projection to prediction horizon |
| `output_transform` | `(B,H,C)->(B,H,C)` | Inverse of input transformation |

---

## Repository Structure

```
TSCOMP_decomposer/
├── framework/                     # Model-agnostic decomposition framework
│   ├── slots.py                   #    5 standardized slot schema + granularity rules
│   ├── artifacts.py               #    Inter-stage data structures (Proposal, ForwardMapping, Candidate)
│   ├── checks.py                  #    Deterministic verification gates
│   ├── contracts.py               #    Tensor shape contract parsing & standard dim validation
│   ├── shape_probe.py             #    Forward shape gate: executes forward on dummy input
│   ├── runlog.py                  #    Full process recorder (events, code versions, LLM rounds)
│   ├── pipeline.py                #    3-stage pipeline skeleton (refine/repair loops)
│   ├── llm.py                     #    LLM client (Anthropic/OpenAI dual protocol + Mock)
│   ├── llm_stage1.py              #    LLM-driven Stage 1 (explore/propose/refine)
│   └── llm_stage2.py              #    LLM-driven Stage 2 (code generation + 11 forward mapping checks)
├── zoo/                           # Multi-model benchmark (10 models)
│   ├── models/                    #    Model source files
│   ├── decomp/                    #    Reference decompositions (components + assembly + weight maps)
│   ├── runner.py                  #    Universal assembler + numerical verification
│   ├── run_llm.py                 #    Full LLM 3-stage pipeline entry point
│   ├── debug_stage2.py            #    Stage-1 + Stage-2 only debug runner
│   ├── compare_runs.py            #    Cross-run cross-version code diff
│   ├── generated/                 #    Final component code snapshots
│   ├── runs/                      #    Full run records (events, code versions, LLM traces)
│   └── results/                   #    Reference/LLM results + summary
├── decompositions/patchtst/       # PatchTST decomposition instance
│   ├── source_model/              #    Original model source
│   ├── components/                #    Hand-written reference components
│   ├── fixtures/                  #    Decomposition artifacts (proposals, mappings)
│   ├── decompose_llm.py           #    Two-group experiment driver
│   └── assemble.py                #    PatchTST-specific assembler
└── reports/                       # Experiment reports
```

---

## Recent Framework Changes (2026-12-18)

### Stage 1 Prompt Fixes — Three Systematic Issues

Based on 5-model regression (DLinear/NLinear/iTransformer/TSMixer/PatchTST):

| Issue | Models Affected | Fix |
|-------|----------------|-----|
| **A**: Contract-glue boundary confusion — natural language in glue list vs. symbolic contract check | 4/5 | System prompt requires exact `(dims)->(dims)` format; JSON schema examples cleaned |
| **B**: Non-converging refine — feedback didn't cite existing glue entries | 3/5 | Concern text references current glue entries; dedup detection added |
| **C**: Forward order misalignment — LLM overrides source order with domain knowledge | PatchTST | Prompt: "glue array order = forward execution order" |

**Result (post-fix)**: 5/5 models pass in 0-1 refine rounds (from 3+ previously).

### Stage 2 Framework — Three Structural Fixes

1. **Glue operator expansion (2 → 23 ops)**: Added transpose, unsqueeze, squeeze, flatten, unflatten, cat, chunk, add, indexing, etc. to the set of allowed pure-shape-transform operations. Added symbolic (dimension-label) and concrete (tensor execution) shape inference.

2. **Multi-parameter forward support**: `ForwardMapping.inputs` field lets the LLM declare parameter sources per segment (`output`/`x`/`state.X`). Assembler uses this instead of position-based hardcoding.

3. **Weight alignment relaxation**: `weight_map` made optional. Added `align_weight_keys()`: exact match → common-prefix removal → suffix match, transferring weight key alignment from LLM generation to deterministic algorithm.

### Forward Shape Gate (ShapeProbe)

New `framework/shape_probe.py`: constructs dummy input per declared contract, executes actual forward pass, verifies output shape and finiteness. Failure details feed back into LLM repair loop.

---

## Test Results

### Stage 1 — Proposal Quality (5 models, new framework)

| Model | Components | Glue | Refine Rounds | Pass |
|-------|-----------|------|---------------|------|
| PatchTST | 6 | 5 | 1 | Yes |
| DLinear | 4 | 4 | 0 | Yes |
| iTransformer | 4 | 3 | 0 | Yes |
| TSMixer | 3 | 3 | 0 | Yes |
| NLinear | 3 | 2 | 0 | Yes |

LLM calls: 11 total, input tokens: 26.4K.

### Stage 2 — Code Generation + Shape Gate (5 models, new framework)

| Model | Components | Shape Gate | Result |
|-------|-----------|------------|--------|
| DLinear | 4/4 | 3/1 pass/fail | `nn.Linear(L, H)` + permute mismatch — embedding dimension vs. data layout |
| NLinear | 3/3 | 3/0 | All pass |
| iTransformer | 3/3 | 3/0 | All pass |
| TSMixer | 3/3 | 2/1 | Same Linear dimension issue as DLinear |
| PatchTST | 4/5 | 4/0/1 skip | TransformerEncoder timed out |

**Key finding**: DLinear/TSMixer linear layer components exhibit a recurring pattern — LLM defines `nn.Linear(seq_len, pred_len)` expecting L as the last dimension, then applies permute to `(B,C,L)->(B,L,C)`, but the actual last dimension becomes C(=7) instead of L(=96), causing matrix multiplication dimension mismatch.

### Known Issues

| Priority | Issue | Description |
|----------|-------|-------------|
| High | Stage1-Stage2 contract alignment check too strict | `fwm_component_contract` requires verbatim match between proposal and segment contracts, but they may legitimately differ across glue segments |
| High | `nn.Linear(L,H)` + permute pattern | LLM's habitual Linear construction doesn't match actual data layout after permute |
| Medium | Cross-segment state bus | LLM declares `provides` but generated code doesn't save the attribute |
| Medium | Branch topology | Linear chain cannot express parallel computation paths (DLinear) |
| Medium | `reshape[-1]` semantic drift | Index slicing replaced by full flatten (GRU/Transformer) |

---

## Quick Start

```bash
# Install dependencies
pip install torch numpy pandas einops

# Run reference decomposition (manual components, 10 models)
python -m zoo.runner

# Run LLM decomposition (single model)
python -m zoo.run_llm --models dlinear

# Run LLM decomposition (all 5 test models)
python -m zoo.run_llm --models dlinear nlinear itransformer tsmixer patchtst

# Debug: stage 1 + stage 2 only (no FWM, no assembly)
python -m zoo.debug_stage2 --models dlinear
```

---

## Reference

- Kassie Chen. *TSCOMP-AGENT: Automated Decomposition and Reassembly of Time Series Forecasting Models via LLM Agents*. ICLR 2027 under review.
- *CombinationTS: A modular framework for understanding time-series forecasting models*. ICML 2026.