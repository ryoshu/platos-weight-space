# Plato's Weight-Space

**Covariance-conditioned Procrustes weight editing for cross-model knowledge transfer.**

This repository tests whether a cross-model orthogonal Procrustes map (*Plato's Key*) can be folded into permanent, zero-gradient MLP weight edits across different LLM families (`Qwen` → `Llama`, `Qwen` → `Gemma`) without the cross-family regression collapse of plain ridge *Rotation Edits*.

- **Write-up:** [draft.md](draft.md)
- **Research brief:** [brief.md](brief.md)

---

## Key Results

Tested on CounterFact across 3 model families (layers `6–10`, 22–38% depth, 100 disjoint unrelated facts for regression checks):

| Pair | Method | Overall | Dark | Absent | Clean Para | Mean Reg (/100) | Max Reg |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B → Llama-3.2-3B` | Unedited recipient | 2.9% | 4.0% | 0.0% | 25.7% | 0.00 | 0 |
| | Plato's Key (`L8`, inference-time) | 11.4% | 16.0% | 0.0% | 17.1% | 0.00 | 0 |
| | Procrustes + Ridge (Ide-style, cap 0.03) | 25.7% | 36.0% | 0.0% | 14.3%* | 0.80 | 11 |
| | **Procrustes + MEMIT ($C^{-1}$, cap 0.03)** | **22.9%** | **32.0%** | 0.0% | 20.0% | **0.20** | **1** |
| | Rank-1 LoRA (5 Adam steps, text-level) | **100.0%** | **100.0%** | **100.0%** | **68.6%** | 1.43 | 5 |
| `Qwen2.5-7B → Gemma-2-2B` | Unedited recipient | 4.0% | 8.0% | 0.0% | 8.0% | 0.00 | 0 |
| | Plato's Key (`L8`, inference-time) | 2.0% | 4.0% | 0.0% | 6.0% | 0.00 | 0 |
| | Procrustes + Ridge (Ide-style, cap 0.03) | 0.0% | 0.0% | 0.0% | 0.0% | 33.14 | 67 |
| | **Procrustes + Prefix-MEMIT ($C^{-1}$, cap 0.03)** | **12.0%** | **24.0%** | 0.0% | 4.0% | **1.66** | **6** |

*\*Raw CounterFact paraphrase score from initial sweep.*

**Takeaways:**
1. Multi-layer Procrustes → MEMIT ($C^{-1}$ + 3% Frobenius norm cap) beats single-layer *Plato's Key* **2×–6×** on dark-memory rescue and cuts cross-family regressions **3.5×–20×** vs. Ide-style ridge.
2. It rescues **only dark memories** (`0%` on truly absent facts at safe scales, confirming *Edits Without Abilities*).
3. When target text is available, **5-step rank-1 LoRA** dominates on recall and paraphrase generalization; Procrustes-MEMIT wins strictly on collateral damage (`0.20` vs. `1.43–6.57` regressions) and zero-gradient / label-free execution.

---

## Quickstart

Requires Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/). Tested on an Apple M5 Pro (48 GB unified memory) via PyTorch MPS; donor and recipient models load sequentially so peak RAM stays under ~20 GB. All default models (`Qwen/Qwen2.5-7B`, `unsloth/Llama-3.2-3B`, `unsloth/gemma-2-2b`) are ungated.

```bash
# Install dependencies
uv sync --extra dev

# Run synthetic math unit tests (Procrustes, paraphrase denoising, MEMIT/AlphaEdit vs. ridge)
uv run pytest -v

# Run the primary kill-test (Qwen2.5-7B -> Llama-3.2-3B)
uv run python scripts/run_killtest.py --n-align 3500

# Run the full 3-stage suite (prefix-augmented keys, LoRA baseline, Gemma-2-2B replication)
uv run python scripts/run_overnight.py

# Run the cross-family anti-sycophancy behavioral transfer stress test
uv run python scripts/run_behavior_transfer.py
```

---

## Repository Structure

```
platos-weight-space/
├── brief.md                       # Research brief and pilot log
├── draft.md                       # Technical write-up
├── pyproject.toml                 # uv project & dependencies
├── src/
│   ├── data.py                    # CounterFact loading, recall scoring, dark/absent stratification
│   ├── activations.py             # Last-subject-token residual & MLP-key extraction + WikiText-2 covariance
│   ├── procrustes.py              # Thin-SVD Procrustes alignment & Plato's Key inference-time swap
│   ├── edit.py                    # Closed-form MLP editors (ridge, MEMIT C^-1, AlphaEdit) + norm cap + sequential edit
│   └── eval.py                    # Held-out paraphrase & 100-question unrelated regression evaluation
├── scripts/
│   ├── run_killtest.py            # End-to-end single-pair kill-test runner
│   ├── sweep_hyperparams.py       # Norm-cap and layer-scale sweep on cached activations
│   ├── run_sequential_eval.py     # Sequential MEMIT propagation & distractor-stripped paraphrase eval
│   ├── run_overnight.py           # 3-stage suite: prefix keys, Rank-1 LoRA baseline, Gemma-2-2B pair
│   └── run_behavior_transfer.py   # Cross-family anti-sycophancy steering transfer stress test
└── tests/
    └── test_core.py               # Synthetic math unit tests
```
