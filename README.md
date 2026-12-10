# Plato's Weight-Space

**Covariance-conditioned Procrustes weight editing for cross-model knowledge transfer.**

This repository tests whether a cross-model orthogonal Procrustes map (*Plato's Key*) can be folded into permanent, zero-gradient MLP weight edits across different LLM families (`Qwen` → `Llama`, `Qwen` → `Gemma`) without the cross-family regression collapse of plain ridge *Rotation Edits*.

- **Write-up:** [draft.md](draft.md)
- **Research brief:** [brief.md](brief.md)
- **Continual learning roadmap:** [NEXT_STEPS.md](NEXT_STEPS.md)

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
2. Zero-gradient Procrustes editing rescues **only dark memories** (`0%` on truly absent facts at safe scales, confirming *Edits Without Abilities*).
3. **Continual $C^{-1}$-LoRA (`B = 100` → `B = 1,000` sequential edits, zero replay buffer):** Plugging the same WikiText-2 covariance inverse + 3% norm cap + online Sherman-Morrison update into rank-1 LoRA ($\Delta W = b (a^\top \hat{C}^{-1})$) sweeps Standard LoRA, EWC (Fisher diagonal), and KL-regularized LoRA at `B = 100` (**96% / 84% / 13 Reg** on `Llama-3.2-3B`; **92% / 81% / 11 Reg** on `Gemma-2-2B`), and scales to **`B = 1,000`** on `Llama-3.2-3B` with **`82%` oldest-50 retention** (+12 pts over AlphaEdit-LoRA), **no perplexity cliff** (`19.25` vs. `31.19`), and **0% decay** under downstream SFT (which heals PPL to `13.83`).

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

# Run B=500 and B=1,000 lifelong wall + Edits Decay benchmarks
uv run python scripts/run_b500_and_decay.py
uv run python scripts/run_b500_and_decay.py --n-edits 1000 --methods lora_nullspace_cap_5s lora_c_inv_onl_cap_5s --output results/b1000_and_decay.json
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
│   ├── run_behavior_transfer.py   # Cross-family anti-sycophancy steering transfer stress test
│   ├── run_batched_edits.py       # Simultaneous batched edits (B = 1, 5, 10, 25) via Woodbury MEMIT
│   ├── run_cov_lora.py            # Cumulative C^-1-LoRA, AlphaEdit-LoRA, & Procrustes-init LoRA (B = 35)
│   ├── run_cov_lora_scale.py      # B = 100 continual C^-1-LoRA & online Sherman-Morrison stress test
│   ├── run_continual_baselines.py           # B = 100 head-to-head: Standard LoRA vs. EWC vs. KL-LoRA vs. capped C^-1-LoRA
│   ├── run_b500_and_decay.py                # B = 500 & B = 1,000 lifelong wall + WikiText-2 PPL + downstream SFT Edits Decay
│   ├── run_commutativity_and_matched_cap.py # Matched 3% cap ablation (B = 100) + 3-order path-dependence / commutativity test
│   └── make_figures.py                      # Generates publication figures in figures/ from results/*.json
└── tests/
    └── test_core.py               # Synthetic math unit tests
```
