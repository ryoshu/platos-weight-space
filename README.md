# Plato's Weight-Space

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25071816.svg)](https://doi.org/10.5281/zenodo.25071816)

**Functional Path Dependence in Large Language Models: Geometrically Constrained Continual Knowledge Editing**

This repository investigates cross-model Procrustes weight editing (*Plato's Key* / *Rotation Edits*) and continual inverse-covariance-conditioned rank-1 LoRA ($\Delta W = b (a^\top \hat{C}^{-1})$) across three model families (`Qwen`, `Llama`, `Gemma`), CounterFact, ZsRE (first-token and full-answer exact match), and ARC-Easy.

- **Preprint (Zenodo):** [doi.org/10.5281/zenodo.25071816](https://doi.org/10.5281/zenodo.25071816) | **Local PDF:** [paper/main.pdf](paper/main.pdf) | **LaTeX source:** [paper/main.tex](paper/main.tex)
- **Technical draft:** [draft.md](draft.md)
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
2. Zero-gradient Procrustes editing rescues **only dark memories** (`0%` on operationally absent facts, `rank > 50`, at safe scales, confirming *Edits Without Abilities*).
3. **Continual $C^{-1}$-LoRA (3-seed matched-cap `B = 100`, `ZsRE` + `ARC-Easy`, $\beta$-sweep + RLS decomposition, and `B = 1,000` on both Llama & Gemma):**
   - **3-seed `B = 100` (all `cap = 3%`):** `KL + Online C^{-1}-LoRA` wins every metric on both `Llama-3.2-3B` (**93.0 ± 1.0% Acc / 87.3 ± 1.2% Para / 11.7 ± 7.5 Reg**) and `Gemma-2-2B` (**93.7 ± 1.2% Acc / 83.7 ± 3.2% Para / 8.7 ± 2.3 Reg**).
   - **Second benchmark (`ZsRE` `B = 100`) + general reasoning (`ARC-Easy`):** Standalone `Online C^{-1}-LoRA` gets **76% ZsRE 1st-token / 47% Full-Answer EM / 58% rephrase** (nearly **2×** KL-LoRA's `24%` Full-Answer EM and **+18 pts** over Static $C^{-1}$'s `29%`) and preserves **76.5% ARC-Easy** (base `79.5%`, vs. `57.5%` KL-LoRA and `34.5%` Standard LoRA). On CounterFact `B = 100`, 1st-token and Full-Answer EM were 100% identical.
   - **Path dependence, $\beta$-exponent sweep, and frozen vs. dynamic RLS probe (`B = 50`) + `B = 1,000` + `+SFT`:** Static $C^{-1}$ drives the bulk of the functional commutativity gain (**1.62×–3.92×** lower JS divergence across reversed/shuffled edit orders) while parameter-space divergence remains large (`Rel dW ~ 1.23–1.30`). Sweeping $P_\beta = (C + \lambda I)^{-\beta}$ across $\beta \in [0, 1]$ shows dense right-whitening ($\beta = 0.50$, distinct from VR-WhitenLoRA's sketched, variance-restored method) minimizes unrelated-prompt JS divergence (`0.0608`, `2.82×` below $\beta = 0$) while $\beta = 1.00$ maximizes edited-fact agreement (`88.0%`); a simplified float64 RLS mechanism probe is exact under frozen keys (`Rel dW < 1e-11`, `JS = 0.0000`) while dynamic keys inject `Rel dW = 0.309` (`0.312` in `bfloat16`) yet unrelated-prompt JS divergence remains low (`0.0000 → 0.0002`). Online Sherman–Morrison drives long-horizon and shared-template retention, avoids hard AlphaEdit's `B = 1,000` perplexity cliff (`19.25` vs `31.19` on Llama; `123.0` vs `1,875.3` on Gemma), and suffers **0.0% Edits Decay** under downstream WikiText-2 SFT (healing PPL to `13.83` / `17.67`).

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
│   ├── run_maintrack_b100_3seed.py          # 3-seed matched-cap B = 100 benchmark (Llama & Gemma + KL+C^-1 hybrid)
│   ├── run_maintrack_gemma_b1000_comm.py    # Gemma-2-2B 3-order commutativity + B = 1,000 & post-SFT Edits Decay
│   ├── run_maintrack_zsre_reasoning.py      # ZsRE B = 100 continual editing + ARC-Easy (200) reasoning preservation
│   ├── run_v1_essentials.py                 # Static vs. Online C^-1 ablation + Full-Answer greedy EM on CounterFact & ZsRE
│   ├── run_beta_and_rls_path.py             # Continuous beta-exponent sweep (0..1) + frozen vs. dynamic key RLS path-dependence test
│   └── make_figures.py                      # Generates 4 publication figures in figures/ from results/*.json
└── tests/
    └── test_core.py               # Synthetic math unit tests
```

---

## Citation

```bibtex
@misc{bacon2026functionalpath,
  author       = {Bacon, Ricky},
  title        = {Functional Path Dependence in Large Language Models: Geometrically Constrained Continual Knowledge Editing},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25071816},
  url          = {https://doi.org/10.5281/zenodo.25071816}
}
```
