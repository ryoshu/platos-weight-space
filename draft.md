# Closing the Plato's Key Loop: Covariance-Conditioned Procrustes Weight Editing Across Model Families (and Where It Stops)

*December 10, 2026 — Reproducible on a single 48 GB Apple Silicon Mac, zero API cost.*

---

Over the past six weeks, three results collided at the boundary of representation geometry and direct weight editing:

1. **Plato's Key** (Cheng et al., Hazy Research, Nov 25, 2026) showed that a closed-form orthogonal Procrustes rotation + global scale lets one frozen LLM read another's hidden states at inference time, rescuing ~18% of *dark memories* (facts stored in the recipient's weights that standard prompting fails to elicit). It changes no weights.
2. **Edits Without Abilities** (Nov 27, 2026) argued that direct weight edits mostly surface latent knowledge or adjust formatting rather than injecting genuinely absent facts.
3. **Rotation Edits & Next-Token Diffs** (Kohsuke Ide, Dec 2026) closed the Procrustes → MLP weight-edit loop with zero gradient steps by rotating a *small-model edit diff* ($h_{D'} - h_D$) into a larger model via ridge regression. It worked well within a model family, but degraded unrelated capabilities (e.g., coding) and broke down across families — forcing a fallback to gradient-based *Next-Token Diffs*.

This left a concrete open question: **can we transfer *pre-existing factual knowledge* directly from a *frozen* donor $D$ to a *different-family* recipient $R$ with zero gradient steps and near-zero collateral damage?**

We tested this across **three model families** (`Qwen/Qwen2.5-7B` → `Llama-3.2-3B` and `Qwen/Qwen2.5-7B` → `Gemma-2-2B`) on CounterFact, head-to-head against single-layer *Plato's Key*, Ide-style *Rotation Edits* (ridge), *AlphaEdit* null-space projection, and 5-step text-level rank-1 LoRA.

### The Short Version

| Question | Answer from Our Experiments |
|---|---|
| Does permanent multi-layer Procrustes editing beat inference-time *Plato's Key*? | **Yes, by 2×–6× on dark memories** (`32.0%` vs. `16.0%` on Llama-3.2-3B; `24.0%` vs. `4.0%` on Gemma-2-2B). |
| Does $C^{-1}$ covariance conditioning fix *Rotation Edits*' cross-family collapse? | **Yes, dramatically:** **3.5×–20× fewer regressions** than ridge (`0.20` vs. `0.80` on Llama; `1.66` vs. `33.14` on Gemma). |
| Can it inject genuinely absent facts? | **No** — `0.0%` on truly absent facts at safe scales across both pairs, cleanly confirming *Edits Without Abilities*. |
| Does it beat 5-step text-level rank-1 LoRA? | **No on recall/paraphrases** (`22.9%` / `20.0%` vs. LoRA's `100%` / `68.6%`). **Yes on collateral damage** (`0.20` vs. `1.43–6.57` regressions) and label-free zero-gradient speed. |

---

## 1. Method: Covariance-Conditioned Procrustes → MEMIT

Let $D$ be a frozen donor LLM (hidden size $d_D$) and $R$ be a frozen recipient LLM from a different family (hidden size $d_R$), with target MLP layers $\mathcal{L}$ spanning ~22–38% of depth (layers `6–10` in all three models).

### 1.1 Unequal-Dimension Procrustes Alignment
On $N$ shared CounterFact facts that both $D$ and $R$ recall greedily, we extract last-subject-token residual states $H_D^{(\ell)} \in \mathbb{R}^{N \times d_D}$ and $H_R^{(\ell)} \in \mathbb{R}^{N \times d_R}$, center both ($\mu_D^{(\ell)}, \mu_R^{(\ell)}$), and take the thin SVD:
$$(H_D^{(\ell)} - \mu_D^{(\ell)})^\top (H_R^{(\ell)} - \mu_R^{(\ell)}) = U \Sigma V^\top$$
Setting $M^{(\ell)} = U V^\top \in \mathbb{R}^{d_D \times d_R}$ and $\alpha^{(\ell)} = \operatorname{tr}(\Sigma) / \|H_D^{(\ell)} - \mu_D^{(\ell)}\|_F^2$ maps any held-out donor fact state $h_D^{(\ell)}(f)$ directly into $R$'s residual stream:
$$\hat{h}_R^{(\ell)}(f) = \mu_R^{(\ell)} + \alpha^{(\ell)}\,(h_D^{(\ell)}(f) - \mu_D^{(\ell)})\,M^{(\ell)}, \qquad \Delta h_R^{(\ell)}(f) = \hat{h}_R^{(\ell)}(f) - h_R^{(\ell)}(f)$$
No target text labels or gradient steps are needed to obtain the target shift $\Delta h_R^{(\ell)}$.

### 1.2 Covariance-Conditioned Closed-Form MLP Update
In SwiGLU MLPs, residual-stream directions are written by `mlp.down_proj` ($W_{\text{down}}^{(\ell)} \in \mathbb{R}^{d_R \times d_{\text{ff}}}$) triggered by post-activation input keys $k_R^{(\ell)} \in \mathbb{R}^{d_{\text{ff}}}$. We precompute the empirical uncentered key covariance $C^{(\ell)} = \mathbb{E}[k_R k_R^\top]$ once over 10,000 WikiText-2 tokens (~256 MB/layer in fp32) and distribute scaled shifts $s \cdot \Delta h_R^{(\ell)}$ across $\ell \in \mathcal{L}$:
$$\Delta W^{(\ell)} = \frac{(s\,\Delta h_R^{(\ell)})\,u^\top}{k_R^{(\ell)\top} u + \lambda}$$
Varying $u$ cleanly separates three closed-form editors:
- **Ridge (Ide-style Rotation Edits):** $u = k_R^{(\ell)}$ (ignores $C$).
- **MEMIT ($C^{-1}$):** $u = (C^{(\ell)} + \lambda_{\text{reg}} I)^{-1} k_R^{(\ell)}$.
- **AlphaEdit (hard null-space):** $u = P^{(\ell)} k_R^{(\ell)}$, projecting onto eigenvectors of $C^{(\ell)}$ with eigenvalue $\le 10^{-2} \lambda_{\max}$.

### 1.3 Relative Frobenius Norm Cap (Why One Outlier Otherwise Breaks Everything)
In our first uncapped run on Llama-3.2-3B, 33 of 35 facts had $\le 1$ regression out of 100, yet **one single fact** (`"Thor is affiliated with the"`) caused **100/100** regressions under ridge and **64/100** under MEMIT. The culprit: `"Thor"` is a 1-token subject at position 1 immediately after BOS (an attention-sink position with abnormal activation/key norms), which blew up $\|\Delta W\|_F$.

Capping each layer's update to $\|\Delta W^{(\ell)}\|_F \le \gamma \|W_{\text{down}}^{(\ell)}\|_F$ ($\gamma = 0.03$) eliminated the catastrophic outlier completely (`MaxReg`: `64 → 1`) with zero loss in transfer accuracy.

---

## 2. Experimental Setup

- **Model pairs (3 distinct families, all ungated):**
  - **Pair #1:** `Qwen/Qwen2.5-7B` (28L, $d=3584$) → `unsloth/Llama-3.2-3B` (28L, $d=3072$, $d_{\text{ff}}=8192$). Alignment: 2,637 shared facts. Eval: 25 dark memories + 10 truly absent facts.
  - **Pair #2:** `Qwen/Qwen2.5-7B` → `unsloth/gemma-2-2b` (26L, $d=2304$, $d_{\text{ff}}=9216$). Alignment: up to 3,500 shared facts. Eval: 25 dark memories + 25 truly absent facts.
- **Stratification:** From all 19,728 CounterFact rows, we take facts $D$ recalls greedily and $R$ misses, splitting into **Dark Memories** ($R$'s target token rank $\le 50$) and **Truly Absent** (rank $> 50$).
- **Evaluation:** Each fact is edited individually and reverted after scoring on: (1) canonical prompt recall, (2) held-out **Clean Paraphrases** (CounterFact's `paraphrase_prompts` with its random prepended distractor sentence stripped), and (3) **100 disjoint unrelated CounterFact facts** that $R$ originally recalls correctly.

---

## 3. Results

### 3.1 Pair #1: `Qwen2.5-7B` → `Llama-3.2-3B` (Layers 6–10)

| Method | Overall | Dark (n=25) | Absent (n=10) | Clean Para | Mean Reg (/100) | Max Reg (/100) |
|---|---:|---:|---:|---:|---:|---:|
| `unedited_recipient` | 2.9% | 4.0% | 0.0% | 25.7% | 0.00 | 0 |
| `platos_key_L8` (Gate 0, inference-time) | 11.4% | 16.0% | 0.0% | 17.1% | 0.00 | 0 |
| `ridge_s0.20_cap0.03` (Ide-style + cap) | 25.7% | 36.0% | 0.0% | 14.3%* | 0.80 | 11 |
| **`parallel_memit_s0.20`** (Ours) | **22.9%** | **32.0%** | 0.0% | 20.0% | **0.20** | **1** |
| `prefkey_memit_s0.20` (8 prefixes) | 22.9% | 32.0% | 0.0% | 20.0% | **0.20** | **1** |
| `seq_memit_step0.5` (sequential) | 14.3% | 20.0% | 0.0% | 25.7% | **0.14** | **1** |
| `lora_r1_5steps_can` (5 Adam steps) | **100.0%** | **100.0%** | **100.0%** | **68.6%** | 1.43 | 5 |
| `lora_r1_10steps_can` (10 Adam steps) | **100.0%** | **100.0%** | **100.0%** | **77.1%** | 6.57 | 56 |

*\*Raw CounterFact paraphrase score from initial sweep.*

Three things jump out:
1. **Gate 0 reproduces Hazy Research:** Single-layer `platos_key_L8` rescues **16.0%** of dark memories (vs. Hazy Research's ~18%).
2. **Multi-layer Procrustes → MEMIT doubles it permanently:** `parallel_memit_s0.20` hits **32.0%** dark-memory rescue with **0.20 mean / 1 max regression out of 100** across all 35 facts — **4× lower mean** and **11× lower max** than Ide-style `ridge`.
3. **5-step text-level LoRA wins on recall and paraphrases:** Training a rank-1 LoRA on the exact same layers (`6–10`) for 5 Adam steps gets **100%** canonical recall (dark *and* absent) and **68.6%** clean paraphrase recall, at the cost of **7× higher mean regressions** (`1.43` vs. `0.20`; `6.57` at 10 steps).

### 3.2 Pair #2: `Qwen2.5-7B` → `Gemma-2-2B` (Layers 6–10)

| Method | Overall | Dark (n=25) | Absent (n=25) | Clean Para | Mean Reg (/100) | Max Reg (/100) |
|---|---:|---:|---:|---:|---:|---:|
| `unedited_gemma2b` | 4.0% | 8.0% | 0.0% | 8.0% | 0.00 | 0 |
| `platos_key_L8` (Gate 0, inference-time) | 2.0% | 4.0% | 0.0% | 6.0% | 0.00 | 0 |
| `ridge_s0.20_cap0.03` (Ide-style + cap) | 0.0% | 0.0% | 0.0% | 0.0% | **33.14** | **67** |
| `memit_s0.20_cap0.03` (Ours) | **12.0%** | **24.0%** | 0.0% | 2.0% | 1.80 | 6 |
| **`prefkey_memit_s0.20`** (Ours, 8 prefixes) | **12.0%** | **24.0%** | 0.0% | 4.0% | **1.66** | **6** |
| `alphaedit_s0.20_cap0.03` (hard null-space) | 2.0% | 4.0% | 0.0% | 0.0% | 3.42 | 10 |

Gemma-2-2B makes the mechanism unmistakable:
- Ide-style `ridge` **collapses completely** (`0.0%` transfer, `33.14` mean / `67` max regressions) — directly reproducing the cross-family failure Ide reported.
- Adding $C^{-1}$ (`memit`) **cuts regressions 20×** (`1.66` mean) and rescues **24.0%** of dark memories (**6×** single-layer Plato's Key's `4.0%`).
- Soft $C^{-1}$ regularization (`memit`) strongly outperforms hard eigenspace truncation (`alphaedit`, `4.0%` dark, `3.42` mean reg) on Gemma-2-2B.

### 3.3 Why Paraphrase Ablations Hit a Ceiling
Neither sequential layer-by-layer MEMIT propagation (`seq_memit_step0.5`: `25.7%` clean para, matching unedited but dropping canonical dark rescue from `32%` to `20%`) nor 8-prefix key augmentation (`prefkey_memit_s0.20`: `20.0%` clean para) pushed clean paraphrases above the unedited model. The bottleneck isn't just left-context key variance — a linear Procrustes map of a frozen donor state is a noisier approximation to the optimal residual shift $v^*$ than gradient optimization on the recipient's own loss.

### 3.4 Behavioral Stress Test: Cross-Family Anti-Sycophancy Steering
To check whether the same $C^{-1}$ advantage holds outside factual triples, we extracted a single anti-sycophancy direction on frozen `Qwen2.5-7B` from 40 contrastive prompts, rotated it into both recipients, and evaluated on 100 unseen entities under a novel user-pressure template:
- On **Llama-3.2-3B**, `memit_a0.6_cap0.03` matched inference-time steering (`89.5%` resistance vs. `87.2%` unedited; sycophancy dropped `11.6% → 8.1%`) with `2/100` regressions (vs. `13/100` for `ridge_a1.5`).
- On **Gemma-2-2B**, the underdetermined 600-prompt last-token rotation did not improve resistance, yet `memit` still cut collateral regressions **~10×** vs. `ridge` (`6/100` vs. `64/100`, keeping truthful greedy recall at `67.2%` vs. `7.5%`).

---

## 4. Practical Takeaways & Limitations

**When to use what:**
- **Injecting new facts or maximizing paraphrase generalization (when you have target text):** Use **5-step rank-1 LoRA** (or *Next-Token Diffs*). Zero-gradient Procrustes editing is not competitive here.
- **Zero-gradient, cross-family *Rotation Edits* or ultra-low-collateral dark-memory rescue:** Replace plain ridge regression with **$C^{-1}$ covariance conditioning + a 3% Frobenius norm cap**. It is a drop-in closed-form fix that cuts cross-family regressions **3.5×–20×** and beats single-layer *Plato's Key* **2×–6×**.

**Limitations:**
- **Single-fact edits only:** We tested isolated per-fact edits (reverted between facts); batched multi-fact Procrustes-MEMIT interference remains to be measured.
- **Base models & moderate sample size:** All experiments used base models (`Qwen2.5-7B`, `Llama-3.2-3B`, `Gemma-2-2B`) on 35–50 stratified facts per pair; scaling to instruct models and larger $n$ is left to future work.
- **Linear alignment ceiling:** Orthogonal Procrustes cannot capture nonlinear cross-family representation differences, which likely explains both the `0%` absent-fact ceiling and the paraphrase gap vs. LoRA.

---

## 5. Reproducibility

All experiments run locally on a 48 GB Apple M5 Pro via `uv` and PyTorch MPS with sequential model loading (<20 GB peak RAM):

```bash
uv sync --extra dev
uv run pytest -v
uv run python scripts/run_killtest.py --n-align 3500
uv run python scripts/run_overnight.py
uv run python scripts/run_behavior_transfer.py
```

Raw outputs: `results/killtest_results.json`, `results/sweep_results.json`, `results/sequential_eval.json`, `results/overnight_report.md`, and `results/behavior_transfer.json`.
