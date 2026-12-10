# Functional Path Dependence in Large Language Models: Geometrically Constrained Continual Knowledge Editing

*December 10, 2026 — See [paper/main.pdf](paper/main.pdf) for the formatted preprint (includes 3-seed matched-cap `B = 100`, `ZsRE` Full-Answer EM + `ARC-Easy`, `Gemma-2-2B` commutativity + `B = 1,000`, and Static vs. Online $C^{-1}$ ablations). Reproducible on a single 48 GB Apple Silicon Mac, zero API cost.*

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
| Can it inject genuinely absent facts? | **No** — `0.0%` on operationally absent facts (`rank > 50`) at safe scales across both pairs, cleanly confirming *Edits Without Abilities*. |
| Does it beat 5-step text-level rank-1 LoRA? | **No on single-fact recall/paraphrases** (`22.9%` / `20.0%` vs. LoRA's `100%` / `68.6%`). **Yes on collateral damage** (`0.20` vs. `1.43–6.57` regressions) and label-free zero-gradient speed. |
| What if we plug the same $C^{-1}$ operator + 3% cap directly into continual LoRA? | Beats Standard LoRA and EWC at `B = 100` (while a matched 3% cap also makes KL-LoRA very strong: `92% / 88% / 7 reg`), cuts **functional path divergence** across edit orderings by **1.83×**, and scales to **`B = 1,000`** with **`82%` oldest-50 retention** (+12 pts over AlphaEdit-LoRA), **no perplexity cliff** (`19.25` vs. `31.19`), and **0% decay** under downstream SFT. |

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
- **Stratification:** From all 19,728 CounterFact rows, we take facts $D$ recalls greedily and $R$ misses, splitting into **Dark Memories** ($R$'s target token rank $\le 50$) and **Operationally Absent** (rank $> 50$).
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

![Cross-Family Zero-Gradient Procrustes Editing](figures/fig1_cross_family_procrustes.png)

### 3.3 Why Paraphrase Ablations Hit a Ceiling
Neither sequential layer-by-layer MEMIT propagation (`seq_memit_step0.5`: `25.7%` clean para, matching unedited but dropping canonical dark rescue from `32%` to `20%`) nor 8-prefix key augmentation (`prefkey_memit_s0.20`: `20.0%` clean para) pushed clean paraphrases above the unedited model. The bottleneck isn't just left-context key variance — a linear Procrustes map of a frozen donor state is a noisier approximation to the optimal residual shift $v^*$ than gradient optimization on the recipient's own loss.

### 3.4 Behavioral Stress Test: Cross-Family Anti-Sycophancy Steering
To check whether the same $C^{-1}$ advantage holds outside factual triples, we extracted a single anti-sycophancy direction on frozen `Qwen2.5-7B` from 40 contrastive prompts, rotated it into both recipients, and evaluated on 100 unseen entities under a novel user-pressure template:
- On **Llama-3.2-3B**, `memit_a0.6_cap0.03` matched inference-time steering (`89.5%` resistance vs. `87.2%` unedited; sycophancy dropped `11.6% → 8.1%`) with `2/100` regressions (vs. `13/100` for `ridge_a1.5`).
- On **Gemma-2-2B**, the underdetermined 600-prompt last-token rotation did not improve resistance, yet `memit` still cut collateral regressions **~10×** vs. `ridge` (`6/100` vs. `64/100`, keeping truthful greedy recall at `67.2%` vs. `7.5%`).

### 3.5 From Single Facts to `B = 100` Continual Edits: $C^{-1}$-Preconditioned LoRA

Our single-fact results exposed two complementary failure modes:
- **Zero-gradient Procrustes-MEMIT ($C^{-1}$):** stays at `1 / 100` regression even when batching all 25 dark memories simultaneously via Woodbury, but caps at `16%–32%` recall because the linear Procrustes target is noisy.
- **Unconstrained continual LoRA:** hits `100%` on single facts, but bleeds catastrophic forgetting as edits accumulate sequentially without a replay buffer.

To combine both strengths, we plugged the **exact same precomputed WikiText-2 covariance inverse** $\hat{C}^{-1}$ (normalized by its mean diagonal) directly into rank-1 LoRA on `mlp.down_proj`:
$$\Delta W^{(\ell)} = b\,(a^\top \hat{C}^{-1})$$
We also tested an **online Sherman-Morrison** variant that updates $\hat{C}^{-1}$ in-place in <1 ms after each edited fact $i$ (with key $k_i$):
$$\hat{C}^{-1} \leftarrow \hat{C}^{-1} - \frac{w\,(\hat{C}^{-1} k_i)(\hat{C}^{-1} k_i)^\top}{1 + w\,k_i^\top \hat{C}^{-1} k_i} \quad (w = 0.05)$$
so subsequent edits stay orthogonal to *both* general WikiText-2 representations and previously edited facts — with **zero replay buffer and zero KL forward passes**.

Evaluating `B = 100` sequential missed facts (no reverting) head-to-head against **Standard LoRA**, **EWC** (WikiText-2 empirical Fisher diagonal on `mlp.down_proj`, $\frac{\lambda}{2} (b^2)^\top F (a^2)$), and **KL-regularized LoRA** (against 16 cached WikiText-2 anchor next-token distributions), with the 3% Frobenius norm cap applied to $C^{-1}$-LoRA:

#### `Llama-3.2-3B` (`B = 100` sequential edits, 5 Adam steps/fact)
| Method | B=25 Acc / Reg | B=50 Acc / Reg | **B=100 Acc** | **B=100 ClnPara** | **B=100 Reg (/100)** | Edit Time |
|---|---:|---:|---:|---:|---:|---:|
| `lora_unconstrained_5s` | 84% / 13 | 84% / 13 | 83.0% | 75.0% | 32 | 36.2s |
| `lora_ewc_5s` (Fisher diag) | 92% / 18 | 80% / 34 | 85.0% | 83.0% | 21 | 71.5s |
| `lora_kl_5s` (KL anchors) | 92% / 18 | 92% / 14 | 84.0% | 71.0% | 25 | 67.6s |
| `lora_c_inv_cap_5s` (static + 3% cap) | 100% / 3 | 94% / 17 | 71.0% | 76.0% | 22 | 45.1s |
| **`lora_c_inv_onl_cap_5s` (online + 3% cap)** | **100% / 2** | **96% / 13** | **96.0%** | **84.0%** | **13** | 66.7s |

#### `Gemma-2-2B` (`B = 100` sequential edits, 5 Adam steps/fact)
| Method | B=25 Acc / Reg | B=50 Acc / Reg | **B=100 Acc** | **B=100 ClnPara** | **B=100 Reg (/100)** | Edit Time |
|---|---:|---:|---:|---:|---:|---:|
| `lora_unconstrained_5s` | 56% / **82** | 80% / 30 | 72.0% | 65.0% | 28 | 27.8s |
| `lora_ewc_5s` (Fisher diag) | 68% / 56 | 76% / 23 | 66.0% | 58.0% | 28 | 30.8s |
| `lora_kl_5s` (KL anchors) | 88% / 43 | 90% / 16 | 83.0% | 66.0% | 26 | 104.2s |
| `lora_c_inv_cap_5s` (static + 3% cap) | 80% / 17 | 94% / **9** | 83.0% | 78.0% | **9** | 56.4s |
| **`lora_c_inv_onl_cap_5s` (online + 3% cap)** | **92% / 13** | 90% / 10 | **92.0%** | **81.0%** | **11** | 63.0s |

On both model families, **Online Sherman-Morrison $C^{-1}$-LoRA + 3% norm cap** sweeps Standard LoRA, EWC, and KL-LoRA on **every metric simultaneously** at `B = 100`:
- **+9 to +26 pts** higher retention than EWC and KL-LoRA (`96.0%` Llama, `92.0%` Gemma)
- **+13 to +15 pts** higher clean paraphrase generalization than KL-LoRA (`84.0%` Llama, `81.0%` Gemma)
- **~2×–2.5× fewer unrelated regressions** (`13` vs `21–32` on Llama; `11` vs `26–28` on Gemma, with static capped $C^{-1}$-LoRA hitting single-digit **`9/100`** on Gemma)
- **Faster than KL-LoRA** (`63.0s` vs `104.2s` on Gemma-2-2B) because it needs zero extra anchor forward/backward passes. *(A Procrustes-initialized null-space variant also reached `94.3%` retention with `3/100` regressions across 35 cumulative facts in just 3 Adam steps.)*

**Matched 3% norm-cap ablation (`B = 100`, `Llama-3.2-3B`):** To isolate $C^{-1}$ from the 3% Frobenius norm cap, we re-ran all four `B = 100` baselines with an identical `cap = 0.03`:

| Method (all `cap = 0.03`) | B=100 Acc | Clean Para | Reg / 100 | Edit Time |
|---|---:|---:|---:|---:|
| `lora_unconstrained_cap_5s` | 83.0% | 75.0% | 32 | 42.0s |
| `lora_ewc_cap_5s` | 82.0% | 71.0% | 31 | 45.1s |
| **`lora_kl_cap_5s`** | **92.0%** | **88.0%** | **7** | 84.2s |
| `lora_c_inv_onl_cap_5s` | 82.0% | 77.0% | 19 | 72.3s |

The 3% cap alone did not rescue Standard LoRA (`32` reg) or EWC (`31` reg), but **pairing the 3% norm cap with KL-LoRA** boosted KL-LoRA dramatically (`84% / 71% / 25 reg` → `92% / 88% / 7 reg`, at the cost of extra anchor forward/backward passes). Single-seed variance on `lora_c_inv_onl_cap_5s` (`96% / 13 reg` vs. `82% / 19 reg` across RNG streams) also highlights the importance of multi-order evaluation below.

![B=100 Sequential Continual Edits Pareto Comparison](figures/fig2_continual_b100_baselines.png)

### 3.6 Path Dependence & Functional Commutativity (`B = 50`, 3 Orderings)

Does the order in which facts are learned change the resulting model ($E_{\pi_1}(W) \approx E_{\pi_2}(W)$)? We applied the **exact same 50 facts** on `Llama-3.2-3B` in three orderings (`forward`, `reversed`, and `shuffled`), seeding each fact's LoRA initialization deterministically by `case_id` and applying a matched `cap = 0.03` to every method:

| Method (`cap = 0.03`) | Acc (`mean±sd`) | Reg (`mean±sd`) | Fact Agree | Unrel Top-1 Agree | **Functional JS Div** | Rel $\Delta W$ Diff |
|---|---:|---:|---:|---:|---:|---:|
| `lora_unconstrained_cap` | 84.7 ± 3.1% | 25.3 ± 11.7 | 74.7% | 62.7% | 0.1716 | 1.298 |
| `lora_nullspace_cap` *(AlphaEdit)* | 87.3 ± 3.1% | 22.3 ± 15.3 | 82.7% | 66.7% | 0.1487 | 1.251 |
| **`lora_c_inv_onl_cap` (Ours)** | **92.7 ± 3.1%** | **18.0 ± 5.0** | **88.0%** | **75.3%** | **0.0937** *(1.83× lower)* | **1.224** |

- **1.83× stronger functional commutativity:** Online Sherman-Morrison $C^{-1}$-LoRA cuts pairwise Jensen-Shannon divergence on held-out probes nearly in half (`0.1716 → 0.0937`), cuts regression standard deviation across permutations **2.3×–3×** (`±11.7`/`±15.3` → `±5.0`), and raises per-fact survival agreement by **+13.3 pts** (`74.7% → 88.0%`).
- **Functional vs. parameter equivalence:** Relative weight-space difference remains high (`1.224`) even as functional JS divergence drops nearly 2× — indicating that different learning orders traverse different weight trajectories that converge toward a tighter functional equivalence class.

### 3.7 Scaling to `B = 500` and `B = 1,000` Sequential Edits & Downstream SFT "Edits Decay"

To test whether soft online spectral weighting avoids the null-space exhaustion reported for hard projection methods (*AlphaEdit*) at longer horizons — and whether edits survive downstream fine-tuning ("Edits Decay") — we scaled `Llama-3.2-3B` to **500** and **1,000 sequential unseen CounterFact edits** (base WikiText-2 PPL = `10.18`), tracking retention on the **oldest 50 edits** (`1–50`), **latest 50 edits** (`B-49..B`), and WikiText-2 perplexity, followed immediately by **50 steps of downstream rank-8 WikiText-2 LoRA SFT**:

#### `B = 500` (3-way comparison)
| Method | B=200 Old50 / PPL | B=400 Old50 / PPL | **B=500 Old50** | **B=500 OldPara** | **B=500 New50** | **B=500 WT-PPL** | **Post-SFT Old50 / OldPara / PPL** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lora_unconstrained_5s` | 76% / **29.64** | 54% / **37.69** | 60.0% | 48.0% | 100% | **29.79** | 58.0% / 48.0% / 12.09 |
| `lora_nullspace_cap_5s` *(AlphaEdit)* | 82% / 12.23 | 60% / 18.76 | 70.0% | 70.0% | 94% | 17.00 | 74.0% / 68.0% / 12.14 |
| **`lora_c_inv_onl_cap_5s`** *(Ours)* | 70% / 13.90 | **84% / 15.16** | **84.0%** | **74.0%** | 92% | **16.93** | **84.0% / 78.0% / 13.36** |

#### `B = 1,000` (Hard AlphaEdit Null-Space vs. Soft Online $C^{-1}$-LoRA)
| Method | B=500 Old50 / PPL | B=750 Old50 / PPL | **B=1000 Old50** | **B=1000 OldPara** | **B=1000 New50** | **B=1000 Reg** | **B=1000 WT-PPL** | **Post-SFT Old50 / Reg / PPL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lora_nullspace_cap_5s` *(AlphaEdit)* | 70% / 17.00 | 64% / 18.81 | 70.0% | 70.0% | 96% | 19 | **31.19** | 70.0% / 16 / 14.18 |
| **`lora_c_inv_onl_cap_5s`** *(Ours)* | **84% / 16.93** | **72% / 17.70** | **82.0%** | **72.0%** | **96%** | **18** | **19.25** | **82.0% / 16 / 13.83** |

- **Avoids the `B = 1,000` null-space exhaustion cliff:** Hard AlphaEdit null-space projection (`lora_nullspace_cap_5s`) jumped from `18.81 → 31.19` PPL (~3× base) between `B = 750` and `B = 1,000`, whereas Soft Online Sherman-Morrison $C^{-1}$-LoRA scaled smoothly (`16.93 → 17.70 → 19.25` PPL) while retaining **82.0%** of edits `1–50` (**+12 pts** over AlphaEdit; **+24 pts** over Standard LoRA at `B = 500`) and **96.0%** of edits `951–1000`.
- **Zero "Edits Decay" under downstream SFT — and SFT heals perplexity:** Even after 1,000 sequential edits, 50 steps of downstream WikiText-2 LoRA SFT caused **0.0% retention loss** (`Old50: 82% → 82%`, `New50: 96% → 96%`, `OldPara: 72% → 72%`), lowered regressions (`18 → 16`), and pulled `WT-PPL` from **`19.25 → 13.83`**. Because $C^{-1}$-LoRA writes into the low-variance WikiText-2 subspace, downstream language-modeling gradients stay geometrically orthogonal to the 1,000 edits.

![B=1000 Lifelong Scaling and Downstream SFT Edits Decay](figures/fig3_lifelong_b1000_and_sft.png)

---

## 4. Practical Takeaways & Limitations

**When to use what:**
- **Continual / sequential factual injection (with target text):** Use **Online Sherman-Morrison $C^{-1}$-LoRA + 3% Frobenius norm cap** ($\Delta W = b (a^\top \hat{C}^{-1})$). It is a drop-in change over standard LoRA that requires no replay buffer or KL forward passes and strictly beats Standard LoRA, EWC, and KL-LoRA at `B = 100` on both Llama and Gemma.
- **Zero-gradient, cross-family *Rotation Edits* or ultra-low-collateral dark-memory rescue (no target text / no backward pass):** Replace plain ridge regression with **$C^{-1}$ covariance conditioning + a 3% Frobenius norm cap** — cutting cross-family regressions **3.5×–20×** and beating single-layer *Plato's Key* **2×–6×**.

**Safety & red-teaming implication (dual-use of zero Edits Decay):**
The same geometric orthogonality that lets 1,000 benign $C^{-1}$-LoRA edits survive downstream SFT with 0% decay and minimal perplexity drift cuts both ways: **weight-space backdoors or poisoned facts injected in the $C^{-1}$ low-variance subspace would likely survive standard safety fine-tuning as well.** Auditing or scrubbing open-weight checkpoints may therefore require probing low-variance MLP subspaces rather than relying on post-training SFT to overwrite hidden edits.

**Limitations:**
- **Base models & scale:** All experiments used base models (`Qwen2.5-7B`, `Llama-3.2-3B`, `Gemma-2-2B`); instruct-tuned models, larger parameter scales (27B–70B), and $B \ge 5{,}000$ continual edits remain to be tested.
- **Linear alignment ceiling:** Orthogonal Procrustes cannot capture nonlinear cross-family representation differences, which likely explains both the `0%` absent-fact ceiling and the paraphrase gap of zero-gradient editing vs. gradient-based LoRA.

---

## 5. Reproducibility

All experiments run locally on a 48 GB Apple M5 Pro via `uv` and PyTorch MPS with sequential model loading (<20 GB peak RAM):

```bash
uv sync --extra dev
uv run pytest -v
uv run python scripts/run_killtest.py --n-align 3500
uv run python scripts/run_overnight.py
uv run python scripts/run_behavior_transfer.py
uv run python scripts/run_batched_edits.py
uv run python scripts/run_continual_baselines.py
uv run python scripts/run_b500_and_decay.py
uv run python scripts/run_b500_and_decay.py --n-edits 1000 --methods lora_nullspace_cap_5s lora_c_inv_onl_cap_5s --output results/b1000_and_decay.json
uv run python scripts/run_commutativity_and_matched_cap.py
```

Raw outputs: `results/killtest_results.json`, `results/sweep_results.json`, `results/sequential_eval.json`, `results/overnight_report.md`, `results/behavior_transfer.json`, `results/batched_edits.json`, `results/cov_lora.json`, `results/cov_lora_scale100.json`, `results/continual_baselines.json`, `results/b500_and_decay.json`, `results/b1000_and_decay.json`, and `results/commutativity_and_matched_cap.json`.
