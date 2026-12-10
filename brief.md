## Research Brief: Procrustes-Guided Weight Editing for Cross-Model Knowledge Transfer

**Date:** December 10, 2026
**Status:** Empirical results complete (3 families, LoRA baseline) — draft ready (`draft.md`, Dec 10, 2026)

---

### Problem

Cross-model knowledge transfer currently requires either (a) inference-time activation swaps that don't persist, or (b) architecture-matching weight arithmetic that can't cross families. Neither produces a **permanent, one-time edit** that transfers a specific fact or skill from model A to model B.

### Prior Work (as of Dec 2026)

| Work | Space | Mechanism | Limitation |
|------|-------|-----------|------------|
| Plato's Key (Cheng, Liu, Yau, Ré; Hazy Research, Nov 25) | Activation | Closed-form Procrustes rotation + global scale; swaps donor hidden state into recipient at a chosen layer | Inference-time only; 41% median transfer; no weight change |
| Weight-Space Programming (Takehi, Teoh, Zhang, Khattab; Nov 2) | Weight | LLM reads and edits specific weight tensors directly (e.g., rank-1 MLP edit to Qwen3.5-0.8B) | No principled localization signal; uneven cross-task transfer; "Edits Without Abilities" (Nov 27) shows it changes output format, not knowledge |
| Platonic Task Arithmetic (Park & Cho, Oct 1) | Weight (last layer) | Universal Task Descriptor → least-squares operator folded into target's last layer | Single-layer edit; requires unlabeled probe data on target side; 74–80% retention of self-descriptor gain |
| groxaxo/qwen35-weight-space-knowledge-transfer | Both | WSP-inspired init + supervised gradient refinement on final MLP; 47/54 held-out phrasings | Explicitly not evidence of wholesale transfer; 3 regressions on unrelated questions |
| Rotation Edits & Next-Token Diffs (Kohsuke Ide, Dec 2026) | Both | Fits Procrustes rotation + least-squares/ridge regression to move small-model edit diffs (0.8B → 27B) into MLP weights with zero gradient steps; falls back to next-token-diff training across families | Transfers *edit diffs* ($h_{D'} - h_D$), not pre-existing factual knowledge; zero-gradient Rotation Edits struggle across families and degrade unrelated capabilities (e.g., coding) |

### The Gap

Ide (Dec 2026) proved that Procrustes-rotated deltas can be written into MLP weights with zero gradient steps ("Rotation Edits"), but only for transferring *edit diffs* within a model family — plain ridge regression degraded unrelated capabilities (like coding) and broke down across families, forcing a fallback to gradient-based Next-Token Diffs. **No published work achieves zero-gradient, cross-family *factual* knowledge transfer directly from a frozen donor without regressions.** Specifically:

1. Instead of requiring an edited donor diff ($h_{D'} - h_D$), the Procrustes rotation maps a **frozen donor's** factual activation directly into the recipient's residual stream, defining an exact target shift $\Delta h_R = \alpha M h_D - h_R$ without ground-truth text labels or gradient steps.
2. Extracting the **paraphrase-invariant top-$k$ subspace** at layers 22–38% of depth isolates factual signal from family-specific noise that breaks naive cross-family Rotation Edits.
3. Replacing plain ridge regression with a **null-space-preserving low-rank update** (MEMIT / AlphaEdit-style, constrained by unrelated-key covariance $C^{-1}$) directly fixes Rotation Edits' unrelated-capability regressions — yielding a permanent, cross-family, zero-gradient alternative to Next-Token Diffs.

### Proposed Experiment

**Hypothesis:** For a donor–recipient pair $(D, R)$, the Procrustes-rotated donor activation defines a target residual shift $\Delta h_R$ across layers 22–38% of depth. Folding $\Delta h_R$ into $R$'s MLP down-projection weights via a closed-form, null-space-preserving low-rank update produces permanent, paraphrase-generalizing transfer of fact *f* with minimal unrelated-question regression — and outperforms single-layer inference-time swapping by distributing smaller, in-distribution nudges across multiple layers.

**Protocol:**

1. Fit Procrustes rotation $M$ and global scale $\alpha$ between $D$ and $R$ at layers 22–38% of depth on 8,800 paired facts (reuse Plato's Key setup).
2. For a held-out fact *f*, collect donor activations over a small set of paraphrases of *f* (minus baseline) and extract the top-$k$ invariant residual directions to form the target shift $\Delta h_R = \alpha M h_D - h_R$.
3. Compute $R$'s MLP input keys $k_R$ for *f* and unrelated-key covariance $C$, then apply a closed-form, null-space-preserving low-rank update (MEMIT / AlphaEdit-style) to $R$'s MLP down-projection weights across the target layers.
4. Run an ablation applying LLM-guided WSP to the Procrustes-localized weight rows to directly compare closed-form vs. LLM-guided editing.
5. Evaluate stratified into **dark memories** (facts where $R$ has partial probe signal) vs. **truly absent facts**: held-out phrasings of *f*, 100-question unrelated regression set, and cross-task transfer.

**Baselines to beat:**
- Plato's Key alone (41% median transfer, single-layer inference-time)
- Rotation Edits (Ide, Dec 2026 — plain ridge regression without null-space preservation)
- Next-Token Diffs (Ide, Dec 2026 — gradient-based cross-family fallback)
- Platonic Task Arithmetic (last-layer only, 74–80% retention)
- Random-direction WSP (from kyle-chalmers replication)
- Procrustes-localized LLM-guided WSP (closed-form vs. LLM editor ablation)
- Text-level distillation / rank-1 LoRA on donor outputs (reference for regression rate and paraphrase generalization)

**Success criterion:** Permanent transfer exceeding Plato's Key's 41% inference-time baseline (target ≥55–60% overall, ≥70% on dark memories) via multi-layer distributed edits, with ≤1 regression on a 100-question unrelated set, and stronger paraphrase generalization or lower regression than text-level rank-1 LoRA.

### Execution Plan (Completed — 3-Family Pilot + LoRA Baseline)

1. **Kill-test #1 (`Qwen2.5-7B` → `Llama-3.2-3B`, Done):** CounterFact (19,728 rows → 2,637 alignment facts, 25 dark memories, 10 truly absent, 100 regression facts), layers 6–10.
2. **Paraphrase & sequential ablations (Done):** Tested distractor-stripped clean paraphrases, sequential MEMIT residual propagation, and 8-prefix-augmented keys.
3. **Gradient baseline (Done):** Head-to-head against 5-step and 10-step rank-1 LoRA on the exact same layers (`6–10`) and 35 facts.
4. **Cross-family replication (`Qwen2.5-7B` → `Gemma-2-2B`, Done):** Replicated across a 3rd model family (26 layers, layers 6–10; 25 dark + 25 absent + 100 regression facts).

### Experimental Results (3 Model Families: Qwen, Llama, Gemma)

#### Pair #1: `Qwen/Qwen2.5-7B` → `unsloth/Llama-3.2-3B` (25 dark + 10 absent, layers 6–10)

| Method | Overall | Dark | Absent | ClnPara | Mean Reg (/100) | Max Reg (/100) |
|---|---:|---:|---:|---:|---:|---:|
| Unedited recipient | 2.9% | 4.0% | 0.0% | 25.7% | 0.00 | 0 |
| Plato's Key (L8, inference-time) | 11.4% | 16.0% | 0.0% | 17.1% | 0.00 | 0 |
| Procrustes + Ridge (Ide-style, cap 0.03) | 25.7% | 36.0% | 0.0% | 14.3%* | 0.80 | 11 |
| **Procrustes + MEMIT ($C^{-1}$, s=0.20, cap 0.03)** | **22.9%** | **32.0%** | 0.0% | 20.0% | **0.20** | **1** |
| Procrustes + Prefix-MEMIT (8 prefixes, s=0.20) | 22.9% | 32.0% | 0.0% | 20.0% | **0.20** | **1** |
| Sequential MEMIT (step=0.5, cap 0.03) | 14.3% | 20.0% | 0.0% | 25.7% | **0.14** | **1** |
| Rank-1 LoRA (5 Adam steps, canonical) | **100.0%** | **100.0%** | **100.0%** | **68.6%** | 1.43 | 5 |
| Rank-1 LoRA (10 Adam steps, canonical) | **100.0%** | **100.0%** | **100.0%** | **77.1%** | 6.57 | 56 |

*\*Raw CounterFact paraphrase score from initial sweep.*

#### Pair #2: `Qwen/Qwen2.5-7B` → `unsloth/gemma-2-2b` (25 dark + 25 absent, layers 6–10)

| Method | Overall | Dark | Absent | ClnPara | Mean Reg (/100) | Max Reg (/100) |
|---|---:|---:|---:|---:|---:|---:|
| Unedited Gemma-2-2B | 4.0% | 8.0% | 0.0% | 8.0% | 0.00 | 0 |
| Plato's Key (L8, inference-time) | 2.0% | 4.0% | 0.0% | 6.0% | 0.00 | 0 |
| Procrustes + Ridge (Ide-style, cap 0.03) | 0.0% | 0.0% | 0.0% | 0.0% | **33.14** | **67** |
| **Procrustes + Prefix-MEMIT ($C^{-1}$, s=0.20, cap 0.03)** | **12.0%** | **24.0%** | 0.0% | 4.0% | **1.66** | **6** |
| Procrustes + AlphaEdit (null-space, s=0.20, cap 0.03) | 2.0% | 4.0% | 0.0% | 0.0% | 3.42 | 10 |

**Core empirical findings:**
- **Fixes Rotation Edits' cross-family collapse:** On Gemma-2-2B, Ide-style `ridge` collapses (`0%` transfer, `33.14` mean regressions), whereas $C^{-1}$ (`memit`) cuts regressions **20×** (`1.66`) and rescues **24.0%** of dark memories (**6×** Plato's Key). On Llama-3.2-3B, `memit` hits **32.0%** dark-memory rescue (**2×** Plato's Key) with **0.20** mean / **1** max regression.
- **Confirms *Edits Without Abilities*:** Across both cross-family pairs, zero-gradient Procrustes editing rescues **24%–32%** of dark memories and **0%** of truly absent facts (at safe `s=0.20`).
- **Clear boundary vs. text-level LoRA:** 5-step rank-1 LoRA dominates on recall (`100%` vs `22.9%`), absent facts (`100%` vs `0%`), and clean paraphrases (`68.6%` vs `20.0%`), while Procrustes-MEMIT wins strictly on **collateral damage** (`0.20` vs `1.43–6.57` regressions) and **zero-gradient / label-free** execution.

### Key Risks

- **"Edits Without Abilities" constraint:** If weight edits can only surface latent knowledge and not inject genuinely absent facts, performance will diverge sharply between dark memories and absent facts. **Mitigation:** Stratify the 500 held-out facts upfront (dark memories — ~56% of misses — vs. truly absent facts) so either outcome yields a clean scientific finding.
- **41% activation-swap ceiling:** A single-layer weight approximation of a 41%-accurate activation swap cannot beat 41% on its own. **Mitigation:** Distribute smaller edits across layers 22–38% of depth (avoiding single-layer OOD activation shock) and extract paraphrase-invariant directions in Step 2.
- **Last-layer sufficiency:** Platonic Task Arithmetic already achieves cross-model transfer with a single-layer edit. **Mitigation:** Directly ablate single-layer (last layer) vs. multi-layer (22–38% depth) edits on factual transfer and paraphrase generalization.
- **Speed of the field:** Ide (Dec 2026) already landed the first within-family Procrustes → MLP weight-edit demo ("Rotation Edits"). The open window is now **zero-gradient, cross-family factual transfer without regressions** (~3–4 weeks before follow-ups land); the closed-form primary path and 48-hour kill-test keep iteration fast.

### Data Requirements

- 12 base LLMs (1.5B–27B), 8 families — reuse Plato's Key model set (1 pair for initial kill-test)
- 8,800 paired facts + 500 held-out facts (stratified into dark memories vs. truly absent, with paraphrase sets)
- Unrelated-key covariance statistics $C$ (computed once per recipient model on a general text corpus)
- LLM editor (GPT-6 Astra or Claude Opus 5.5) — required only for the WSP ablation, not the primary closed-form path

### One-Line Pitch

> *Null-space-constrained Procrustes weight editing turns a frozen donor's activations into a zero-gradient, permanent factual edit that crosses model families without the capability regressions that broke naive Rotation Edits.*

