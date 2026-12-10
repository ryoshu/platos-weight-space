# Next Steps: Wake–Sleep Continual Learning with Online $C^{-1}$-LoRA

Following our `B = 1,000` + downstream SFT results in [draft.md](draft.md) — where **Online Sherman-Morrison $C^{-1}$-LoRA + 3% Frobenius norm cap** retained **82%** of the earliest 50 edits after 950 subsequent edits and suffered **0.0% decay** under 50 steps of unlabeled WikiText-2 SFT (which simultaneously healed perplexity from `19.25 → 13.83`) — here is a concrete roadmap for pushing this into a practical continual-learning system.

---

## 1. Multi-Cycle "Wake–Sleep" Scaling (`B = 2,000–3,000`)

**Idea:** Alternate online streaming edits (**Wake**: Online Sherman-Morrison $C^{-1}$-LoRA, zero replay buffer) with periodic 50-step unlabeled general-text SFT passes (**Sleep**: every 500 edits, ~15s on Apple Silicon).

- **Hypothesis:** Because Wake edits live in the low-variance subspace of $C$ and Sleep gradients live in the high-variance subspace of $C$, periodic Sleep passes will repeatedly reset perplexity drift (`~19 → ~13`) and unrelated regressions without erasing Wake edits — extending the usable horizon well past `B = 2,000`.
- **Experiment:** Run `B = 2,000` sequential CounterFact edits on `Llama-3.2-3B` comparing:
  1. `online_c_inv` (no sleep)
  2. `online_c_inv + sleep_every_500` (50-step unlabeled WikiText-2 rank-8 LoRA every 500 edits)
  3. `online_c_inv + sleep_every_250`
- **Success gate:** At `B = 2,000`, Wake–Sleep keeps WikiText-2 PPL `< 15.0` (base `10.18`) and `Old50` retention `≥ 80%`, strictly beating no-sleep on fluency and regressions.

---

## 2. Belief Revision via Sherman-Morrison Downdating

**Problem:** Online Sherman-Morrison locks every edited key $k_i$ into $C^{-1}$ so later edits don't overwrite it. That's ideal for distinct facts, but breaks when edit #500 explicitly **supersedes** edit #10 on the same entity (e.g., `CEO: A → B → C`).

- **Hypothesis:** Maintaining a lightweight index of recent edit keys $\{k_i\}$ and applying a **Sherman-Morrison downdate** (negative weight $-w$) whenever a new edit's key has high cosine similarity with a prior key unlocks clean belief revision without losing unrelated edits.
- **Experiment:** Construct 50 multi-hop revision chains (`A → B → C`) interleaved among 500 background edits; compare standard online $C^{-1}$-LoRA vs. downdate-enabled $C^{-1}$-LoRA.
- **Success gate:** `≥ 90%` accuracy on latest revised beliefs (`C`), `< 5%` reversion to stale beliefs (`A`/`B`), and `≥ 80%` retention on non-conflicting background edits.

---

## 3. Beyond Mid-Layer MLPs: Continual Skills & Stackable *Next-Token Diffs*

**Problem:** So far we only applied $C^{-1}$-LoRA to `mlp.down_proj` in layers `6–10` on discrete factual triples. Real continual learning requires absorbing **procedural skills** (new APIs, coding conventions, reasoning fixes) that engage attention and full-depth circuits.

- **Hypothesis:** Precomputing input-activation covariance $C^{-1}$ across *all* linear projections (`q/k/v/o_proj`, `up/down_proj`) — or combining $C^{-1}$-LoRA with Kohsuke Ide's *Next-Token Diffs* — enables stacking multiple behavioral/skill patches sequentially without catastrophic cross-task forgetting.
- **Experiment:** Sequentially adapt `Llama-3.2-3B` across 4 distinct tasks (e.g., GSM8K/math formatting, Python coding style, anti-sycophancy, and 100 CounterFact updates) comparing Standard LoRA, EWC, KL-LoRA, and Full-Model $C^{-1}$-LoRA.
- **Success gate:** `< 2%` performance drop on Task 1 after sequentially training Tasks 2–4, with zero replay buffer.

---

## 4. Safety & Red-Teaming: Auditing the $C^{-1}$ Low-Variance Subspace

**Problem:** Zero Edits Decay is dual-use. If 1,000 benign $C^{-1}$-LoRA edits survive downstream SFT with 0% decay and minimal perplexity change, stealthy poisoned facts or backdoors injected via $C^{-1}$-LoRA may also survive standard safety fine-tuning.

- **Hypothesis:**
  1. *Attack:* A poisoned association or trigger injected via $C^{-1}$-LoRA survives standard safety/instruction SFT far better than an unconstrained LoRA backdoor.
  2. *Defense:* Because $C^{-1}$-LoRA concentrates weight energy in the **bottom eigenspace of $C$**, computing the spectral ratio $\|\Delta W P_{\text{low}}\|_F / \|\Delta W\|_F$ (or probing activation variance along bottom eigenvectors) reliably detects hidden edits.
- **Experiment:** Measure post-SFT survival of benign/benign-trigger $C^{-1}$-LoRA vs. unconstrained LoRA edits, and evaluate a spectral-energy detector on clean vs. edited checkpoints.

---

## 5. Clean Drop-In Package (`CovLoRALinear`)

Once #1 (Wake–Sleep) and #2 (Downdating) are validated, extract the ~60-line core into a minimal, zero-dependency PyTorch/HuggingFace utility:

- `precompute_covariance(model, tokenizer, dataset, layers)` → saves `C^{-1}` per layer
- `CovLoRALinear` wrapper supporting `mode="static" | "online"`, `norm_cap=0.03`, and `.downdate(k)`
- One-command CLI for running a Wake–Sleep continual fine-tuning loop on any causal LM.
