"""Self-contained overnight experiment suite:
  Stage 1: Prefix-augmented keys on Pair #1 (Qwen2.5-7B -> Llama-3.2-3B)
  Stage 2: Text-level rank-1 LoRA baseline on Pair #1 (5 & 10 Adam steps)
  Stage 3: Second cross-family pair (Qwen2.5-7B -> Gemma-2-2B)
  Stage 4: Auto-generated markdown report at results/overnight_report.md
"""

from __future__ import annotations

import gc
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from src.activations import (
    compute_or_load_key_covariance,
    extract_subject_activations,
    find_last_subject_token_idx,
    get_device,
    load_model_and_tokenizer,
)
from src.data import (
    FactExample,
    RecallStat,
    build_killtest_splits,
    first_target_token_id,
    load_counterfact,
    load_splits,
    save_splits,
    score_fact_recall,
)
from src.edit import (
    EditMode,
    apply_weight_deltas,
    compute_down_proj_delta,
    compute_multilayer_procrustes_deltas,
    prepare_covariance_op,
    revert_weight_deltas,
    strip_distractor_prefix,
)
from src.eval import eval_prompt_recall
from src.procrustes import ProcrustesMap, evaluate_platos_key_swap, fit_procrustes

NEUTRAL_PREFIXES = [
    "",
    "In fact, ",
    "Historically, ",
    "According to records, ",
    "It is known that ",
    "Notably, ",
    "In general, ",
    "Specifically, ",
]


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _heldout_paraphrases(fact: FactExample) -> tuple[list[str], list[str]]:
    raw = fact.paraphrase_prompts[1:] if len(fact.paraphrase_prompts) >= 2 else fact.paraphrase_prompts
    clean = [strip_distractor_prefix(p, fact.subject) for p in raw]
    return raw, clean


def _score_fact(model, tokenizer, fact: FactExample, raw_ps: list[str], clean_ps: list[str], reg_facts, device) -> dict:
    can_ok, can_rank, _ = eval_prompt_recall(model, tokenizer, fact.prompt, fact.target_true, device)
    raw_hits = sum(int(eval_prompt_recall(model, tokenizer, p, fact.target_true, device)[0]) for p in raw_ps)
    clean_hits = sum(int(eval_prompt_recall(model, tokenizer, p, fact.target_true, device)[0]) for p in clean_ps)
    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device=device, batch_size=32, desc="Reg")
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    return {
        "case_id": fact.case_id,
        "can": int(can_ok),
        "rank": can_rank,
        "raw_para": raw_hits / max(len(raw_ps), 1),
        "clean_para": clean_hits / max(len(clean_ps), 1),
        "regs": regs,
    }


def _summarize(rows: list[tuple[str, dict]]) -> dict:
    def agg(sub):
        n = max(len(sub), 1)
        return {
            "n": len(sub),
            "can": sum(r["can"] for r in sub) / n,
            "raw_para": sum(r["raw_para"] for r in sub) / n,
            "clean_para": sum(r["clean_para"] for r in sub) / n,
            "mean_reg": sum(r["regs"] for r in sub) / n,
            "max_reg": max((r["regs"] for r in sub), default=0),
        }

    return {
        "overall": agg([r for _, r in rows]),
        "dark": agg([r for b, r in rows if b == "dark"]),
        "absent": agg([r for b, r in rows if b == "absent"]),
    }


def _md_table(summaries: dict[str, dict]) -> str:
    lines = [
        "| Method | Overall | Dark | Absent | RawPara | ClnPara | MeanReg | MaxReg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        ov, dk, ab = s["overall"], s["dark"], s["absent"]
        lines.append(
            f"| `{name}` | {ov['can']*100:.1f}% | {dk['can']*100:.1f}% | "
            f"{ab['can']*100:.1f}% | {ov['raw_para']*100:.1f}% | "
            f"{ov['clean_para']*100:.1f}% | {ov['mean_reg']:.2f} | {ov['max_reg']} |"
        )
    return "\n".join(lines)


def _extract_prefix_avg_keys_and_resids(
    model,
    tokenizer,
    facts: list[FactExample],
    layers: list[int],
    device: torch.device,
    prefixes: list[str],
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """For each fact, average recipient (h_R, k_R) at last subject token across neutral prefixes."""
    all_prompts: list[str] = []
    all_subjects: list[str] = []
    for f in facts:
        for pref in prefixes:
            all_prompts.append(f"{pref}{f.prompt}")
            all_subjects.append(f.subject)

    resids_flat, keys_flat = extract_subject_activations(
        model,
        tokenizer,
        all_prompts,
        all_subjects,
        layers,
        device,
        extract_mlp_keys=True,
        desc="Prefix-augmented recipient keys",
    )
    n_facts = len(facts)
    n_pref = len(prefixes)
    avg_resids = {l: resids_flat[l].reshape(n_facts, n_pref, -1).mean(dim=1) for l in layers}
    avg_keys = {l: keys_flat[l].reshape(n_facts, n_pref, -1).mean(dim=1) for l in layers}
    return avg_resids, avg_keys


# =============================================================================
# Stage 1: Prefix-Augmented Keys on Pair #1 (Qwen2.5-7B -> Llama-3.2-3B)
# =============================================================================
def run_stage1_prefix_memit(device: torch.device) -> dict:
    print("\n================ STAGE 1: Prefix-Augmented Keys (Pair #1) ================", flush=True)
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]

    splits = load_splits(cache_dir / "splits.json")
    donor_data = torch.load(cache_dir / "donor_acts.pt", map_location="cpu", weights_only=True)
    recip_data = torch.load(cache_dir / "recipient_acts.pt", map_location="cpu", weights_only=True)
    pmaps = {l: ProcrustesMap.load(cache_dir / f"procrustes_layer_{l}.pt") for l in layers}
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}

    recip_model, recip_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)

    eval_facts = [("dark", f) for f in splits.dark_memories] + [("absent", f) for f in splits.truly_absent]
    facts_only = [f for _, f in eval_facts]
    eval_slices: list[tuple[int, list[str], list[str]]] = []
    idx = 0
    for _, fact in eval_facts:
        n_fit = 2 if len(fact.paraphrase_prompts) >= 2 else 1
        raw_ps, clean_ps = _heldout_paraphrases(fact)
        eval_slices.append((idx, raw_ps, clean_ps))
        idx += n_fit

    pref_resids, pref_keys = _extract_prefix_avg_keys_and_resids(
        recip_model, recip_tok, facts_only, layers, device, NEUTRAL_PREFIXES
    )

    cov_ops: dict[EditMode, dict] = {}
    for mode in ("memit", "alphaedit"):
        m: EditMode = mode  # type: ignore[assignment]
        cov_ops[m] = {
            l: prepare_covariance_op(
                covs[l], layer=l, mode=m, ridge_lambda=1e-1, nullspace_ratio=1e-2, cache_dir=cache_dir / "cov_ops"
            )
            for l in layers
        }

    configs: list[tuple[str, EditMode, float, float, bool]] = [
        # (name, mode, scale, cap, use_prefix_resid_too)
        ("prefkey_memit_s0.20", "memit", 0.20, 0.03, False),
        ("prefkey_memit_s0.30", "memit", 0.30, 0.03, False),
        ("prefkey_memit_s0.40", "memit", 0.40, 0.04, False),
        ("prefboth_memit_s0.20", "memit", 0.20, 0.03, True),
        ("prefboth_memit_s0.30", "memit", 0.30, 0.03, True),
        ("prefkey_alpha_s0.20", "alphaedit", 0.20, 0.03, False),
        ("prefkey_alpha_s0.30", "alphaedit", 0.30, 0.03, False),
    ]

    summaries: dict[str, dict] = {}
    for name, mode, scale, cap, use_pref_resid in configs:
        rows = []
        for f_i, ((bucket, fact), (s_idx, raw_ps, clean_ps)) in enumerate(zip(eval_facts, eval_slices)):
            deltas: dict[int, torch.Tensor] = {}
            for l in layers:
                target_h = pmaps[l].transform(donor_data["eval"][l][s_idx].unsqueeze(0)).squeeze(0)
                base_h = pref_resids[l][f_i] if use_pref_resid else recip_data["eval"][l][s_idx]
                delta_h = target_h - base_h.float()
                deltas[l] = compute_down_proj_delta(
                    delta_v=scale * delta_h,
                    k_r=pref_keys[l][f_i],
                    op=cov_ops[mode][l],
                    ridge_lambda=1e-1,
                )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=cap)
            try:
                rows.append((bucket, _score_fact(recip_model, recip_tok, fact, raw_ps, clean_ps, splits.regression, device)))
            finally:
                revert_weight_deltas(recip_model, applied)
        summaries[name] = _summarize(rows)
        print(f"Done {name}: {summaries[name]['overall']}", flush=True)

    del recip_model, recip_tok
    _free()
    Path("results/stage1_prefix_memit.json").write_text(json.dumps(summaries, indent=2))
    return summaries


# =============================================================================
# Stage 2: Text-Level Rank-1 LoRA Baseline on Pair #1 (Llama-3.2-3B)
# =============================================================================
def _run_rank1_lora_for_fact(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    steps: int = 8,
    lr: float = 5e-3,
    use_prefixes: bool = False,
) -> dict[int, torch.Tensor]:
    """Train a tiny rank-1 LoRA (A, B) on `mlp.down_proj` across `layers` for `steps` Adam steps.

    Returns exact delta_W per layer so weights can be cleanly reverted.
    """
    tid = first_target_token_id(tokenizer, fact.target_true)
    prompts = [f"{p}{fact.prompt}" for p in NEUTRAL_PREFIXES[:4]] if use_prefixes else [fact.prompt]

    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l] = a
        lora_b[l] = b

        def make_hook(pa, pb):
            def hook(_mod, inp, out):
                x = inp[0].float()
                delta = (x @ pa.T) @ pb.T
                return out + delta.to(out.dtype)

            return hook

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)

    try:
        for step in range(steps):
            opt.zero_grad()
            prompt = prompts[step % len(prompts)]
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            deltas[l] = (lora_b[l].detach() @ lora_a[l].detach()).cpu()
    return deltas


def run_stage2_lora_baseline(device: torch.device) -> dict:
    print("\n================ STAGE 2: Rank-1 LoRA Baseline (Pair #1) ================", flush=True)
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]
    splits = load_splits(cache_dir / "splits.json")
    eval_facts = [("dark", f) for f in splits.dark_memories] + [("absent", f) for f in splits.truly_absent]

    recip_model, recip_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in recip_model.parameters():
        p.requires_grad_(False)

    lora_configs = [
        ("lora_r1_5steps_can", 5, 5e-3, False),
        ("lora_r1_10steps_can", 10, 5e-3, False),
        ("lora_r1_10steps_pref", 10, 5e-3, True),
    ]

    summaries: dict[str, dict] = {}
    for name, steps, lr, use_pref in lora_configs:
        rows = []
        for bucket, fact in eval_facts:
            raw_ps, clean_ps = _heldout_paraphrases(fact)
            deltas = _run_rank1_lora_for_fact(
                recip_model, recip_tok, fact, layers, device, steps=steps, lr=lr, use_prefixes=use_pref
            )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=None)
            try:
                rows.append((bucket, _score_fact(recip_model, recip_tok, fact, raw_ps, clean_ps, splits.regression, device)))
            finally:
                revert_weight_deltas(recip_model, applied)
        summaries[name] = _summarize(rows)
        print(f"Done {name}: {summaries[name]['overall']}", flush=True)

    del recip_model, recip_tok
    _free()
    Path("results/stage2_lora_baseline.json").write_text(json.dumps(summaries, indent=2))
    return summaries


# =============================================================================
# Stage 3: Second Cross-Family Pair (Qwen2.5-7B -> unsloth/gemma-2-2b)
# =============================================================================
def run_stage3_pair2_gemma(device: torch.device) -> dict:
    print("\n================ STAGE 3: Pair #2 (Qwen2.5-7B -> Gemma-2-2B) ================", flush=True)
    donor_name = "Qwen/Qwen2.5-7B"
    recip_name = "unsloth/gemma-2-2b"
    layers = [6, 7, 8, 9, 10]  # 23%-38% of Gemma-2-2B's 26 layers
    cache_dir = Path("cache/qwen7b_gemma2b")
    cache_dir.mkdir(parents=True, exist_ok=True)

    splits_path = cache_dir / "splits.json"
    if splits_path.exists():
        splits = load_splits(splits_path)
    else:
        facts = load_counterfact(max_examples=None)
        # Reuse Qwen2.5-7B donor recall from Pair #1!
        donor_recall_p1 = Path("cache/qwen7b_llama3b/donor_recall.json")
        raw_d = json.loads(donor_recall_p1.read_text())
        donor_stats = {int(k): RecallStat(**v) for k, v in raw_d.items()}

        recip_recall_path = cache_dir / "recipient_recall.json"
        if recip_recall_path.exists():
            raw_r = json.loads(recip_recall_path.read_text())
            recip_stats = {int(k): RecallStat(**v) for k, v in raw_r.items()}
        else:
            r_model, r_tok = load_model_and_tokenizer(recip_name, device)
            recip_stats = score_fact_recall(r_model, r_tok, facts, device, batch_size=16, desc="Gemma-2-2B recall")
            recip_recall_path.write_text(json.dumps({str(k): asdict(v) for k, v in recip_stats.items()}))
            del r_model, r_tok
            _free()

        splits = build_killtest_splits(
            facts=facts,
            donor_stats=donor_stats,
            recipient_stats=recip_stats,
            n_align=3500,
            n_dark=25,
            n_absent=25,
            n_regression=100,
        )
        save_splits(splits, splits_path)

    eval_facts = [("dark", f) for f in splits.dark_memories] + [("absent", f) for f in splits.truly_absent]
    facts_only = [f for _, f in eval_facts]
    print(
        f"Pair #2 splits: align={len(splits.alignment)}, dark={len(splits.dark_memories)}, "
        f"absent={len(splits.truly_absent)}, regression={len(splits.regression)}",
        flush=True,
    )

    # Extract & cache donor activations
    donor_cache = cache_dir / "donor_acts.pt"
    if donor_cache.exists():
        donor_data = torch.load(donor_cache, map_location="cpu", weights_only=True)
    else:
        d_model, d_tok = load_model_and_tokenizer(donor_name, device)
        d_align, _ = extract_subject_activations(
            d_model, d_tok, [f.prompt for f in splits.alignment], [f.subject for f in splits.alignment], layers, device, desc="Donor align (Pair 2)"
        )
        d_eval, _ = extract_subject_activations(
            d_model, d_tok, [f.prompt for f in facts_only], [f.subject for f in facts_only], layers, device, desc="Donor eval (Pair 2)"
        )
        donor_data = {"align": d_align, "eval": d_eval}
        torch.save(donor_data, donor_cache)
        del d_model, d_tok
        _free()

    # Load Gemma-2-2B recipient
    recip_model, recip_tok = load_model_and_tokenizer(recip_name, device)

    recip_cache = cache_dir / "recipient_acts.pt"
    if recip_cache.exists():
        recip_data = torch.load(recip_cache, map_location="cpu", weights_only=True)
    else:
        r_align, _ = extract_subject_activations(
            recip_model, recip_tok, [f.prompt for f in splits.alignment], [f.subject for f in splits.alignment], layers, device, desc="Gemma align"
        )
        r_eval, r_eval_keys = extract_subject_activations(
            recip_model, recip_tok, [f.prompt for f in facts_only], [f.subject for f in facts_only], layers, device, extract_mlp_keys=True, desc="Gemma eval"
        )
        recip_data = {"align": r_align, "eval": r_eval, "eval_keys": r_eval_keys}
        torch.save(recip_data, recip_cache)

    pref_resids, pref_keys = _extract_prefix_avg_keys_and_resids(
        recip_model, recip_tok, facts_only, layers, device, NEUTRAL_PREFIXES
    )

    pmaps: dict[int, ProcrustesMap] = {}
    for l in layers:
        pmaps[l] = fit_procrustes(donor_data["align"][l], recip_data["align"][l], layer=l)
        pmaps[l].save(cache_dir / f"procrustes_layer_{l}.pt")
        print(f"Gemma Layer {l}: Procrustes scale={pmaps[l].scale:.4f}", flush=True)

    covs = compute_or_load_key_covariance(
        recip_model, recip_tok, layers, device, cache_dir=cache_dir / "cov", n_tokens=10_000
    )

    cov_ops: dict[EditMode, dict] = {
        "ridge": {l: prepare_covariance_op(None, layer=l, mode="ridge") for l in layers},
        "memit": {
            l: prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops")
            for l in layers
        },
        "alphaedit": {
            l: prepare_covariance_op(covs[l], layer=l, mode="alphaedit", nullspace_ratio=1e-2, cache_dir=cache_dir / "cov_ops")
            for l in layers
        },
    }

    summaries: dict[str, dict] = {}

    # Unedited
    rows = []
    for bucket, fact in eval_facts:
        raw_ps, clean_ps = _heldout_paraphrases(fact)
        can_ok, can_rank, _ = eval_prompt_recall(recip_model, recip_tok, fact.prompt, fact.target_true, device)
        raw_hits = sum(int(eval_prompt_recall(recip_model, recip_tok, p, fact.target_true, device)[0]) for p in raw_ps)
        clean_hits = sum(int(eval_prompt_recall(recip_model, recip_tok, p, fact.target_true, device)[0]) for p in clean_ps)
        rows.append((bucket, {"can": int(can_ok), "raw_para": raw_hits / max(len(raw_ps), 1), "clean_para": clean_hits / max(len(clean_ps), 1), "regs": 0}))
    summaries["unedited_gemma2b"] = _summarize(rows)

    # Gate 0: Plato's Key L8
    rows = []
    pmap8 = pmaps[8]
    for f_i, (bucket, fact) in enumerate(eval_facts):
        raw_ps, clean_ps = _heldout_paraphrases(fact)
        d_vec = donor_data["eval"][8][f_i]
        can = evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device)
        raw_hits = sum(int(evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device, prompt=p).recalled) for p in raw_ps)
        clean_hits = sum(int(evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device, prompt=p).recalled) for p in clean_ps)
        rows.append((bucket, {"can": int(can.recalled), "raw_para": raw_hits / max(len(raw_ps), 1), "clean_para": clean_hits / max(len(clean_ps), 1), "regs": 0}))
    summaries["platos_key_L8"] = _summarize(rows)

    # Weight editors: ridge, memit, alphaedit, prefkey_memit
    editor_specs: list[tuple[str, EditMode, float, float, bool]] = [
        ("ridge_s0.20_cap0.03", "ridge", 0.20, 0.03, False),
        ("memit_s0.20_cap0.03", "memit", 0.20, 0.03, False),
        ("prefkey_memit_s0.20", "memit", 0.20, 0.03, True),
        ("alphaedit_s0.20_cap0.03", "alphaedit", 0.20, 0.03, False),
    ]
    for name, mode, scale, cap, use_pref_k in editor_specs:
        rows = []
        for f_i, (bucket, fact) in enumerate(eval_facts):
            raw_ps, clean_ps = _heldout_paraphrases(fact)
            deltas = {}
            for l in layers:
                target_h = pmaps[l].transform(donor_data["eval"][l][f_i].unsqueeze(0)).squeeze(0)
                delta_h = target_h - recip_data["eval"][l][f_i].float()
                k_vec = pref_keys[l][f_i] if use_pref_k else recip_data["eval_keys"][l][f_i]
                deltas[l] = compute_down_proj_delta(
                    delta_v=scale * delta_h,
                    k_r=k_vec,
                    op=cov_ops[mode][l],
                    ridge_lambda=1e-1,
                )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=cap)
            try:
                rows.append((bucket, _score_fact(recip_model, recip_tok, fact, raw_ps, clean_ps, splits.regression, device)))
            finally:
                revert_weight_deltas(recip_model, applied)
        summaries[name] = _summarize(rows)
        print(f"Pair #2 Done {name}: {summaries[name]['overall']}", flush=True)

    del recip_model, recip_tok
    _free()
    Path("results/stage3_pair2_gemma.json").write_text(json.dumps(summaries, indent=2))
    return summaries


def main() -> None:
    t0 = time.time()
    device = get_device()
    Path("results").mkdir(exist_ok=True)
    report_sections = [
        "# Overnight Experiment Report",
        f"- **Device:** `{device}`",
        "",
    ]

    for title, fn in [
        ("Stage 1: Prefix-Augmented Keys (Pair #1: `Qwen2.5-7B` → `Llama-3.2-3B`)", run_stage1_prefix_memit),
        ("Stage 2: Text-Level Rank-1 LoRA Baseline (Pair #1: `Llama-3.2-3B`)", run_stage2_lora_baseline),
        ("Stage 3: Second Cross-Family Pair (`Qwen2.5-7B` → `Gemma-2-2B`)", run_stage3_pair2_gemma),
    ]:
        st = time.time()
        try:
            res = fn(device)
            elapsed = (time.time() - st) / 60.0
            report_sections.append(f"## {title} ({elapsed:.1f} min)\n")
            report_sections.append(_md_table(res))
            report_sections.append("")
        except Exception as exc:
            report_sections.append(f"## {title} — FAILED\n")
            report_sections.append(f"```\n{traceback.format_exc()}\n```\n")
            print(f"ERROR in {title}: {exc}", flush=True)

        # Write report incrementally after every stage so partial results are always saved.
        Path("results/overnight_report.md").write_text("\n".join(report_sections))

    total_min = (time.time() - t0) / 60.0
    report_sections.append(f"---\n*Total elapsed time: {total_min:.1f} min*\n")
    Path("results/overnight_report.md").write_text("\n".join(report_sections))
    print(f"\nOvernight suite complete in {total_min:.1f} min! Report: results/overnight_report.md", flush=True)


if __name__ == "__main__":
    main()
