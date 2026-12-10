"""Evaluate sequential MEMIT residual propagation and clean (distractor-stripped) paraphrases."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.activations import get_device, load_model_and_tokenizer
from src.data import FactExample, load_splits, score_fact_recall
from src.edit import (
    EditMode,
    apply_sequential_procrustes_edit,
    apply_weight_deltas,
    compute_multilayer_procrustes_deltas,
    prepare_covariance_op,
    revert_weight_deltas,
    strip_distractor_prefix,
)
from src.eval import eval_prompt_recall
from src.procrustes import ProcrustesMap, evaluate_platos_key_swap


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

    all_r = [r for _, r in rows]
    dark_r = [r for b, r in rows if b == "dark"]
    abs_r = [r for b, r in rows if b == "absent"]
    return {"overall": agg(all_r), "dark": agg(dark_r), "absent": agg(abs_r)}


def main() -> None:
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]
    device = get_device()

    splits = load_splits(cache_dir / "splits.json")
    donor_data = torch.load(cache_dir / "donor_acts.pt", map_location="cpu", weights_only=True)
    recip_data = torch.load(cache_dir / "recipient_acts.pt", map_location="cpu", weights_only=True)
    pmaps = {l: ProcrustesMap.load(cache_dir / f"procrustes_layer_{l}.pt") for l in layers}
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}

    recip_model, recip_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)

    eval_facts = [("dark", f) for f in splits.dark_memories] + [("absent", f) for f in splits.truly_absent]
    eval_slices: list[tuple[int, list[str], list[str]]] = []
    idx = 0
    for _, fact in eval_facts:
        n_fit = 2 if len(fact.paraphrase_prompts) >= 2 else 1
        raw_ps, clean_ps = _heldout_paraphrases(fact)
        eval_slices.append((idx, raw_ps, clean_ps))
        idx += n_fit

    cov_ops: dict[EditMode, dict] = {}
    for mode in ("memit", "alphaedit"):
        m: EditMode = mode  # type: ignore[assignment]
        cov_ops[m] = {
            l: prepare_covariance_op(
                covs[l],
                layer=l,
                mode=m,
                ridge_lambda=1e-1,
                nullspace_ratio=1e-2,
                cache_dir=cache_dir / "cov_ops",
            )
            for l in layers
        }

    summaries: dict[str, dict] = {}
    print(
        f"\n{'Method':<24} | {'Overall':>7} | {'Dark':>7} | {'Absent':>7} | "
        f"{'RawPara':>7} | {'ClnPara':>7} | {'MeanReg':>7} | {'MaxReg':>6}"
    )
    print("-" * 96)

    def log_row(name: str, s: dict) -> None:
        ov, dk, ab = s["overall"], s["dark"], s["absent"]
        print(
            f"{name:<24} | {ov['can']*100:>6.1f}% | {dk['can']*100:>6.1f}% | "
            f"{ab['can']*100:>6.1f}% | {ov['raw_para']*100:>6.1f}% | "
            f"{ov['clean_para']*100:>6.1f}% | {ov['mean_reg']:>7.2f} | {ov['max_reg']:>6d}",
            flush=True,
        )

    # 1. Unedited recipient
    rows = []
    for (bucket, fact), (_, raw_ps, clean_ps) in zip(eval_facts, eval_slices):
        can_ok, can_rank, _ = eval_prompt_recall(recip_model, recip_tok, fact.prompt, fact.target_true, device)
        raw_hits = sum(int(eval_prompt_recall(recip_model, recip_tok, p, fact.target_true, device)[0]) for p in raw_ps)
        clean_hits = sum(int(eval_prompt_recall(recip_model, recip_tok, p, fact.target_true, device)[0]) for p in clean_ps)
        rows.append((bucket, {"can": int(can_ok), "raw_para": raw_hits / max(len(raw_ps), 1), "clean_para": clean_hits / max(len(clean_ps), 1), "regs": 0}))
    summaries["unedited_recipient"] = _summarize(rows)
    log_row("unedited_recipient", summaries["unedited_recipient"])

    # 2. Plato's Key L8
    rows = []
    pmap8 = pmaps[8]
    for (bucket, fact), (s_idx, raw_ps, clean_ps) in zip(eval_facts, eval_slices):
        d_vec = donor_data["eval"][8][s_idx]
        can = evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device)
        raw_hits = sum(int(evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device, prompt=p).recalled) for p in raw_ps)
        clean_hits = sum(int(evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, pmap8, device, prompt=p).recalled) for p in clean_ps)
        rows.append((bucket, {"can": int(can.recalled), "raw_para": raw_hits / max(len(raw_ps), 1), "clean_para": clean_hits / max(len(clean_ps), 1), "regs": 0}))
    summaries["platos_key_L8"] = _summarize(rows)
    log_row("platos_key_L8", summaries["platos_key_L8"])

    # 3. Parallel MEMIT baseline (s=0.20, cap=0.03)
    rows = []
    for (bucket, fact), (s_idx, raw_ps, clean_ps) in zip(eval_facts, eval_slices):
        deltas = compute_multilayer_procrustes_deltas(
            donor_states_by_layer={l: donor_data["eval"][l][s_idx : s_idx + 1] for l in layers},
            recipient_states_by_layer={l: recip_data["eval"][l][s_idx : s_idx + 1] for l in layers},
            recipient_keys_by_layer={l: recip_data["eval_keys"][l][s_idx : s_idx + 1] for l in layers},
            pmaps=pmaps,
            cov_ops=cov_ops["memit"],
            top_k=1,
            layer_weight_scale=0.20,
            ridge_lambda=1e-1,
        )
        applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=0.03)
        try:
            rows.append((bucket, _score_fact(recip_model, recip_tok, fact, raw_ps, clean_ps, splits.regression, device)))
        finally:
            revert_weight_deltas(recip_model, applied)
    summaries["parallel_memit_s0.2"] = _summarize(rows)
    log_row("parallel_memit_s0.2", summaries["parallel_memit_s0.2"])

    # 4. Sequential MEMIT & AlphaEdit
    seq_configs: list[tuple[str, EditMode, float, float]] = [
        ("seq_memit_step0.5", "memit", 0.5, 0.03),
        ("seq_memit_step0.7", "memit", 0.7, 0.03),
        ("seq_memit_step1.0", "memit", 1.0, 0.03),
        ("seq_alpha_step0.7", "alphaedit", 0.7, 0.03),
        ("seq_alpha_step1.0", "alphaedit", 1.0, 0.03),
    ]
    for name, mode, step_scale, cap in seq_configs:
        rows = []
        for (bucket, fact), (s_idx, raw_ps, clean_ps) in zip(eval_facts, eval_slices):
            applied = apply_sequential_procrustes_edit(
                recip_model,
                recip_tok,
                prompt=fact.prompt,
                subject=fact.subject,
                donor_states_by_layer={l: donor_data["eval"][l][s_idx] for l in layers},
                pmaps=pmaps,
                cov_ops=cov_ops[mode],
                device=device,
                step_scale=step_scale,
                ridge_lambda=1e-1,
                max_norm_ratio=cap,
            )
            try:
                rows.append((bucket, _score_fact(recip_model, recip_tok, fact, raw_ps, clean_ps, splits.regression, device)))
            finally:
                revert_weight_deltas(recip_model, applied)
        summaries[name] = _summarize(rows)
        log_row(name, summaries[name])

    out_path = Path("results/sequential_eval.json")
    out_path.write_text(json.dumps(summaries, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
