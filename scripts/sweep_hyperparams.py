"""Fast hyperparameter & norm-cap sweep using cached activations and covariance ops."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from src.activations import get_device, load_model_and_tokenizer
from src.data import FactExample, load_splits
from src.edit import (
    EditMode,
    apply_weight_deltas,
    compute_multilayer_procrustes_deltas,
    prepare_covariance_op,
    revert_weight_deltas,
)
from src.eval import FactEvalResult, evaluate_single_edit, summarize_eval_results
from src.procrustes import ProcrustesMap


def _split_paraphrases_for_fact(fact: FactExample) -> tuple[list[str], list[str]]:
    if len(fact.paraphrase_prompts) >= 2:
        return [fact.prompt, fact.paraphrase_prompts[0]], fact.paraphrase_prompts[1:]
    if len(fact.paraphrase_prompts) == 1:
        return [fact.prompt], fact.paraphrase_prompts
    return [fact.prompt], []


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
    eval_slices: list[tuple[int, int, list[str]]] = []
    idx = 0
    for _, fact in eval_facts:
        fit_ps, heldout_ps = _split_paraphrases_for_fact(fact)
        eval_slices.append((idx, idx + len(fit_ps), heldout_ps))
        idx += len(fit_ps)

    configs: list[tuple[str, EditMode, float, float, bool]] = [
        # (label, mode, layer_scale, max_norm_ratio, canonical_only)
        ("ridge_s0.2_cap0.03_can", "ridge", 0.20, 0.03, True),
        ("memit_s0.2_cap0.03_can", "memit", 0.20, 0.03, True),
        ("memit_s0.35_cap0.03_can", "memit", 0.35, 0.03, True),
        ("memit_s0.50_cap0.05_can", "memit", 0.50, 0.05, True),
        ("memit_s0.35_cap0.03_para", "memit", 0.35, 0.03, False),
        ("alpha_s0.2_cap0.03_can", "alphaedit", 0.20, 0.03, True),
        ("alpha_s0.35_cap0.03_can", "alphaedit", 0.35, 0.03, True),
        ("alpha_s0.50_cap0.05_can", "alphaedit", 0.50, 0.05, True),
    ]

    cov_op_cache: dict[EditMode, dict] = {}
    for mode in ("ridge", "memit", "alphaedit"):
        m: EditMode = mode  # type: ignore[assignment]
        cov_op_cache[m] = {
            l: prepare_covariance_op(
                covs[l] if m != "ridge" else None,
                layer=l,
                mode=m,
                ridge_lambda=1e-1,
                nullspace_ratio=1e-2,
                cache_dir=cache_dir / "cov_ops",
            )
            for l in layers
        }

    all_summaries: dict[str, dict] = {}
    print(
        f"\n{'Config':<26} | {'Overall':>7} | {'Dark':>7} | {'Absent':>7} | "
        f"{'Para':>7} | {'MeanReg':>7} | {'MaxReg':>6}"
    )
    print("-" * 86)

    for label, mode, scale, cap, canonical_only in configs:
        results: list[FactEvalResult] = []
        for (bucket, fact), (s, e, heldout_ps) in zip(eval_facts, eval_slices):
            end = s + 1 if canonical_only else e
            deltas = compute_multilayer_procrustes_deltas(
                donor_states_by_layer={l: donor_data["eval"][l][s:end] for l in layers},
                recipient_states_by_layer={l: recip_data["eval"][l][s:end] for l in layers},
                recipient_keys_by_layer={l: recip_data["eval_keys"][l][s:end] for l in layers},
                pmaps=pmaps,
                cov_ops=cov_op_cache[mode],
                top_k=1,
                layer_weight_scale=scale,
                ridge_lambda=1e-1,
            )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=cap)
            try:
                res = evaluate_single_edit(
                    recip_model,
                    recip_tok,
                    fact=fact,
                    bucket=bucket,
                    heldout_paraphrases=heldout_ps,
                    regression_facts=splits.regression,
                    device=device,
                )
            finally:
                revert_weight_deltas(recip_model, applied)
            results.append(res)

        summary = summarize_eval_results(results)
        all_summaries[label] = summary
        ov, dk, ab = summary["overall"], summary["dark"], summary["absent"]
        print(
            f"{label:<26} | {ov['canonical_acc']*100:>6.1f}% | {dk['canonical_acc']*100:>6.1f}% | "
            f"{ab['canonical_acc']*100:>6.1f}% | {ov['paraphrase_acc']*100:>6.1f}% | "
            f"{ov['mean_regressions']:>7.2f} | {ov['max_regressions']:>6d}",
            flush=True,
        )

    out_path = Path("results/sweep_results.json")
    out_path.write_text(json.dumps(all_summaries, indent=2))
    print(f"\nSaved sweep results to {out_path}")


if __name__ == "__main__":
    main()
