"""End-to-end 48-hour kill-test runner: Plato's Key vs. Rotation Edits vs. MEMIT/AlphaEdit."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path

import torch

from src.activations import (
    compute_or_load_key_covariance,
    extract_subject_activations,
    get_device,
    load_model_and_tokenizer,
)
from src.data import (
    FactExample,
    RecallStat,
    build_killtest_splits,
    load_counterfact,
    load_splits,
    save_splits,
    score_fact_recall,
)
from src.edit import (
    EditMode,
    apply_weight_deltas,
    compute_multilayer_procrustes_deltas,
    prepare_covariance_op,
    revert_weight_deltas,
)
from src.eval import (
    FactEvalResult,
    eval_prompt_recall,
    evaluate_single_edit,
    format_comparison_table,
    summarize_eval_results,
)
from src.procrustes import ProcrustesMap, evaluate_platos_key_swap, fit_procrustes


def _free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_recall(stats: dict[int, RecallStat], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): asdict(v) for k, v in stats.items()}))


def _load_recall(path: Path) -> dict[int, RecallStat]:
    raw = json.loads(path.read_text())
    return {int(k): RecallStat(**v) for k, v in raw.items()}


def _split_paraphrases_for_fact(fact: FactExample) -> tuple[list[str], list[str]]:
    """Use canonical prompt + first paraphrase to fit the edit; hold out remaining paraphrases."""
    if len(fact.paraphrase_prompts) >= 2:
        fit_prompts = [fact.prompt, fact.paraphrase_prompts[0]]
        heldout = fact.paraphrase_prompts[1:]
    elif len(fact.paraphrase_prompts) == 1:
        fit_prompts = [fact.prompt]
        heldout = fact.paraphrase_prompts
    else:
        fit_prompts = [fact.prompt]
        heldout = []
    return fit_prompts, heldout


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Procrustes-guided weight editing kill-test.")
    p.add_argument("--donor", default="Qwen/Qwen2.5-7B")
    p.add_argument("--recipient", default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--swap-layer", type=int, default=8, help="Single layer for Plato's Key Gate 0.")
    p.add_argument("--max-counterfact", type=int, default=None)
    p.add_argument("--n-align", type=int, default=3000)
    p.add_argument("--n-dark", type=int, default=25)
    p.add_argument("--n-absent", type=int, default=25)
    p.add_argument("--n-regression", type=int, default=100)
    p.add_argument("--cov-tokens", type=int, default=10_000)
    p.add_argument("--top-k", type=int, default=1, help="Top-k paraphrase SVD directions.")
    p.add_argument("--ridge-lambda", type=float, default=1e-1)
    p.add_argument("--nullspace-ratio", type=float, default=1e-2)
    p.add_argument("--max-norm-ratio", type=float, default=0.05, help="Max ||Delta W||_F / ||W||_F.")
    p.add_argument("--modes", nargs="+", default=["ridge", "memit", "alphaedit"])
    p.add_argument("--cache-dir", type=Path, default=Path("cache/qwen7b_llama3b"))
    p.add_argument("--output", type=Path, default=Path("results/killtest_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Donor: {args.donor} | Recipient: {args.recipient}")
    print(f"Target layers: {args.layers} (Gate 0 swap layer: {args.swap_layer})")

    # 1. Load CounterFact and build/load stratified splits
    splits_path = args.cache_dir / "splits.json"
    if splits_path.exists():
        print(f"Loading cached splits from {splits_path}")
        splits = load_splits(splits_path)
    else:
        facts = load_counterfact(max_examples=args.max_counterfact)
        print(f"Loaded {len(facts)} CounterFact examples.")

        donor_recall_path = args.cache_dir / "donor_recall.json"
        if donor_recall_path.exists():
            donor_stats = _load_recall(donor_recall_path)
        else:
            donor_model, donor_tok = load_model_and_tokenizer(args.donor, device)
            donor_stats = score_fact_recall(donor_model, donor_tok, facts, device, desc="Donor recall")
            _save_recall(donor_stats, donor_recall_path)
            del donor_model, donor_tok
            _free_memory()

        recip_recall_path = args.cache_dir / "recipient_recall.json"
        if recip_recall_path.exists():
            recip_stats = _load_recall(recip_recall_path)
        else:
            recip_model, recip_tok = load_model_and_tokenizer(args.recipient, device)
            recip_stats = score_fact_recall(recip_model, recip_tok, facts, device, desc="Recipient recall")
            _save_recall(recip_stats, recip_recall_path)
            del recip_model, recip_tok
            _free_memory()

        splits = build_killtest_splits(
            facts=facts,
            donor_stats=donor_stats,
            recipient_stats=recip_stats,
            n_align=args.n_align,
            n_dark=args.n_dark,
            n_absent=args.n_absent,
            n_regression=args.n_regression,
        )
        save_splits(splits, splits_path)

    eval_facts: list[tuple[str, FactExample]] = (
        [("dark", f) for f in splits.dark_memories] + [("absent", f) for f in splits.truly_absent]
    )
    print(
        f"Splits ready: align={len(splits.alignment)}, dark={len(splits.dark_memories)}, "
        f"absent={len(splits.truly_absent)}, regression={len(splits.regression)}"
    )

    # Flatten fit prompts for all eval facts so extraction runs in one clean pass.
    eval_fit_prompts: list[str] = []
    eval_fit_subjects: list[str] = []
    eval_slices: list[tuple[int, int, list[str]]] = []
    for _, fact in eval_facts:
        fit_ps, heldout_ps = _split_paraphrases_for_fact(fact)
        start = len(eval_fit_prompts)
        eval_fit_prompts.extend(fit_ps)
        eval_fit_subjects.extend([fact.subject] * len(fit_ps))
        eval_slices.append((start, len(eval_fit_prompts), heldout_ps))

    # 2. Extract & cache donor activations (sequentially so peak RAM stays <20 GB)
    donor_cache = args.cache_dir / "donor_acts.pt"
    if donor_cache.exists():
        donor_data = torch.load(donor_cache, map_location="cpu", weights_only=True)
    else:
        donor_model, donor_tok = load_model_and_tokenizer(args.donor, device)
        d_align, _ = extract_subject_activations(
            donor_model,
            donor_tok,
            [f.prompt for f in splits.alignment],
            [f.subject for f in splits.alignment],
            args.layers,
            device,
            desc="Donor alignment acts",
        )
        d_eval, _ = extract_subject_activations(
            donor_model,
            donor_tok,
            eval_fit_prompts,
            eval_fit_subjects,
            args.layers,
            device,
            desc="Donor eval acts",
        )
        donor_data = {"align": d_align, "eval": d_eval}
        torch.save(donor_data, donor_cache)
        del donor_model, donor_tok
        _free_memory()

    # 3. Load recipient once for activation extraction, covariance, Gate 0, and Gate 1
    recip_model, recip_tok = load_model_and_tokenizer(args.recipient, device)

    recip_cache = args.cache_dir / "recipient_acts.pt"
    if recip_cache.exists():
        recip_data = torch.load(recip_cache, map_location="cpu", weights_only=True)
    else:
        r_align, _ = extract_subject_activations(
            recip_model,
            recip_tok,
            [f.prompt for f in splits.alignment],
            [f.subject for f in splits.alignment],
            args.layers,
            device,
            desc="Recipient alignment acts",
        )
        r_eval, r_eval_keys = extract_subject_activations(
            recip_model,
            recip_tok,
            eval_fit_prompts,
            eval_fit_subjects,
            args.layers,
            device,
            extract_mlp_keys=True,
            desc="Recipient eval acts & keys",
        )
        recip_data = {"align": r_align, "eval": r_eval, "eval_keys": r_eval_keys}
        torch.save(recip_data, recip_cache)

    # 4. Fit per-layer Procrustes maps
    pmaps: dict[int, ProcrustesMap] = {}
    for l in args.layers:
        pmaps[l] = fit_procrustes(donor_data["align"][l], recip_data["align"][l], layer=l)
        pmaps[l].save(args.cache_dir / f"procrustes_layer_{l}.pt")
        print(f"Layer {l}: Procrustes scale={pmaps[l].scale:.4f}")

    summary_by_method: dict[str, dict] = {}

    # 4b. Unedited recipient baseline (to measure true paraphrase gain over unedited model)
    unedited_results: list[FactEvalResult] = []
    for (bucket, fact), (_, _, heldout_ps) in zip(eval_facts, eval_slices):
        can_ok, can_rank, can_prob = eval_prompt_recall(
            recip_model, recip_tok, fact.prompt, fact.target_true, device
        )
        para_hits = sum(
            int(eval_prompt_recall(recip_model, recip_tok, p, fact.target_true, device)[0])
            for p in heldout_ps
        )
        unedited_results.append(
            FactEvalResult(
                case_id=fact.case_id,
                bucket=bucket,
                canonical_recalled=can_ok,
                canonical_rank=can_rank,
                canonical_prob=can_prob,
                paraphrase_recall=para_hits / max(len(heldout_ps), 1),
                n_paraphrases=len(heldout_ps),
                regressions=0,
                n_regression_total=len(splits.regression),
            )
        )
    summary_by_method["unedited_recipient"] = summarize_eval_results(unedited_results)

    # 5. Gate 0: Plato's Key single-layer inference-time swap
    pk_results: list[FactEvalResult] = []
    swap_pmap = pmaps[args.swap_layer]
    for (bucket, fact), (s, e, heldout_ps) in zip(eval_facts, eval_slices):
        # Canonical donor vector is the first entry in slice [s, e)
        d_vec = donor_data["eval"][args.swap_layer][s]
        can_stat = evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, swap_pmap, device)
        para_hits = 0
        for p in heldout_ps:
            st = evaluate_platos_key_swap(recip_model, recip_tok, fact, d_vec, swap_pmap, device, prompt=p)
            para_hits += int(st.recalled)
        pk_results.append(
            FactEvalResult(
                case_id=fact.case_id,
                bucket=bucket,
                canonical_recalled=can_stat.recalled,
                canonical_rank=can_stat.target_rank,
                canonical_prob=can_stat.target_prob,
                paraphrase_recall=para_hits / max(len(heldout_ps), 1),
                n_paraphrases=len(heldout_ps),
                regressions=0,
                n_regression_total=len(splits.regression),
            )
        )
    summary_by_method[f"platos_key_L{args.swap_layer}"] = summarize_eval_results(pk_results)

    # 6. Compute or load recipient MLP key covariance C for MEMIT / AlphaEdit
    need_cov = any(m in ("memit", "alphaedit") for m in args.modes)
    covs = (
        compute_or_load_key_covariance(
            recip_model,
            recip_tok,
            args.layers,
            device,
            cache_dir=args.cache_dir / "cov",
            n_tokens=args.cov_tokens,
        )
        if need_cov
        else {l: None for l in args.layers}
    )

    # 7. Gate 1: Compare closed-form weight editors
    for mode_str in args.modes:
        mode: EditMode = mode_str  # type: ignore[assignment]
        print(f"\n=== Running weight-editing mode: {mode} ===")
        cov_ops = {
            l: prepare_covariance_op(
                covs[l],
                layer=l,
                mode=mode,
                ridge_lambda=args.ridge_lambda,
                nullspace_ratio=args.nullspace_ratio,
                cache_dir=args.cache_dir / "cov_ops",
            )
            for l in args.layers
        }

        mode_results: list[FactEvalResult] = []
        for (bucket, fact), (s, e, heldout_ps) in zip(eval_facts, eval_slices):
            deltas = compute_multilayer_procrustes_deltas(
                donor_states_by_layer={l: donor_data["eval"][l][s:e] for l in args.layers},
                recipient_states_by_layer={l: recip_data["eval"][l][s:e] for l in args.layers},
                recipient_keys_by_layer={l: recip_data["eval_keys"][l][s:e] for l in args.layers},
                pmaps=pmaps,
                cov_ops=cov_ops,
                top_k=args.top_k,
                ridge_lambda=args.ridge_lambda,
            )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=args.max_norm_ratio)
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
            mode_results.append(res)

        summary_by_method[f"procrustes_{mode}"] = summarize_eval_results(mode_results)

    print("\n=== Kill-Test Results ===")
    print(format_comparison_table(summary_by_method))
    args.output.write_text(json.dumps(summary_by_method, indent=2))
    print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
