"""Evaluation helpers for held-out paraphrase transfer and unrelated-question regression."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch

from src.data import FactExample, first_target_token_id, score_fact_recall


@dataclass
class FactEvalResult:
    case_id: int
    bucket: str  # "dark" or "absent"
    canonical_recalled: bool
    canonical_rank: int
    canonical_prob: float
    paraphrase_recall: float
    n_paraphrases: int
    regressions: int
    n_regression_total: int


@torch.no_grad()
def eval_prompt_recall(
    model,
    tokenizer,
    prompt: str,
    target_true: str,
    device: torch.device,
) -> tuple[bool, int, float]:
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    logits = model(**enc, use_cache=False).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    tid = first_target_token_id(tokenizer, target_true)
    top_id = int(torch.argmax(logits).item())
    rank = int((logits > logits[tid]).sum().item()) + 1
    prob = float(probs[tid].item())
    return (top_id == tid), rank, prob


@torch.no_grad()
def evaluate_single_edit(
    model,
    tokenizer,
    fact: FactExample,
    bucket: str,
    heldout_paraphrases: Sequence[str],
    regression_facts: Sequence[FactExample],
    device: torch.device,
    regression_batch_size: int = 32,
) -> FactEvalResult:
    """Evaluate a currently applied edit on canonical prompt, held-out paraphrases, and regressions."""
    can_ok, can_rank, can_prob = eval_prompt_recall(
        model, tokenizer, fact.prompt, fact.target_true, device
    )

    para_hits = 0
    for p in heldout_paraphrases:
        ok, _, _ = eval_prompt_recall(model, tokenizer, p, fact.target_true, device)
        para_hits += int(ok)
    para_recall = para_hits / max(len(heldout_paraphrases), 1)

    reg_stats = score_fact_recall(
        model,
        tokenizer,
        regression_facts,
        device=device,
        batch_size=regression_batch_size,
        desc="Checking regressions",
    )
    regressions = sum(1 for s in reg_stats.values() if not s.recalled)

    return FactEvalResult(
        case_id=fact.case_id,
        bucket=bucket,
        canonical_recalled=can_ok,
        canonical_rank=can_rank,
        canonical_prob=can_prob,
        paraphrase_recall=para_recall,
        n_paraphrases=len(heldout_paraphrases),
        regressions=regressions,
        n_regression_total=len(regression_facts),
    )


def summarize_eval_results(results: Sequence[FactEvalResult]) -> dict:
    def _agg(subset: Sequence[FactEvalResult]) -> dict:
        if not subset:
            return {
                "n": 0,
                "canonical_acc": 0.0,
                "paraphrase_acc": 0.0,
                "mean_regressions": 0.0,
                "max_regressions": 0,
            }
        n = len(subset)
        return {
            "n": n,
            "canonical_acc": sum(int(r.canonical_recalled) for r in subset) / n,
            "paraphrase_acc": sum(r.paraphrase_recall for r in subset) / n,
            "mean_regressions": sum(r.regressions for r in subset) / n,
            "max_regressions": max(r.regressions for r in subset),
        }

    dark = [r for r in results if r.bucket == "dark"]
    absent = [r for r in results if r.bucket == "absent"]
    return {
        "overall": _agg(results),
        "dark": _agg(dark),
        "absent": _agg(absent),
        "per_fact": [asdict(r) for r in results],
    }


def format_comparison_table(summary_by_method: dict[str, dict]) -> str:
    header = (
        f"{'Method':<22} | {'Overall':>8} | {'Dark':>8} | {'Absent':>8} | "
        f"{'Paraphrase':>10} | {'Mean Reg':>8} | {'Max Reg':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for name, s in summary_by_method.items():
        ov = s["overall"]
        dk = s["dark"]
        ab = s["absent"]
        lines.append(
            f"{name:<22} | {ov['canonical_acc']*100:>7.1f}% | {dk['canonical_acc']*100:>7.1f}% | "
            f"{ab['canonical_acc']*100:>7.1f}% | {ov['paraphrase_acc']*100:>9.1f}% | "
            f"{ov['mean_regressions']:>8.2f} | {ov['max_regressions']:>7d}"
        )
    return "\n".join(lines)
