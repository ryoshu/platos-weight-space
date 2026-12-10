"""CounterFact dataset loading, recall scoring, and dark-memory stratification."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from datasets import load_dataset
from tqdm import tqdm


@dataclass
class FactExample:
    case_id: int
    subject: str
    prompt: str
    target_true: str
    relation_id: str
    paraphrase_prompts: list[str]
    neighborhood_prompts: list[str]


@dataclass
class RecallStat:
    case_id: int
    recalled: bool
    target_rank: int
    target_prob: float
    predicted_token: str


@dataclass
class KillTestSplits:
    alignment: list[FactExample]
    dark_memories: list[FactExample]
    truly_absent: list[FactExample]
    regression: list[FactExample]


def load_counterfact(
    dataset_name: str = "azhx/counterfact",
    split: str = "train",
    max_examples: int | None = None,
) -> list[FactExample]:
    """Load CounterFact examples with paraphrases and neighborhood prompts."""
    ds = load_dataset(dataset_name, split=split)
    examples: list[FactExample] = []

    for i, row in enumerate(ds):
        if max_examples is not None and len(examples) >= max_examples:
            break

        if "requested_rewrite" in row and isinstance(row["requested_rewrite"], dict):
            rw = row["requested_rewrite"]
            subject = rw["subject"].strip()
            prompt_template = rw["prompt"]
            prompt = prompt_template.format(subject) if "{}" in prompt_template else prompt_template
            target_true = (
                rw["target_true"]["str"].strip()
                if isinstance(rw["target_true"], dict)
                else str(rw["target_true"]).strip()
            )
            relation_id = rw.get("relation_id", "")
        else:
            subject = str(row["subject"]).strip()
            prompt = str(row["prompt"])
            target_true = str(row["target_true"]).strip()
            relation_id = str(row.get("relation_id", ""))

        # Ensure subject appears verbatim in prompt for last-subject-token indexing.
        if subject not in prompt:
            continue

        paraphrases = [p for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and p.strip()]
        neighborhood = [p for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and p.strip()]

        examples.append(
            FactExample(
                case_id=int(row.get("case_id", i)),
                subject=subject,
                prompt=prompt,
                target_true=target_true,
                relation_id=relation_id,
                paraphrase_prompts=paraphrases,
                neighborhood_prompts=neighborhood,
            )
        )

    return examples


def first_target_token_id(tokenizer, target_str: str) -> int:
    """Return the first token ID of `target_str` with a leading space (standard causal LM completion)."""
    text = target_str if target_str.startswith(" ") else f" {target_str}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
    return int(ids[0])


@torch.no_grad()
def score_fact_recall(
    model,
    tokenizer,
    facts: Iterable[FactExample],
    device: torch.device,
    batch_size: int = 16,
    desc: str = "Scoring recall",
) -> dict[int, RecallStat]:
    """Evaluate greedy next-token recall and rank of `target_true` for each fact."""
    facts_list = list(facts)
    stats: dict[int, RecallStat] = {}

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        for start in tqdm(range(0, len(facts_list), batch_size), desc=desc):
            batch = facts_list[start : start + batch_size]
            prompts = [f.prompt for f in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            logits = model(**enc).logits[:, -1, :].float()  # (B, V)
            probs = torch.softmax(logits, dim=-1)

            for idx, fact in enumerate(batch):
                tid = first_target_token_id(tokenizer, fact.target_true)
                row_logits = logits[idx]
                top_id = int(torch.argmax(row_logits).item())
                target_logit = row_logits[tid]
                rank = int((row_logits > target_logit).sum().item()) + 1
                prob = float(probs[idx, tid].item())
                stats[fact.case_id] = RecallStat(
                    case_id=fact.case_id,
                    recalled=(top_id == tid),
                    target_rank=rank,
                    target_prob=prob,
                    predicted_token=tokenizer.decode([top_id]),
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return stats


def build_killtest_splits(
    facts: list[FactExample],
    donor_stats: dict[int, RecallStat],
    recipient_stats: dict[int, RecallStat],
    n_align: int = 3000,
    n_dark: int = 25,
    n_absent: int = 25,
    n_regression: int = 100,
    dark_rank_cutoff: int = 50,
    seed: int = 42,
) -> KillTestSplits:
    """Stratify CounterFact into alignment, dark memories, truly absent, and unrelated regression sets."""
    rng = random.Random(seed)

    both_known: list[FactExample] = []
    dark_pool: list[FactExample] = []
    absent_pool: list[FactExample] = []

    for f in facts:
        d = donor_stats.get(f.case_id)
        r = recipient_stats.get(f.case_id)
        if d is None or r is None:
            continue
        if d.recalled and r.recalled:
            both_known.append(f)
        elif d.recalled and not r.recalled:
            # Prefer facts that have at least 2 paraphrases for held-out evaluation.
            if len(f.paraphrase_prompts) < 2:
                continue
            if r.target_rank <= dark_rank_cutoff:
                dark_pool.append(f)
            else:
                absent_pool.append(f)

    rng.shuffle(both_known)
    rng.shuffle(dark_pool)
    rng.shuffle(absent_pool)

    regression = both_known[:n_regression]
    alignment = both_known[n_regression : n_regression + n_align]
    dark_memories = dark_pool[:n_dark]
    truly_absent = absent_pool[:n_absent]

    return KillTestSplits(
        alignment=alignment,
        dark_memories=dark_memories,
        truly_absent=truly_absent,
        regression=regression,
    )


def save_splits(splits: KillTestSplits, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alignment": [asdict(f) for f in splits.alignment],
        "dark_memories": [asdict(f) for f in splits.dark_memories],
        "truly_absent": [asdict(f) for f in splits.truly_absent],
        "regression": [asdict(f) for f in splits.regression],
    }
    path.write_text(json.dumps(payload, indent=2))


def load_splits(path: Path) -> KillTestSplits:
    payload = json.loads(path.read_text())
    return KillTestSplits(
        alignment=[FactExample(**x) for x in payload["alignment"]],
        dark_memories=[FactExample(**x) for x in payload["dark_memories"]],
        truly_absent=[FactExample(**x) for x in payload["truly_absent"]],
        regression=[FactExample(**x) for x in payload["regression"]],
    )
