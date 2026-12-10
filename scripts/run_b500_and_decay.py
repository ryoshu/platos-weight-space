"""B = 500 Lifelong Sequential Editing Wall + Downstream SFT 'Edits Decay' Benchmark (Llama-3.2-3B).

Compares 3 methods across 500 sequential unseen CounterFact edits (zero replay, zero KL):
  1. lora_unconstrained_5s:  Standard 5-step rank-1 LoRA
  2. lora_nullspace_cap_5s:  Hard AlphaEdit null-space LoRA (Delta W = b (a^T P)) + 3% norm cap
  3. lora_c_inv_onl_cap_5s:  Soft Online Sherman-Morrison C^{-1}-LoRA + 3% norm cap

At B = 1, 25, 50, 100, 200, 300, 400, 500, tracks:
  - Oldest-50 retention (long-horizon forgetting of edits 1..50)
  - Latest-50 retention (plasticity on edits B-49..B)
  - Clean paraphrase recall (on sampled edited facts)
  - Unrelated regressions (/100 disjoint CounterFact facts)
  - WikiText-2 perplexity (fluency / collapse detector)

Then runs 50 steps of downstream LoRA SFT on WikiText-2 ('Edits Decay' test) and re-measures retention.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.activations import find_last_subject_token_idx, get_device, load_model_and_tokenizer
from src.data import FactExample, RecallStat, first_target_token_id, load_counterfact, load_splits, score_fact_recall
from src.edit import apply_weight_deltas, prepare_covariance_op, revert_weight_deltas, sherman_morrison_update, strip_distractor_prefix
from src.eval import eval_prompt_recall


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _select_missed_facts(
    all_cf: list[FactExample],
    recall_path: Path,
    exclude_ids: set[int],
    n: int = 500,
    seed: int = 42,
) -> list[FactExample]:
    raw = json.loads(recall_path.read_text())
    stats = {int(k): RecallStat(**v) for k, v in raw.items()}
    pool = [
        f
        for f in all_cf
        if f.case_id not in exclude_ids
        and f.case_id in stats
        and not stats[f.case_id].recalled
        and len(f.paraphrase_prompts) >= 2
    ]
    random.Random(seed).shuffle(pool)
    return pool[:n]


@torch.no_grad()
def _eval_wikitext_ppl(model, ppl_chunks: list[torch.Tensor], device: torch.device) -> float:
    nll_sum = 0.0
    tok_sum = 0
    for ids in ppl_chunks:
        inp = ids.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = inp.shape[1] - 1
        nll_sum += float(out.loss.item()) * n_tok
        tok_sum += n_tok
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


@torch.no_grad()
def _score_fact_subset(model, tokenizer, facts: list[FactExample], device: torch.device) -> tuple[float, float]:
    can_hits = 0
    para_sum = 0.0
    for f in facts:
        ok, _, _ = eval_prompt_recall(model, tokenizer, f.prompt, f.target_true, device)
        can_hits += int(ok)
        raw_ps = f.paraphrase_prompts[1:]
        clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
        p_hits = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps)
        para_sum += p_hits / max(len(clean_ps), 1)
    n = max(len(facts), 1)
    return can_hits / n, para_sum / n


@torch.no_grad()
def _eval_checkpoint(
    model,
    tokenizer,
    edited_facts: list[FactExample],
    reg_facts: list[FactExample],
    ppl_chunks: list[torch.Tensor],
    device: torch.device,
) -> dict:
    b = len(edited_facts)
    oldest = edited_facts[: min(50, b)]
    latest = edited_facts[max(0, b - 50) :]

    old_acc, old_para = _score_fact_subset(model, tokenizer, oldest, device)
    if b <= 50:
        new_acc, new_para = old_acc, old_para
    else:
        new_acc, new_para = _score_fact_subset(model, tokenizer, latest, device)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32, desc="Reg")
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    ppl = _eval_wikitext_ppl(model, ppl_chunks, device)

    return {
        "B": b,
        "oldest50_acc": old_acc,
        "oldest50_para": old_para,
        "latest50_acc": new_acc,
        "latest50_para": new_para,
        "regs": regs,
        "wikitext_ppl": round(ppl, 2),
    }


@torch.no_grad()
def _sherman_morrison_update(c_inv: torch.Tensor, k: torch.Tensor, weight: float = 0.05) -> None:
    u = c_inv @ k
    denom = 1.0 + weight * float((k @ u).item())
    if denom > 1e-6:
        c_inv.addr_(u, u, alpha=-(weight / denom))


def _train_fact_lora(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None,
    steps: int = 5,
    lr: float = 5e-3,
    capture_keys: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    captured_k: dict[int, torch.Tensor] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(layer_idx, pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                if capture_keys and layer_idx not in captured_k and x.shape[1] > pos:
                    captured_k[layer_idx] = x[0, pos, :].detach().clone()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)

            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)

    try:
        for _ in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            F.cross_entropy(logits, target).backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            deltas[l] = (lora_b[l].detach() @ a_eff).cpu()
    return deltas, captured_k


def _run_downstream_sft_decay(
    model,
    sft_chunks: list[torch.Tensor],
    layers: list[int],
    device: torch.device,
    steps: int = 50,
    rank: int = 8,
    lr: float = 2e-4,
) -> dict[int, torch.Tensor]:
    """Simulate downstream LoRA SFT on WikiText-2 targeting `mlp.down_proj` in `layers`.

    Applies the trained downstream LoRA adapter into `mlp.down_proj.weight` and returns
    the exact delta so it can be cleanly reverted after measuring Edits Decay.
    """
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b

        def make_hook(pa, pb):
            def h(_m, inp, out):
                x = inp[0].float()
                delta = (x @ pa.T) @ pb.T
                return out + delta.to(out.dtype)

            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        for s in range(steps):
            opt.zero_grad()
            inp = sft_chunks[s % len(sft_chunks)].to(device)
            loss = model(input_ids=inp, labels=inp, use_cache=False).loss
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    deltas = {}
    with torch.no_grad():
        for l in layers:
            deltas[l] = (lora_b[l].detach() @ lora_a[l].detach()).cpu()
    return apply_weight_deltas(model, deltas, max_norm_ratio=None)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lifelong sequential editing wall + downstream SFT Edits Decay.")
    p.add_argument("--n-edits", type=int, default=500)
    p.add_argument("--methods", nargs="+", default=["lora_unconstrained_5s", "lora_nullspace_cap_5s", "lora_c_inv_onl_cap_5s"])
    p.add_argument("--checkpoints", type=int, nargs="+", default=None)
    p.add_argument("--output", type=Path, default=Path("results/b500_and_decay.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]

    all_cf = load_counterfact(max_examples=None)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_seq = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=args.n_edits, seed=42)
    print(f"Loaded {len(facts_seq)} unseen missed facts + {len(splits.regression)} regression facts.", flush=True)

    model, tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in model.parameters():
        p.requires_grad_(False)

    # Prepare WikiText-2 validation chunks for perplexity + train chunks for downstream SFT
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    val_texts = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 200][:16]
    ppl_chunks = [tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"] for t in val_texts]

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_texts = [r["text"].strip() for r in wt_train if len(r["text"].strip()) > 200][:50]
    sft_chunks = [tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"] for t in train_texts]

    base_ppl = _eval_wikitext_ppl(model, ppl_chunks, device)
    print(f"Unedited Llama-3.2-3B WikiText-2 PPL: {base_ppl:.2f}", flush=True)

    # Load cached C^{-1} and AlphaEdit null-space projectors
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv: dict[int, torch.Tensor] = {}
    null_mats: dict[int, torch.Tensor] = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        scale = float(torch.diag(ci).mean().item())
        base_c_inv[l] = (ci / max(scale, 1e-6)).to(device)

        proj = prepare_covariance_op(covs[l], layer=l, mode="alphaedit", nullspace_ratio=1e-2, cache_dir=cache_dir / "cov_ops").projector
        assert proj is not None
        null_mats[l] = proj.to(device)

    checkpoints = args.checkpoints or (
        [1, 25, 50, 100, 200, 300, 400, 500]
        if args.n_edits == 500
        else [1, 50, 100, 250, 500, 750, args.n_edits]
    )
    methods = args.methods

    results: dict[str, dict] = {"base_wikitext_ppl": round(base_ppl, 2)}
    print(
        f"\n{'Method':<24} | {'B':>3} | {'Old50':>6} | {'New50':>6} | "
        f"{'OldPara':>7} | {'Reg/100':>7} | {'WT-PPL':>7} | {'Sec':>6}"
    )
    print("-" * 84)

    for method in methods:
        torch.manual_seed(42)
        op_mats = None
        cap = None
        online = False

        if method == "lora_nullspace_cap_5s":
            op_mats = null_mats
            cap = 0.03
        elif method == "lora_c_inv_onl_cap_5s":
            op_mats = {l: m.clone() for l, m in base_c_inv.items()}
            cap = 0.03
            online = True

        # Snapshot original weights once on CPU (240 MB total vs 120 GB if storing 500 deltas!)
        orig_weights = {
            l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu()
            for l in layers
        }
        rows: list[dict] = []
        edit_sec = 0.0
        post_sft: dict = {}

        try:
            for i, fact in enumerate(facts_seq, start=1):
                t0 = time.perf_counter()
                dw, keys = _train_fact_lora(
                    model, tok, fact, layers, device, op_mats=op_mats, steps=5, lr=5e-3, capture_keys=online
                )
                apply_weight_deltas(model, dw, max_norm_ratio=cap)
                if online and op_mats is not None:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)
                edit_sec += time.perf_counter() - t0
                if i % 50 == 0 and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

                if i in checkpoints:
                    res = _eval_checkpoint(model, tok, facts_seq[:i], splits.regression, ppl_chunks, device)
                    res["edit_sec"] = round(edit_sec, 1)
                    rows.append(res)
                    print(
                        f"{method:<24} | {i:>4d} | {res['oldest50_acc']*100:>5.1f}% | "
                        f"{res['latest50_acc']*100:>5.1f}% | {res['oldest50_para']*100:>6.1f}% | "
                        f"{res['regs']:>7d} | {res['wikitext_ppl']:>7.2f} | {edit_sec:>5.0f}s",
                        flush=True,
                    )

            # Part B: Edits Decay under 50 steps of downstream WikiText-2 rank-8 LoRA SFT
            _run_downstream_sft_decay(model, sft_chunks, layers, device, steps=50, rank=8, lr=2e-4)
            post_sft = _eval_checkpoint(model, tok, facts_seq, splits.regression, ppl_chunks, device)
            print(
                f"{method + ' (+SFT)':<24} | {len(facts_seq):>4d} | {post_sft['oldest50_acc']*100:>5.1f}% | "
                f"{post_sft['latest50_acc']*100:>5.1f}% | {post_sft['oldest50_para']*100:>6.1f}% | "
                f"{post_sft['regs']:>7d} | {post_sft['wikitext_ppl']:>7.2f} |  +SFT",
                flush=True,
            )
        finally:
            with torch.no_grad():
                for l in layers:
                    w = model.model.layers[l].mlp.down_proj.weight
                    w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))
            del orig_weights
            if online and op_mats is not None:
                del op_mats
            _free()

        results[method] = {"checkpoints": rows, "post_sft": post_sft, "total_edit_sec": round(edit_sec, 1)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))

    print(f"\nSaved B={len(facts_seq)} + Edits Decay results to {args.output}")


if __name__ == "__main__":
    main()
