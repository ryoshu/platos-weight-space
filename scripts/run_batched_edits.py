"""Batched multi-fact editing (B = 1, 5, 10, 25 simultaneous dark memories):
  - Batched Ide-style Ridge:   Delta W = R (lambda I + K^T K)^{-1} K^T
  - Batched Procrustes-MEMIT:  Delta W = R (I + K^T C^{-1} K)^{-1} (C^{-1} K)^T  (Woodbury)
  - Cumulative Rank-1 LoRA:    5 Adam steps per fact accumulated sequentially without reverting
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.activations import get_device, load_model_and_tokenizer
from src.data import FactExample, first_target_token_id, load_splits, score_fact_recall
from src.edit import (
    apply_weight_deltas,
    prepare_covariance_op,
    revert_weight_deltas,
    strip_distractor_prefix,
)
from src.eval import eval_prompt_recall
from src.procrustes import ProcrustesMap


def compute_batched_delta(
    delta_v_batch: torch.Tensor,  # (B, d_model)
    k_batch: torch.Tensor,        # (B, d_ff)
    c_inv: torch.Tensor | None,   # (d_ff, d_ff) or None for ridge
    ridge_lambda: float = 1e-1,
) -> torch.Tensor:
    """Closed-form batch update Delta W of shape (d_model, d_ff) via Woodbury identity."""
    r = delta_v_batch.float().T  # (d_model, B)
    k = k_batch.float().T        # (d_ff, B)
    b = k.shape[1]

    if c_inv is None:
        # Plain batch ridge: R (K^T K + lambda I)^{-1} K^T
        gram = k.T @ k + ridge_lambda * torch.eye(b, dtype=torch.float32)
        sol = torch.linalg.solve(gram, k.T)  # (B, d_ff)
        return r @ sol

    # Woodbury MEMIT: R (I + K^T C_inv K)^{-1} (C_inv K)^T
    u = c_inv @ k  # (d_ff, B)
    gram = torch.eye(b, dtype=torch.float32) + k.T @ u
    sol = torch.linalg.solve(gram, u.T)  # (B, d_ff)
    return r @ sol


def _eval_batch(model, tokenizer, facts: list[FactExample], reg_facts: list[FactExample], device: torch.device) -> dict:
    can_hits = 0
    clean_para_sum = 0.0
    for f in facts:
        ok, _, _ = eval_prompt_recall(model, tokenizer, f.prompt, f.target_true, device)
        can_hits += int(ok)
        raw_ps = f.paraphrase_prompts[1:] if len(f.paraphrase_prompts) >= 2 else f.paraphrase_prompts
        clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
        p_hits = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps)
        clean_para_sum += p_hits / max(len(clean_ps), 1)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32, desc="Reg")
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    n = len(facts)
    return {
        "B": n,
        "dark_acc": can_hits / n,
        "clean_para": clean_para_sum / n,
        "regs": regs,
    }


def _train_rank1_lora_step(model, tokenizer, fact: FactExample, layers: list[int], device: torch.device, steps: int = 5, lr: float = 5e-3) -> dict[int, torch.Tensor]:
    tid = first_target_token_id(tokenizer, fact.target_true)
    lora_a, lora_b, handles = {}, {}, []
    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b

        def make_hook(pa, pb):
            def h(_m, inp, out):
                return out + ((inp[0].float() @ pa.T) @ pb.T).to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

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

    with torch.no_grad():
        return {l: (lora_b[l].detach() @ lora_a[l].detach()).cpu() for l in layers}


def main() -> None:
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]
    device = get_device()

    splits = load_splits(cache_dir / "splits.json")
    donor_data = torch.load(cache_dir / "donor_acts.pt", map_location="cpu", weights_only=True)
    recip_data = torch.load(cache_dir / "recipient_acts.pt", map_location="cpu", weights_only=True)
    pmaps = {l: ProcrustesMap.load(cache_dir / f"procrustes_layer_{l}.pt") for l in layers}
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    c_invs = {
        l: prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        for l in layers
    }

    dark_facts = splits.dark_memories  # 25 facts
    # Canonical index in donor_data/recip_data for each dark fact
    can_indices: list[int] = []
    idx = 0
    for f in dark_facts:
        can_indices.append(idx)
        idx += 2 if len(f.paraphrase_prompts) >= 2 else 1

    recip_model, recip_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in recip_model.parameters():
        p.requires_grad_(False)

    batch_sizes = [1, 5, 10, 25]
    results: dict[str, list[dict]] = {"batched_ridge": [], "batched_memit": [], "cumulative_lora_5s": []}

    print(f"\n{'Method':<20} | {'B':>3} | {'DarkAcc':>8} | {'ClnPara':>8} | {'Reg/100':>7}")
    print("-" * 58)

    # 1. Batched Ridge & Batched MEMIT (scale=0.20, norm cap scaled mildly with sqrt(B) or fixed 0.05)
    for method_name, use_cov in [("batched_ridge", False), ("batched_memit", True)]:
        for b in batch_sizes:
            sub_facts = dark_facts[:b]
            sub_idx = can_indices[:b]
            deltas = {}
            for l in layers:
                d_h = donor_data["eval"][l][sub_idx]       # (B, d_D)
                r_h = recip_data["eval"][l][sub_idx]       # (B, d_R)
                k_r = recip_data["eval_keys"][l][sub_idx]  # (B, d_ff)
                delta_h = pmaps[l].transform(d_h) - r_h.float()
                deltas[l] = compute_batched_delta(
                    delta_v_batch=0.20 * delta_h,
                    k_batch=k_r,
                    c_inv=c_invs[l] if use_cov else None,
                    ridge_lambda=1e-1,
                )
            applied = apply_weight_deltas(recip_model, deltas, max_norm_ratio=0.05)
            try:
                res = _eval_batch(recip_model, recip_tok, sub_facts, splits.regression, device)
            finally:
                revert_weight_deltas(recip_model, applied)
            results[method_name].append(res)
            print(
                f"{method_name:<20} | {b:>3d} | {res['dark_acc']*100:>7.1f}% | "
                f"{res['clean_para']*100:>7.1f}% | {res['regs']:>7d}",
                flush=True,
            )

    # 2. Cumulative 5-step Rank-1 LoRA across B = 1, 5, 10, 25 without reverting between facts
    accumulated: list[dict[int, torch.Tensor]] = []
    try:
        for i, fact in enumerate(dark_facts, start=1):
            d_w = _train_rank1_lora_step(recip_model, recip_tok, fact, layers, device, steps=5, lr=5e-3)
            applied = apply_weight_deltas(recip_model, d_w, max_norm_ratio=None)
            accumulated.append(applied)
            if i in batch_sizes:
                res = _eval_batch(recip_model, recip_tok, dark_facts[:i], splits.regression, device)
                results["cumulative_lora_5s"].append(res)
                print(
                    f"{'cumulative_lora_5s':<20} | {i:>3d} | {res['dark_acc']*100:>7.1f}% | "
                    f"{res['clean_para']*100:>7.1f}% | {res['regs']:>7d}",
                    flush=True,
                )
    finally:
        for applied in reversed(accumulated):
            revert_weight_deltas(recip_model, applied)

    out_path = Path("results/batched_edits.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
