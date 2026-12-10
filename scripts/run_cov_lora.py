"""Covariance-Conditioned Cumulative Rank-1 LoRA (B = 1, 5, 10, 25, 35 simultaneous facts):
  1. lora_unconstrained:   Standard 5-step rank-1 LoRA (Delta W = b a^T)
  2. lora_c_inv:           C^{-1}-preconditioned LoRA (Delta W = b (a^T C_inv_norm))
  3. lora_nullspace:       AlphaEdit null-space LoRA (Delta W = b (a^T P), P C P ~ 0)
  4. procrustes_null_lora: Procrustes-initialized null-space LoRA (3 Adam steps)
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


def _eval_cumulative(
    model,
    tokenizer,
    facts: list[FactExample],
    reg_facts: list[FactExample],
    device: torch.device,
) -> dict:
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
        "acc": can_hits / n,
        "clean_para": clean_para_sum / n,
        "regs": regs,
    }


def _train_conditioned_lora(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None = None,
    init_b: dict[int, torch.Tensor] | None = None,
    init_a: dict[int, torch.Tensor] | None = None,
    steps: int = 5,
    lr: float = 5e-3,
) -> dict[int, torch.Tensor]:
    """Train a rank-1 LoRA Delta W = b (a^T M) on `mlp.down_proj` across `layers`."""
    tid = first_target_token_id(tokenizer, fact.target_true)
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        if init_a is not None:
            a0 = init_a[l].to(device=device, dtype=torch.float32).reshape(1, d_in)
            a0 = a0 / (a0.norm() + 1e-8) * 0.1
            a = torch.nn.Parameter(a0.clone())
        else:
            a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)

        if init_b is not None:
            b0 = init_b[l].to(device=device, dtype=torch.float32).reshape(d_out, 1)
            b0 = b0 / (b0.norm() + 1e-8) * 0.05
            b = torch.nn.Parameter(b0.clone())
        else:
            b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))

        lora_a[l] = a
        lora_b[l] = b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)

            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, mat)))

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
    return deltas


def main() -> None:
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]
    device = get_device()

    splits = load_splits(cache_dir / "splits.json")
    donor_data = torch.load(cache_dir / "donor_acts.pt", map_location="cpu", weights_only=True)
    recip_data = torch.load(cache_dir / "recipient_acts.pt", map_location="cpu", weights_only=True)
    pmaps = {l: ProcrustesMap.load(cache_dir / f"procrustes_layer_{l}.pt") for l in layers}
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}

    # Load cached C^{-1} (normalized by spectral/rms scale) and AlphaEdit null-space projectors onto MPS
    c_inv_mats: dict[int, torch.Tensor] = {}
    null_mats: dict[int, torch.Tensor] = {}
    for l in layers:
        c_inv = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert c_inv is not None
        # Normalize C_inv by its mean diagonal so effective step size matches unconstrained LoRA
        scale = float(torch.diag(c_inv).mean().item())
        c_inv_mats[l] = (c_inv / max(scale, 1e-6)).to(device)

        proj = prepare_covariance_op(covs[l], layer=l, mode="alphaedit", nullspace_ratio=1e-2, cache_dir=cache_dir / "cov_ops").projector
        assert proj is not None
        null_mats[l] = proj.to(device)

    all_facts = splits.dark_memories + splits.truly_absent  # 35 facts (25 dark + 10 absent)
    can_indices: list[int] = []
    idx = 0
    for f in all_facts:
        can_indices.append(idx)
        idx += 2 if len(f.paraphrase_prompts) >= 2 else 1

    recip_model, recip_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in recip_model.parameters():
        p.requires_grad_(False)

    checkpoints = [1, 5, 10, 25, len(all_facts)]
    configs = [
        ("lora_unconstrained_5s", None, False, 5, 5e-3),
        ("lora_c_inv_5s", c_inv_mats, False, 5, 5e-3),
        ("lora_nullspace_5s", null_mats, False, 5, 5e-3),
        ("procrustes_null_lora_3s", null_mats, True, 3, 5e-3),
    ]

    all_results: dict[str, list[dict]] = {}
    print(f"\n{'Method':<24} | {'B':>3} | {'AllAcc':>7} | {'ClnPara':>7} | {'Reg/100':>7}")
    print("-" * 60)

    for name, op_mats, use_proc_init, steps, lr in configs:
        torch.manual_seed(42)
        accumulated: list[dict[int, torch.Tensor]] = []
        rows: list[dict] = []
        try:
            for i, (fact, c_idx) in enumerate(zip(all_facts, can_indices), start=1):
                init_b = None
                init_a = None
                if use_proc_init:
                    init_b = {
                        l: pmaps[l].transform(donor_data["eval"][l][c_idx].unsqueeze(0)).squeeze(0)
                        - recip_data["eval"][l][c_idx].float()
                        for l in layers
                    }
                    init_a = {l: recip_data["eval_keys"][l][c_idx].float() for l in layers}

                dw = _train_conditioned_lora(
                    recip_model,
                    recip_tok,
                    fact,
                    layers,
                    device,
                    op_mats=op_mats,
                    init_b=init_b,
                    init_a=init_a,
                    steps=steps,
                    lr=lr,
                )
                applied = apply_weight_deltas(recip_model, dw, max_norm_ratio=None)
                accumulated.append(applied)
                if i in checkpoints:
                    res = _eval_cumulative(recip_model, recip_tok, all_facts[:i], splits.regression, device)
                    rows.append(res)
                    print(
                        f"{name:<24} | {i:>3d} | {res['acc']*100:>6.1f}% | "
                        f"{res['clean_para']*100:>6.1f}% | {res['regs']:>7d}",
                        flush=True,
                    )
        finally:
            for applied in reversed(accumulated):
                revert_weight_deltas(recip_model, applied)
        all_results[name] = rows

    out_path = Path("results/cov_lora.json")
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
