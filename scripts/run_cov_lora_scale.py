"""Stress-test Continual C^{-1}-LoRA up to B = 100 sequential edits across two model families:
  - Llama-3.2-3B (28L, layers 6-10)
  - Gemma-2-2B   (26L, layers 6-10)

Compares:
  1. lora_unconstrained_5s: Standard 5-step rank-1 LoRA (Delta W = b a^T)
  2. lora_c_inv_5s:         Static C^{-1}-LoRA (Delta W = b (a^T C_inv_norm))
  3. lora_c_inv_online_5s:  Online Sherman-Morrison C^{-1}-LoRA (updates C_inv with each edited
                            fact's key k_i to protect both general knowledge AND prior edits)
"""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from src.activations import find_last_subject_token_idx, get_device, load_model_and_tokenizer
from src.data import FactExample, RecallStat, first_target_token_id, load_counterfact, load_splits, score_fact_recall
from src.edit import apply_weight_deltas, prepare_covariance_op, revert_weight_deltas, sherman_morrison_update, strip_distractor_prefix
from src.eval import eval_prompt_recall


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _select_100_missed_facts(
    all_cf: list[FactExample],
    recall_path: Path,
    exclude_ids: set[int],
    n: int = 100,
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
def _eval_checkpoint(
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
        raw_ps = f.paraphrase_prompts[1:]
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


def _train_step_and_capture_key(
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
                if capture_keys and layer_idx not in captured_k:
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


@torch.no_grad()
def _sherman_morrison_update(c_inv: torch.Tensor, k: torch.Tensor, weight: float = 0.05) -> None:
    """In-place rank-1 update: (C + w k k^T)^{-1} = C^{-1} - w (C^{-1} k)(C^{-1} k)^T / (1 + w k^T C^{-1} k)."""
    u = c_inv @ k
    denom = 1.0 + weight * float((k @ u).item())
    if denom > 1e-6:
        c_inv.addr_(u, u, alpha=-(weight / denom))


def run_model_scale(
    label: str,
    model_name: str,
    cache_dir: Path,
    all_cf: list[FactExample],
    layers: list[int],
    device: torch.device,
) -> dict[str, list[dict]]:
    print(f"\n================ B=100 Continual LoRA Stress Test: {label} ================", flush=True)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_100 = _select_100_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=42)
    print(f"Selected {len(facts_100)} unseen missed facts + {len(splits.regression)} regression facts.", flush=True)

    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv: dict[int, torch.Tensor] = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        scale = float(torch.diag(ci).mean().item())
        base_c_inv[l] = (ci / max(scale, 1e-6)).to(device)

    model, tok = load_model_and_tokenizer(model_name, device)
    for p in model.parameters():
        p.requires_grad_(False)

    checkpoints = [1, 10, 25, 50, 75, 100]
    results: dict[str, list[dict]] = {}

    print(f"\n{'Method':<24} | {'B':>3} | {'Acc':>7} | {'ClnPara':>7} | {'Reg/100':>7}")
    print("-" * 60)

    for method in ("lora_unconstrained_5s", "lora_c_inv_5s", "lora_c_inv_online_5s"):
        torch.manual_seed(42)
        if method == "lora_unconstrained_5s":
            op_mats = None
            online = False
        elif method == "lora_c_inv_5s":
            op_mats = base_c_inv
            online = False
        else:
            op_mats = {l: m.clone() for l, m in base_c_inv.items()}
            online = True

        accumulated: list[dict[int, torch.Tensor]] = []
        rows: list[dict] = []
        try:
            for i, fact in enumerate(facts_100, start=1):
                dw, keys = _train_step_and_capture_key(
                    model, tok, fact, layers, device, op_mats=op_mats, steps=5, lr=5e-3, capture_keys=online
                )
                applied = apply_weight_deltas(model, dw, max_norm_ratio=None)
                accumulated.append(applied)
                if online and op_mats is not None:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)

                if i in checkpoints:
                    res = _eval_checkpoint(model, tok, facts_100[:i], splits.regression, device)
                    rows.append(res)
                    print(
                        f"{method:<24} | {i:>3d} | {res['acc']*100:>6.1f}% | "
                        f"{res['clean_para']*100:>6.1f}% | {res['regs']:>7d}",
                        flush=True,
                    )
        finally:
            for applied in reversed(accumulated):
                revert_weight_deltas(model, applied)
            if online and op_mats is not None:
                del op_mats
                _free()
        results[method] = rows

    del model, tok, base_c_inv
    _free()
    return results


def main() -> None:
    device = get_device()
    layers = [6, 7, 8, 9, 10]
    all_cf = load_counterfact(max_examples=None)

    out: dict[str, dict] = {}
    for label, model_name, cdir in [
        ("llama3.2_3b", "unsloth/Llama-3.2-3B", Path("cache/qwen7b_llama3b")),
        ("gemma2_2b", "unsloth/gemma-2-2b", Path("cache/qwen7b_gemma2b")),
    ]:
        out[label] = run_model_scale(label, model_name, cdir, all_cf, layers, device)
        Path("results/cov_lora_scale100.json").write_text(json.dumps(out, indent=2))

    print("\nSaved full B=100 results to results/cov_lora_scale100.json")


if __name__ == "__main__":
    main()
