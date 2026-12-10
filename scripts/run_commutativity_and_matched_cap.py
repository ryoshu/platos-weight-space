"""Two reviewer-driven experiments on Llama-3.2-3B:
  Part 1: Matched 3% Frobenius norm cap across ALL B = 100 baselines
          (Standard LoRA, EWC, KL-LoRA, Online C^{-1}-LoRA)
  Part 2: Path Dependence / Non-Commutativity (Holonomy test):
          Apply the EXACT same B = 50 facts in 3 orderings (forward, reversed, random)
          and measure weight-space divergence, functional JS/KL divergence, and per-fact agreement.
"""

from __future__ import annotations

import gc
import json
import math
import random
import statistics
import time
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.activations import find_last_subject_token_idx, get_device, load_model_and_tokenizer
from src.data import FactExample, RecallStat, first_target_token_id, load_counterfact, load_splits, score_fact_recall
from src.edit import apply_weight_deltas, prepare_covariance_op, sherman_morrison_update, strip_distractor_prefix
from src.eval import eval_prompt_recall


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _select_missed_facts(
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
def _prepare_kl_anchors(model, tokenizer, device: torch.device, n_anchors: int = 16, seq_len: int = 48):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [row["text"].strip() for row in ds if len(row["text"].strip()) > 80][:n_anchors]
    anchors = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).to(device)
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        anchors.append((enc, F.softmax(logits, dim=-1).detach()))
    return anchors


def _train_fact_lora(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None = None,
    fisher_mats: dict[int, torch.Tensor] | None = None,
    ewc_lambda: float = 1e-2,
    kl_anchors=None,
    kl_lambda: float = 2.0,
    steps: int = 5,
    lr: float = 5e-3,
    capture_keys: bool = False,
    step_offset: int = 0,
    fact_seed: int | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    # Seed LoRA init per fact_id so order-invariance tests path dependence, not RNG differences!
    if fact_seed is not None:
        torch.manual_seed(fact_seed)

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
        for s in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)

            if fisher_mats is not None:
                ewc_pen = torch.tensor(0.0, device=device)
                for l in layers:
                    b2 = lora_b[l].pow(2).squeeze(1)
                    a2 = lora_a[l].pow(2).squeeze(0)
                    ewc_pen = ewc_pen + (b2 @ (fisher_mats[l] @ a2))
                loss = loss + 0.5 * ewc_lambda * ewc_pen

            if kl_anchors is not None:
                anc_enc, anc_probs = kl_anchors[(step_offset + s) % len(kl_anchors)]
                anc_logits = model(**anc_enc, use_cache=False).logits[:, -1, :].float()
                loss = loss + kl_lambda * F.kl_div(F.log_softmax(anc_logits, dim=-1), anc_probs, reduction="batchmean")

            loss.backward()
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
def _eval_full_state(
    model,
    tokenizer,
    facts: list[FactExample],
    reg_facts: list[FactExample],
    probe_prompts: list[str],
    device: torch.device,
) -> dict:
    per_fact_ok: list[int] = []
    para_sum = 0.0
    for f in facts:
        ok, _, _ = eval_prompt_recall(model, tokenizer, f.prompt, f.target_true, device)
        per_fact_ok.append(int(ok))
        raw_ps = f.paraphrase_prompts[1:]
        clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
        p_hits = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps)
        para_sum += p_hits / max(len(clean_ps), 1)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32, desc="Reg")
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    reg_top1 = [reg_stats[f.case_id].predicted_token for f in reg_facts]

    # Next-token probability distributions on held-out probe prompts for functional JS/KL divergence
    probe_probs = []
    for p in probe_prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=64).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        probe_probs.append(F.softmax(logits, dim=-1).cpu())
    probe_probs_t = torch.stack(probe_probs, dim=0)  # (M, V)

    n = len(facts)
    return {
        "acc": sum(per_fact_ok) / n,
        "clean_para": para_sum / n,
        "regs": regs,
        "per_fact_ok": per_fact_ok,
        "reg_top1": reg_top1,
        "probe_probs": probe_probs_t,
    }


def _js_and_kl(p: torch.Tensor, q: torch.Tensor) -> tuple[float, float]:
    eps = 1e-10
    p_c = p.clamp_min(eps)
    q_c = q.clamp_min(eps)
    m = 0.5 * (p_c + q_c)
    kl_pq = (p_c * (p_c.log() - q_c.log())).sum(dim=-1).mean().item()
    js = (0.5 * (p_c * (p_c.log() - m.log())).sum(dim=-1) + 0.5 * (q_c * (q_c.log() - m.log())).sum(dim=-1)).mean().item()
    return float(js), float(kl_pq)


def main() -> None:
    device = get_device()
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]

    all_cf = load_counterfact(max_examples=None)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_100 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=42)

    model, tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in model.parameters():
        p.requires_grad_(False)

    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    # Load cached operators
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

    fisher_dev = {l: torch.load(cache_dir / "fisher" / f"fisher_L{l}.pt", map_location="cpu", weights_only=True).to(device) for l in layers}
    kl_anchors = _prepare_kl_anchors(model, tok, device, n_anchors=16)

    # =========================================================================
    # PART 1: Matched 3% Norm Cap Fairness Check (B = 100)
    # =========================================================================
    print("\n================ PART 1: Matched 3% Norm Cap (B = 100, Llama-3.2-3B) ================", flush=True)
    part1_results: dict[str, dict] = {}
    print(f"{'Method (all cap=0.03)':<26} | {'B=100 Acc':>9} | {'ClnPara':>8} | {'Reg/100':>7} | {'EditSec':>7}")
    print("-" * 68)

    for method in ("lora_unconstrained_cap_5s", "lora_ewc_cap_5s", "lora_kl_cap_5s", "lora_c_inv_onl_cap_5s"):
        torch.manual_seed(42)
        op_mats = {l: m.clone() for l, m in base_c_inv.items()} if "c_inv" in method else None
        f_mats = fisher_dev if "ewc" in method else None
        anchors = kl_anchors if "kl" in method else None
        online = "onl" in method

        t0 = time.perf_counter()
        try:
            for i, fact in enumerate(facts_100, start=1):
                dw, keys = _train_fact_lora(
                    model, tok, fact, layers, device,
                    op_mats=op_mats, fisher_mats=f_mats, kl_anchors=anchors,
                    steps=5, lr=5e-3, capture_keys=online, step_offset=i * 5,
                )
                apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                if online and op_mats is not None:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)
            edit_sec = time.perf_counter() - t0

            # Evaluate on all 100 edited facts + 100 regressions
            can_hits = 0
            para_sum = 0.0
            for f in facts_100:
                ok, _, _ = eval_prompt_recall(model, tok, f.prompt, f.target_true, device)
                can_hits += int(ok)
                clean_ps = [strip_distractor_prefix(p, f.subject) for p in f.paraphrase_prompts[1:]]
                para_sum += sum(int(eval_prompt_recall(model, tok, p, f.target_true, device)[0]) for p in clean_ps) / max(len(clean_ps), 1)
            reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
            regs = sum(1 for s in reg_stats.values() if not s.recalled)

            part1_results[method] = {
                "acc": can_hits / 100.0,
                "clean_para": para_sum / 100.0,
                "regs": regs,
                "edit_sec": round(edit_sec, 1),
            }
            print(
                f"{method:<26} | {can_hits:>8.1f}% | {para_sum:>7.1f}% | {regs:>7d} | {edit_sec:>6.1f}s",
                flush=True,
            )
        finally:
            restore_orig()
            if online and op_mats is not None:
                del op_mats
            _free()

    # =========================================================================
    # PART 2: Path Dependence / Non-Commutativity (Holonomy Test, B = 50, 3 Orders)
    # =========================================================================
    print("\n================ PART 2: Path Dependence / Commutativity (B = 50, 3 Orders) ================", flush=True)
    facts_50 = facts_100[:50]
    order_fwd = list(range(50))
    order_rev = list(reversed(order_fwd))
    order_shuf = list(order_fwd)
    random.Random(123).shuffle(order_shuf)
    orders = [("forward", order_fwd), ("reversed", order_rev), ("shuffled", order_shuf)]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_probes = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 120][:16]
    probe_prompts = wt_probes + [f.prompt for f in splits.regression[:32]]

    part2_results: dict[str, dict] = {}
    print(
        f"{'Method (all cap=0.03)':<24} | {'Acc (mean±sd)':>13} | {'Reg (mean±sd)':>13} | "
        f"{'FactAgree':>9} | {'UnrelTop1':>9} | {'JS Div':>8} | {'Rel dW Diff':>11}"
    )
    print("-" * 102)

    for method in ("lora_unconstrained_cap", "lora_nullspace_cap", "lora_c_inv_onl_cap"):
        run_states = []
        run_dws = []

        for ord_name, perm in orders:
            op_mats = None
            online = False
            if method == "lora_nullspace_cap":
                op_mats = null_mats
            elif method == "lora_c_inv_onl_cap":
                op_mats = {l: m.clone() for l, m in base_c_inv.items()}
                online = True

            try:
                for idx_in_50 in perm:
                    fact = facts_50[idx_in_50]
                    dw, keys = _train_fact_lora(
                        model, tok, fact, layers, device,
                        op_mats=op_mats, steps=5, lr=5e-3,
                        capture_keys=online, fact_seed=1000 + fact.case_id,
                    )
                    apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                    if online and op_mats is not None:
                        for l in layers:
                            if l in keys:
                                sherman_morrison_update(op_mats[l], keys[l], weight=0.05)

                st = _eval_full_state(model, tok, facts_50, splits.regression, probe_prompts, device)
                # Total accumulated weight delta relative to orig_weights
                total_dw = {
                    l: (model.model.layers[l].mlp.down_proj.weight.detach().float().cpu() - orig_weights[l].float())
                    for l in layers
                }
                run_states.append(st)
                run_dws.append(total_dw)
            finally:
                restore_orig()
                if online and op_mats is not None:
                    del op_mats
                _free()

        accs = [s["acc"] * 100 for s in run_states]
        regs = [s["regs"] for s in run_states]
        fact_agrees, top1_agrees, js_vals, kl_vals, dw_diffs = [], [], [], [], []

        for i, j in combinations(range(len(orders)), 2):
            si, sj = run_states[i], run_states[j]
            fact_agrees.append(sum(int(a == b) for a, b in zip(si["per_fact_ok"], sj["per_fact_ok"])) / 50.0)
            top1_agrees.append(sum(int(a == b) for a, b in zip(si["reg_top1"], sj["reg_top1"])) / len(splits.regression))
            js, kl = _js_and_kl(si["probe_probs"], sj["probe_probs"])
            js_vals.append(js)
            kl_vals.append(kl)

            layer_diffs = []
            for l in layers:
                di, dj = run_dws[i][l], run_dws[j][l]
                denom = 0.5 * (float(di.norm().item()) + float(dj.norm().item()))
                layer_diffs.append(float((di - dj).norm().item()) / max(denom, 1e-8))
            dw_diffs.append(statistics.mean(layer_diffs))

        summary = {
            "acc_mean": statistics.mean(accs),
            "acc_std": statistics.stdev(accs),
            "reg_mean": statistics.mean(regs),
            "reg_std": statistics.stdev(regs),
            "fact_agreement": statistics.mean(fact_agrees),
            "unrel_top1_agreement": statistics.mean(top1_agrees),
            "mean_js_div": statistics.mean(js_vals),
            "mean_kl_div": statistics.mean(kl_vals),
            "rel_dw_noncommutativity": statistics.mean(dw_diffs),
            "per_order": [
                {"order": orders[k][0], "acc": run_states[k]["acc"], "clean_para": run_states[k]["clean_para"], "regs": run_states[k]["regs"]}
                for k in range(len(orders))
            ],
        }
        part2_results[method] = summary
        print(
            f"{method:<24} | {summary['acc_mean']:5.1f}±{summary['acc_std']:4.1f}% | "
            f"{summary['reg_mean']:5.1f}±{summary['reg_std']:4.1f}  | "
            f"{summary['fact_agreement']*100:>8.1f}% | {summary['unrel_top1_agreement']*100:>8.1f}% | "
            f"{summary['mean_js_div']:>8.4f} | {summary['rel_dw_noncommutativity']:>11.3f}",
            flush=True,
        )

    out_path = Path("results/commutativity_and_matched_cap.json")
    out_path.write_text(json.dumps({"part1_matched_cap_b100": part1_results, "part2_commutativity_b50": part2_results}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
