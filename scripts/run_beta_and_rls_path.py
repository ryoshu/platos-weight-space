"""Prior-Art Review Experiments (Llama-3.2-3B, B=50, 3 Orderings: forward, reversed, shuffled):
  Part 1: Covariance Exponent Family P_beta = (C + lambda I)^{-beta} for beta in {0, 0.25, 0.5, 0.75, 1.0}
          Spans Standard LoRA (0.0), Whitening / VR-WhitenLoRA (0.5), and Inverse-Cov / OWM (1.0).
  Part 2: RLSEdit-style Cumulative Recursive Least-Squares: Frozen Keys k_i(W_0) vs. Dynamic Keys k_i(W_{t-1})
          Directly decomposes path dependence into representation drift vs. learning operator.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.activations import find_last_subject_token_idx, get_device, load_model_and_tokenizer
from src.data import FactExample, RecallStat, first_target_token_id, load_counterfact, load_splits, score_fact_recall
from src.edit import apply_weight_deltas, prepare_covariance_op, sherman_morrison_update
from src.eval import eval_prompt_recall


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _select_missed_facts(all_cf: list[FactExample], recall_path: Path, exclude_ids: set[int], n: int = 50, seed: int = 42) -> list[FactExample]:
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


def _js_div(p: torch.Tensor, q: torch.Tensor) -> float:
    eps = 1e-10
    pc, qc = p.clamp_min(eps), q.clamp_min(eps)
    m = 0.5 * (pc + qc)
    return float((0.5 * (pc * (pc.log() - m.log())).sum(dim=-1) + 0.5 * (qc * (qc.log() - m.log())).sum(dim=-1)).mean().item())


def _train_fact_lora(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    op_mats=None,
    steps: int = 5,
    lr: float = 5e-3,
    fact_seed: int = 42,
) -> dict[int, torch.Tensor]:
    torch.manual_seed(fact_seed)
    tid = first_target_token_id(tokenizer, fact.target_true)
    lora_a, lora_b, handles = {}, {}, []
    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                a_eff = (pa @ pm) if pm is not None else pa
                return out + ((x @ a_eff.T) @ pb.T).to(out.dtype)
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

    with torch.no_grad():
        return {
            l: (lora_b[l].detach() @ ((lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach())).cpu()
            for l in layers
        }


@torch.no_grad()
def _extract_keys_single(model, tokenizer, fact: FactExample, layers: list[int], device: torch.device) -> dict[int, torch.Tensor]:
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    keys = {}
    handles = []
    for l in layers:
        def make_h(layer_idx):
            def h(_m, inp, _o):
                keys[layer_idx] = inp[0][0, pos, :].detach().float().cpu()
            return h
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_h(l)))
    try:
        enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return keys


@torch.no_grad()
def _eval_order_state(model, tok, facts_50, reg_facts, probe_prompts, orig_weights, layers, device) -> tuple[dict, dict]:
    per_ok = [int(eval_prompt_recall(model, tok, f.prompt, f.target_true, device)[0]) for f in facts_50]
    reg_stats = score_fact_recall(model, tok, reg_facts, device, batch_size=32, desc="Reg")
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    reg_top1 = [reg_stats[f.case_id].predicted_token for f in reg_facts]
    probs = []
    for p in probe_prompts:
        enc = tok(p, return_tensors="pt", truncation=True, max_length=64).to(device)
        probs.append(F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1).cpu())
    total_dw = {l: (model.model.layers[l].mlp.down_proj.weight.detach().float().cpu() - orig_weights[l].float()) for l in layers}
    return {"acc": sum(per_ok) / len(facts_50), "regs": regs, "per_ok": per_ok, "reg_top1": reg_top1, "probs": torch.stack(probs, dim=0)}, total_dw


def _summarize_3orders(run_states: list[dict], run_dws: list[dict], layers: list[int], n_reg: int) -> dict:
    accs = [s["acc"] * 100 for s in run_states]
    regs = [s["regs"] for s in run_states]
    f_ag, t_ag, js_v, dw_v = [], [], [], []
    for i, j in combinations(range(3), 2):
        si, sj = run_states[i], run_states[j]
        f_ag.append(sum(int(a == b) for a, b in zip(si["per_ok"], sj["per_ok"])) / len(si["per_ok"]))
        t_ag.append(sum(int(a == b) for a, b in zip(si["reg_top1"], sj["reg_top1"])) / n_reg)
        js_v.append(_js_div(si["probs"], sj["probs"]))
        dw_v.append(
            statistics.mean(
                float((run_dws[i][l] - run_dws[j][l]).norm().item())
                / max(0.5 * (float(run_dws[i][l].norm().item()) + float(run_dws[j][l].norm().item())), 1e-8)
                for l in layers
            )
        )
    return {
        "acc_mean": statistics.mean(accs),
        "acc_std": statistics.stdev(accs),
        "reg_mean": statistics.mean(regs),
        "reg_std": statistics.stdev(regs),
        "fact_agreement": statistics.mean(f_ag),
        "unrel_top1_agreement": statistics.mean(t_ag),
        "mean_js_div": statistics.mean(js_v),
        "rel_dw_noncommutativity": statistics.mean(dw_v),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rls-only", action="store_true", help="Keep existing beta_sweep_b50 and re-run only Part 2 in float64.")
    args = parser.parse_args()

    device = get_device()
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]

    all_cf = load_counterfact(max_examples=None)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_50 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=50, seed=42)

    order_fwd = list(range(50))
    order_rev = list(reversed(order_fwd))
    order_shuf = list(order_fwd)
    random.Random(123).shuffle(order_shuf)
    orders = [("forward", order_fwd), ("reversed", order_rev), ("shuffled", order_shuf)]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_probes = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 120][:16]
    probe_prompts = wt_probes + [f.prompt for f in splits.regression[:32]]

    model, tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    out_path = Path("results/beta_and_rls_path.json")
    if args.rls_only and out_path.exists():
        beta_results = json.loads(out_path.read_text())["beta_sweep_b50"]
        print("Loaded cached Part 1 (beta_sweep_b50) from results/beta_and_rls_path.json.", flush=True)
    else:
        # Eigendecompose C + reg*I once in float32 for the continuous beta family P_beta = (C + reg*I)^{-beta}
        print("Eigendecomposing C + lambda*I across layers 6-10...", flush=True)
        eigs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in layers:
            c = 0.5 * (covs[l].float() + covs[l].float().T)
            reg = 1e-1 * max(float(torch.diag(c).mean().item()), 1e-6)
            evals, evecs = torch.linalg.eigh(c + reg * torch.eye(c.shape[0]))
            eigs[l] = (evals.clamp_min(1e-8), evecs)

        # =========================================================================
        # PART 1: Covariance Exponent Family beta in {0.0, 0.25, 0.5, 0.75, 1.0}
        # =========================================================================
        print("\n================ PART 1: Covariance Exponent Sweep P_beta = (C + reg I)^(-beta) ================", flush=True)
        print(f"{'Beta':<10} | {'Acc (mean±sd)':>13} | {'Reg (mean±sd)':>13} | {'FactAgree':>9} | {'UnrelTop1':>9} | {'JS Div':>8} | {'Rel dW':>7}")
        print("-" * 86)

        beta_results = {}
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            if beta == 0.0:
                op_mats = None
            else:
                op_mats = {}
                for l in layers:
                    evals, evecs = eigs[l]
                    p_mat = (evecs * evals.pow(-beta).unsqueeze(0)) @ evecs.T
                    scale = float(torch.diag(p_mat).mean().item())
                    op_mats[l] = (p_mat / max(scale, 1e-8)).to(device)

            run_states, run_dws = [], []
            for _, perm in orders:
                try:
                    for idx_50 in perm:
                        fact = facts_50[idx_50]
                        dw = _train_fact_lora(model, tok, fact, layers, device, op_mats=op_mats, steps=5, lr=5e-3, fact_seed=1000 + fact.case_id)
                        apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                    st, td = _eval_order_state(model, tok, facts_50, splits.regression, probe_prompts, orig_weights, layers, device)
                    run_states.append(st)
                    run_dws.append(td)
                finally:
                    restore_orig()
                    _free()

            if op_mats is not None:
                del op_mats
                _free()

            s = _summarize_3orders(run_states, run_dws, layers, len(splits.regression))
            beta_results[f"beta_{beta:.2f}"] = s
            print(
                f"{beta:<10.2f} | {s['acc_mean']:5.1f}±{s['acc_std']:4.1f}% | {s['reg_mean']:5.1f}±{s['reg_std']:4.1f}  | "
                f"{s['fact_agreement']*100:>8.1f}% | {s['unrel_top1_agreement']*100:>8.1f}% | "
                f"{s['mean_js_div']:>8.4f} | {s['rel_dw_noncommutativity']:>7.3f}",
                flush=True,
            )

    # =========================================================================
    # PART 2: Simplified RLS Mechanism Probe — Frozen Keys vs. Dynamic Keys
    # Run exact float64 Sherman-Morrison updates on CPU to eliminate float32
    # cancellation in P_inv, and report both float64-shadow and bf16-cast Rel dW.
    # =========================================================================
    print("\n================ PART 2: Simplified RLS Mechanism Probe (Float64) — Frozen vs. Dynamic Keys ================", flush=True)
    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv_f64 = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        base_c_inv_f64[l] = ci.cpu().double()

    # Obtain isolated target shifts v_i^* = W_0 k_i(W_0) + delta_v_i on the UNEDITED model W_0
    print("Precomputing frozen keys k_i(W_0) and target outputs v_i^* for 50 facts...", flush=True)
    frozen_keys_f64: list[dict[int, torch.Tensor]] = []
    target_v_star_f64: list[dict[int, torch.Tensor]] = []
    target_dv_f64: list[dict[int, torch.Tensor]] = []
    for fact in facts_50:
        k0 = _extract_keys_single(model, tok, fact, layers, device)
        dw0 = _train_fact_lora(model, tok, fact, layers, device, op_mats=None, steps=5, lr=5e-3, fact_seed=1000 + fact.case_id)
        v_star, dv_map = {}, {}
        with torch.no_grad():
            for l in layers:
                k0_d = k0[l].cpu().double()
                w0_k = orig_weights[l].double() @ k0_d
                dv = dw0[l].double() @ k0_d
                v_star[l] = w0_k + dv
                dv_map[l] = dv
        frozen_keys_f64.append({l: k0[l].cpu().double() for l in layers})
        target_v_star_f64.append(v_star)
        target_dv_f64.append(dv_map)

    # Exact float64 batch least-squares solve for verification of frozen-key control
    batch_dw_f64: dict[int, torch.Tensor] = {}
    for l in layers:
        P0 = base_c_inv_f64[l] / 0.05
        K = torch.stack([frozen_keys_f64[i][l] for i in range(50)], dim=1)
        DV = torch.stack([target_dv_f64[i][l] for i in range(50)], dim=1)
        PK = P0 @ K
        M = torch.eye(50, dtype=torch.float64) + K.T @ PK
        X = torch.linalg.solve(M, PK.T)
        batch_dw_f64[l] = DV @ X

    def _pair_rel_dw(dw1: dict[int, torch.Tensor], dw2: dict[int, torch.Tensor]) -> float:
        d_sq, n1_sq, n2_sq = 0.0, 0.0, 0.0
        for l in layers:
            a, b = dw1[l].double(), dw2[l].double()
            d_sq += float(((a - b) ** 2).sum().item())
            n1_sq += float((a ** 2).sum().item())
            n2_sq += float((b ** 2).sum().item())
        return (d_sq ** 0.5) / max(0.5 * ((n1_sq ** 0.5) + (n2_sq ** 0.5)), 1e-12)

    rls_results: dict[str, dict] = {}
    print(f"{'RLS Mode':<22} | {'Acc (mean±sd)':>13} | {'Reg (mean±sd)':>13} | {'FactAgree':>9} | {'UnrelTop1':>9} | {'JS Div':>8} | {'dW(f64)':>7} | {'dW(bf16)':>8}")
    print("-" * 109)

    for mode in ("rls_frozen_keys", "rls_dynamic_keys"):
        run_states, run_dws_bf16, run_dws_f64 = [], [], []
        for _, perm in orders:
            p_mats = {l: (base_c_inv_f64[l] / 0.05).clone() for l in layers}
            w_shadow = {l: orig_weights[l].double().clone() for l in layers}
            try:
                for idx_50 in perm:
                    if mode == "rls_frozen_keys":
                        k_cur = frozen_keys_f64[idx_50]
                    else:
                        k_live = _extract_keys_single(model, tok, facts_50[idx_50], layers, device)
                        k_cur = {l: k_live[l].cpu().double() for l in layers}

                    with torch.no_grad():
                        for l in layers:
                            k = k_cur[l]
                            v_t = target_v_star_f64[idx_50][l]
                            pk = p_mats[l] @ k
                            denom = 1.0 + float((k @ pk).item())
                            err = v_t - (w_shadow[l] @ k)
                            w_shadow[l].addr_(err, pk, alpha=(1.0 / denom))
                            p_mats[l].addr_(pk, pk, alpha=-(1.0 / denom))
                            # Sync live model weight (cast to model dtype, e.g. bfloat16)
                            w_mod = model.model.layers[l].mlp.down_proj.weight
                            w_mod.copy_(w_shadow[l].to(device=w_mod.device, dtype=w_mod.dtype))

                st, td_bf16 = _eval_order_state(model, tok, facts_50, splits.regression, probe_prompts, orig_weights, layers, device)
                run_states.append(st)
                run_dws_bf16.append(td_bf16)
                run_dws_f64.append({l: (w_shadow[l] - orig_weights[l].double()) for l in layers})
            finally:
                restore_orig()
                del p_mats, w_shadow
                _free()

        s = _summarize_3orders(run_states, run_dws_bf16, layers, len(splits.regression))
        f64_pair_vals = [_pair_rel_dw(run_dws_f64[i], run_dws_f64[j]) for i, j in combinations(range(len(run_dws_f64)), 2)]
        s["rel_dw_f64_shadow"] = sum(f64_pair_vals) / len(f64_pair_vals)
        s["rel_dw_bf16_cast"] = s["rel_dw_noncommutativity"]
        if mode == "rls_frozen_keys":
            s["max_err_vs_batch_f64"] = max(_pair_rel_dw(dw, batch_dw_f64) for dw in run_dws_f64)
        rls_results[mode] = s
        print(
            f"{mode:<22} | {s['acc_mean']:5.1f}±{s['acc_std']:4.1f}% | {s['reg_mean']:5.1f}±{s['reg_std']:4.1f}  | "
            f"{s['fact_agreement']*100:>8.1f}% | {s['unrel_top1_agreement']*100:>8.1f}% | "
            f"{s['mean_js_div']:>8.4f} | {s['rel_dw_f64_shadow']:>7.4f} | {s['rel_dw_bf16_cast']:>8.4f}",
            flush=True,
        )

    out_path.write_text(json.dumps({"beta_sweep_b50": beta_results, "rls_frozen_vs_dynamic_b50": rls_results}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
