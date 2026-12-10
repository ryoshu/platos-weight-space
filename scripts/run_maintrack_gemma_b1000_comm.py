"""Main-Track Experiment 2: Replicate BOTH 3-Order Commutativity (B=50) AND B=1,000 + Post-SFT
Edits Decay on a SECOND architecture (unsloth/gemma-2-2b, layers 6-10).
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


def _select_missed_facts(all_cf: list[FactExample], recall_path: Path, exclude_ids: set[int], n: int, seed: int = 42) -> list[FactExample]:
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
    nll_sum, tok_sum = 0.0, 0
    for ids in ppl_chunks:
        inp = ids.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = inp.shape[1] - 1
        nll_sum += float(out.loss.item()) * n_tok
        tok_sum += n_tok
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


def _train_fact_lora(
    model,
    tokenizer,
    fact: FactExample,
    layers: list[int],
    device: torch.device,
    op_mats=None,
    steps: int = 5,
    lr: float = 5e-3,
    capture_keys: bool = False,
    fact_seed: int | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    if fact_seed is not None:
        torch.manual_seed(fact_seed)
    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    lora_a, lora_b, captured_k, handles = {}, {}, {}, []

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
                return out + ((x @ a_eff.T) @ pb.T).to(out.dtype)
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

    with torch.no_grad():
        deltas = {
            l: (lora_b[l].detach() @ ((lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach())).cpu()
            for l in layers
        }
    return deltas, captured_k


def _run_downstream_sft(model, sft_chunks: list[torch.Tensor], layers: list[int], device: torch.device, steps: int = 50, rank: int = 8, lr: float = 2e-4) -> None:
    lora_a, lora_b, handles = {}, {}, []
    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b

        def make_hook(pa, pb):
            def h(_m, inp, out):
                return out + ((inp[0].float() @ pa.T) @ pb.T).to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        for s in range(steps):
            opt.zero_grad()
            inp = sft_chunks[s % len(sft_chunks)].to(device)
            model(input_ids=inp, labels=inp, use_cache=False).loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        deltas = {l: (lora_b[l].detach() @ lora_a[l].detach()).cpu() for l in layers}
    apply_weight_deltas(model, deltas, max_norm_ratio=None)


def _js_div(p: torch.Tensor, q: torch.Tensor) -> float:
    eps = 1e-10
    pc, qc = p.clamp_min(eps), q.clamp_min(eps)
    m = 0.5 * (pc + qc)
    return float((0.5 * (pc * (pc.log() - m.log())).sum(dim=-1) + 0.5 * (qc * (qc.log() - m.log())).sum(dim=-1)).mean().item())


@torch.no_grad()
def _score_subset(model, tok, facts: list[FactExample], device: torch.device) -> tuple[float, float]:
    can_hits, para_sum = 0, 0.0
    for f in facts:
        ok, _, _ = eval_prompt_recall(model, tok, f.prompt, f.target_true, device)
        can_hits += int(ok)
        clean_ps = [strip_distractor_prefix(p, f.subject) for p in f.paraphrase_prompts[1:]]
        para_sum += sum(int(eval_prompt_recall(model, tok, p, f.target_true, device)[0]) for p in clean_ps) / max(len(clean_ps), 1)
    n = max(len(facts), 1)
    return can_hits / n, para_sum / n


def main() -> None:
    device = get_device()
    cache_dir = Path("cache/qwen7b_gemma2b")
    layers = [6, 7, 8, 9, 10]
    out_path = Path("results/maintrack_gemma_b1000_comm.json")

    all_cf = load_counterfact(max_examples=None)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_1000 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=1000, seed=42)

    model, tok = load_model_and_tokenizer("unsloth/gemma-2-2b", device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    val_texts = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 200][:16]
    ppl_chunks = [tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"] for t in val_texts]

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_texts = [r["text"].strip() for r in wt_train if len(r["text"].strip()) > 200][:50]
    sft_chunks = [tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"] for t in train_texts]

    base_ppl = _eval_wikitext_ppl(model, ppl_chunks, device)
    print(f"Unedited Gemma-2-2B WikiText-2 PPL: {base_ppl:.2f}", flush=True)

    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv, null_mats = {}, {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        base_c_inv[l] = (ci / max(float(torch.diag(ci).mean().item()), 1e-6)).to(device)
        proj = prepare_covariance_op(covs[l], layer=l, mode="alphaedit", nullspace_ratio=1e-2, cache_dir=cache_dir / "cov_ops").projector
        assert proj is not None
        null_mats[l] = proj.to(device)

    results: dict = {"base_wikitext_ppl": round(base_ppl, 2)}

    # =========================================================================
    # PART A: 3-Order Commutativity on Gemma-2-2B (B = 50, matched cap = 0.03)
    # =========================================================================
    print("\n================ Gemma-2-2B Part A: 3-Order Commutativity (B=50) ================", flush=True)
    facts_50 = facts_1000[:50]
    order_fwd = list(range(50))
    order_rev = list(reversed(order_fwd))
    order_shuf = list(order_fwd)
    random.Random(123).shuffle(order_shuf)
    orders = [("forward", order_fwd), ("reversed", order_rev), ("shuffled", order_shuf)]
    probe_prompts = val_texts + [f.prompt for f in splits.regression[:32]]

    comm_out = {}
    for method in ("lora_unconstrained_cap", "lora_nullspace_cap", "lora_c_inv_onl_cap"):
        run_states, run_dws = [], []
        for _, perm in orders:
            op_mats = null_mats if method == "lora_nullspace_cap" else ({l: m.clone() for l, m in base_c_inv.items()} if method == "lora_c_inv_onl_cap" else None)
            online = method == "lora_c_inv_onl_cap"
            try:
                for idx_50 in perm:
                    fact = facts_50[idx_50]
                    dw, keys = _train_fact_lora(model, tok, fact, layers, device, op_mats=op_mats, steps=5, lr=5e-3, capture_keys=online, fact_seed=1000 + fact.case_id)
                    apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                    if online and op_mats is not None:
                        for l in layers:
                            if l in keys:
                                sherman_morrison_update(op_mats[l], keys[l], weight=0.05)

                per_ok = [int(eval_prompt_recall(model, tok, f.prompt, f.target_true, device)[0]) for f in facts_50]
                reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
                regs = sum(1 for s in reg_stats.values() if not s.recalled)
                reg_top1 = [reg_stats[f.case_id].predicted_token for f in splits.regression]
                probs = []
                with torch.no_grad():
                    for p in probe_prompts:
                        enc = tok(p, return_tensors="pt", truncation=True, max_length=64).to(device)
                        probs.append(F.softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1).cpu())
                total_dw = {l: (model.model.layers[l].mlp.down_proj.weight.detach().float().cpu() - orig_weights[l].float()) for l in layers}
                run_states.append({"acc": sum(per_ok) / 50.0, "regs": regs, "per_ok": per_ok, "reg_top1": reg_top1, "probs": torch.stack(probs, dim=0)})
                run_dws.append(total_dw)
            finally:
                restore_orig()
                if online and op_mats is not None:
                    del op_mats
                _free()

        accs = [s["acc"] * 100 for s in run_states]
        regs = [s["regs"] for s in run_states]
        f_ag, t_ag, js_v, dw_v = [], [], [], []
        for i, j in combinations(range(3), 2):
            si, sj = run_states[i], run_states[j]
            f_ag.append(sum(int(a == b) for a, b in zip(si["per_ok"], sj["per_ok"])) / 50.0)
            t_ag.append(sum(int(a == b) for a, b in zip(si["reg_top1"], sj["reg_top1"])) / len(splits.regression))
            js_v.append(_js_div(si["probs"], sj["probs"]))
            dw_v.append(statistics.mean(float((run_dws[i][l] - run_dws[j][l]).norm().item()) / max(0.5 * (float(run_dws[i][l].norm().item()) + float(run_dws[j][l].norm().item())), 1e-8) for l in layers))

        comm_out[method] = {
            "acc_mean": statistics.mean(accs), "acc_std": statistics.stdev(accs),
            "reg_mean": statistics.mean(regs), "reg_std": statistics.stdev(regs),
            "fact_agreement": statistics.mean(f_ag), "unrel_top1_agreement": statistics.mean(t_ag),
            "mean_js_div": statistics.mean(js_v), "rel_dw_noncommutativity": statistics.mean(dw_v),
        }
        print(f"{method:<24} | Acc:{comm_out[method]['acc_mean']:5.1f}±{comm_out[method]['acc_std']:4.1f}% | Reg:{comm_out[method]['reg_mean']:5.1f}±{comm_out[method]['reg_std']:4.1f} | FAg:{comm_out[method]['fact_agreement']*100:5.1f}% | JS:{comm_out[method]['mean_js_div']:.4f}", flush=True)

    results["commutativity_b50"] = comm_out
    out_path.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # PART B: B = 1,000 + Post-SFT Edits Decay on Gemma-2-2B
    # =========================================================================
    print("\n================ Gemma-2-2B Part B: B = 1,000 + Post-SFT ================", flush=True)
    checkpoints = [1, 50, 100, 250, 500, 750, 1000]
    b1000_out = {}

    for method in ("lora_nullspace_cap_5s", "lora_c_inv_onl_cap_5s"):
        torch.manual_seed(42)
        op_mats = null_mats if method == "lora_nullspace_cap_5s" else {l: m.clone() for l, m in base_c_inv.items()}
        online = method == "lora_c_inv_onl_cap_5s"
        rows, edit_sec = [], 0.0
        post_sft = {}
        try:
            for i, fact in enumerate(facts_1000, start=1):
                t0 = time.perf_counter()
                dw, keys = _train_fact_lora(model, tok, fact, layers, device, op_mats=op_mats, steps=5, lr=5e-3, capture_keys=online)
                apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                if online:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)
                edit_sec += time.perf_counter() - t0
                if i % 50 == 0 and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

                if i in checkpoints:
                    old_acc, old_para = _score_subset(model, tok, facts_1000[: min(50, i)], device)
                    new_acc, _ = (old_acc, old_para) if i <= 50 else _score_subset(model, tok, facts_1000[i - 50 : i], device)
                    reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
                    regs = sum(1 for s in reg_stats.values() if not s.recalled)
                    ppl = _eval_wikitext_ppl(model, ppl_chunks, device)
                    row = {"B": i, "oldest50_acc": old_acc, "oldest50_para": old_para, "latest50_acc": new_acc, "regs": regs, "wikitext_ppl": round(ppl, 2), "edit_sec": round(edit_sec, 1)}
                    rows.append(row)
                    print(f"{method:<24} | {i:>4d} | Old50:{old_acc*100:5.1f}% | New50:{new_acc*100:5.1f}% | Reg:{regs:3d} | PPL:{ppl:6.2f}", flush=True)

            _run_downstream_sft(model, sft_chunks, layers, device, steps=50, rank=8, lr=2e-4)
            old_acc, old_para = _score_subset(model, tok, facts_1000[:50], device)
            new_acc, _ = _score_subset(model, tok, facts_1000[950:], device)
            reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
            regs = sum(1 for s in reg_stats.values() if not s.recalled)
            ppl = _eval_wikitext_ppl(model, ppl_chunks, device)
            post_sft = {"B": 1000, "oldest50_acc": old_acc, "oldest50_para": old_para, "latest50_acc": new_acc, "regs": regs, "wikitext_ppl": round(ppl, 2)}
            print(f"{method + ' (+SFT)':<24} | 1000 | Old50:{old_acc*100:5.1f}% | New50:{new_acc*100:5.1f}% | Reg:{regs:3d} | PPL:{ppl:6.2f}", flush=True)
        finally:
            restore_orig()
            if online:
                del op_mats
            _free()

        b1000_out[method] = {"checkpoints": rows, "post_sft": post_sft, "total_edit_sec": round(edit_sec, 1)}
        results["b1000_and_decay"] = b1000_out
        out_path.write_text(json.dumps(results, indent=2))

    print(f"\nSaved Gemma-2-2B main-track results to {out_path}")


if __name__ == "__main__":
    main()
