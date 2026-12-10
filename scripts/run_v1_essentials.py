"""arXiv v1 Essential Ablations (~7 min on MPS):
  Part A: Static vs. Online C^{-1}-LoRA in 3-Order Commutativity (B=50, Llama-3.2-3B & Gemma-2-2B)
  Part B: Static C^{-1}-LoRA 3-Seed Matched-Cap B=100 (Llama-3.2-3B & Gemma-2-2B)
  Part C: Full Multi-Token Answer Generation Evaluation (max_new_tokens=10 greedy exact prefix match)
          on B=100 CounterFact and B=100 ZsRE (Llama-3.2-3B)
"""

from __future__ import annotations

import gc
import json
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


def _select_missed_facts(all_cf: list[FactExample], recall_path: Path, exclude_ids: set[int], n: int, seed: int) -> list[FactExample]:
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


@torch.no_grad()
def _eval_full_answer_match(model, tokenizer, prompt: str, target_true: str, device: torch.device, max_new_tokens: int = 10) -> bool:
    """Greedy multi-token generation exact prefix match against full `target_true` string."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    prompt_len = enc["input_ids"].shape[1]
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_text = tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()
    return gen_text.lower().startswith(target_true.strip().lower())


def _train_fact_lora(
    model,
    tokenizer,
    prompt: str,
    subject: str | None,
    target_str: str,
    layers: list[int],
    device: torch.device,
    op_mats=None,
    kl_anchors=None,
    steps: int = 5,
    lr: float = 5e-3,
    kl_lambda: float = 2.0,
    capture_keys: bool = False,
    step_offset: int = 0,
    fact_seed: int | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    if fact_seed is not None:
        torch.manual_seed(fact_seed)
    tid = first_target_token_id(tokenizer, target_str)
    pos = find_last_subject_token_idx(tokenizer, prompt, subject) if subject is not None else -1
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
                if capture_keys and layer_idx not in captured_k:
                    k_idx = (x.shape[1] - 1) if pos == -1 else min(pos, x.shape[1] - 1)
                    captured_k[layer_idx] = x[0, k_idx, :].detach().clone()
                a_eff = (pa @ pm) if pm is not None else pa
                return out + ((x @ a_eff.T) @ pb.T).to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    try:
        for s in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)
            if kl_anchors is not None:
                anc_enc, anc_probs = kl_anchors[(step_offset + s) % len(kl_anchors)]
                anc_logits = model(**anc_enc, use_cache=False).logits[:, -1, :].float()
                loss = loss + kl_lambda * F.kl_div(F.log_softmax(anc_logits, dim=-1), anc_probs, reduction="batchmean")
            loss.backward()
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


def _load_zsre_missed(model, tokenizer, device: torch.device, n: int = 100, seed: int = 42) -> list[dict]:
    ds = load_dataset("wangzn2001/zsre", split="validation")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    selected = []
    for idx in idxs:
        if len(selected) >= n:
            break
        row = ds[idx]
        q = str(row.get("input", "")).strip()
        outs = row.get("output", [])
        if not q or not outs or not outs[0].get("answer"):
            continue
        ans = str(outs[0]["answer"]).strip()
        rephrases = [r.strip() for r in row.get("rephrases", []) if isinstance(r, str) and r.strip() and r.strip() != q]
        if not rephrases:
            continue
        prompt = f"Question: {q}\nAnswer:"
        ok, _, _ = eval_prompt_recall(model, tokenizer, prompt, ans, device)
        if not ok:
            selected.append({"prompt": prompt, "rephrase": f"Question: {rephrases[0]}\nAnswer:", "answer": ans})
    return selected


def run_static_ablations_for_model(label: str, model_name: str, cache_dir: Path, all_cf: list[FactExample], layers: list[int], device: torch.device, do_full_answer: bool = False) -> dict:
    print(f"\n================ Static C^-1 Ablation: {label} ================", flush=True)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}

    model, tok = load_model_and_tokenizer(model_name, device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        base_c_inv[l] = (ci / max(float(torch.diag(ci).mean().item()), 1e-6)).to(device)

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    val_texts = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 120][:16]
    probe_prompts = val_texts + [f.prompt for f in splits.regression[:32]]

    # Part A: Static C^-1 3-order commutativity (B=50)
    facts_50 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=50, seed=42)
    order_fwd = list(range(50))
    order_rev = list(reversed(order_fwd))
    order_shuf = list(order_fwd)
    random.Random(123).shuffle(order_shuf)
    orders = [("forward", order_fwd), ("reversed", order_rev), ("shuffled", order_shuf)]

    run_states, run_dws = [], []
    for _, perm in orders:
        try:
            for idx_50 in perm:
                fact = facts_50[idx_50]
                dw, _ = _train_fact_lora(model, tok, fact.prompt, fact.subject, fact.target_true, layers, device, op_mats=base_c_inv, steps=5, lr=5e-3, fact_seed=1000 + fact.case_id)
                apply_weight_deltas(model, dw, max_norm_ratio=0.03)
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
            _free()

    accs = [s["acc"] * 100 for s in run_states]
    regs_l = [s["regs"] for s in run_states]
    f_ag, t_ag, js_v, dw_v = [], [], [], []
    for i, j in combinations(range(3), 2):
        si, sj = run_states[i], run_states[j]
        f_ag.append(sum(int(a == b) for a, b in zip(si["per_ok"], sj["per_ok"])) / 50.0)
        t_ag.append(sum(int(a == b) for a, b in zip(si["reg_top1"], sj["reg_top1"])) / len(splits.regression))
        js_v.append(_js_div(si["probs"], sj["probs"]))
        dw_v.append(statistics.mean(float((run_dws[i][l] - run_dws[j][l]).norm().item()) / max(0.5 * (float(run_dws[i][l].norm().item()) + float(run_dws[j][l].norm().item())), 1e-8) for l in layers))

    static_comm = {
        "acc_mean": statistics.mean(accs), "acc_std": statistics.stdev(accs),
        "reg_mean": statistics.mean(regs_l), "reg_std": statistics.stdev(regs_l),
        "fact_agreement": statistics.mean(f_ag), "unrel_top1_agreement": statistics.mean(t_ag),
        "mean_js_div": statistics.mean(js_v), "rel_dw_noncommutativity": statistics.mean(dw_v),
    }
    print(f"Static C^-1 Comm ({label}): Acc:{static_comm['acc_mean']:.1f}±{static_comm['acc_std']:.1f}% | Reg:{static_comm['reg_mean']:.1f}±{static_comm['reg_std']:.1f} | FAg:{static_comm['fact_agreement']*100:.1f}% | Top1:{static_comm['unrel_top1_agreement']*100:.1f}% | JS:{static_comm['mean_js_div']:.4f}", flush=True)

    # Part B: Static C^-1 3-seed matched-cap B=100
    seed_runs = []
    for seed in (42, 43, 44):
        facts_100 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=seed)
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        try:
            for fact in facts_100:
                dw, _ = _train_fact_lora(model, tok, fact.prompt, fact.subject, fact.target_true, layers, device, op_mats=base_c_inv, steps=5, lr=5e-3)
                apply_weight_deltas(model, dw, max_norm_ratio=0.03)
            edit_sec = time.perf_counter() - t0
            can_hits = sum(int(eval_prompt_recall(model, tok, f.prompt, f.target_true, device)[0]) for f in facts_100)
            para_sum = sum(
                sum(int(eval_prompt_recall(model, tok, strip_distractor_prefix(p, f.subject), f.target_true, device)[0]) for p in f.paraphrase_prompts[1:]) / max(len(f.paraphrase_prompts[1:]), 1)
                for f in facts_100
            )
            reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
            regs = sum(1 for s in reg_stats.values() if not s.recalled)
            seed_runs.append({"seed": seed, "acc": can_hits / 100.0, "clean_para": para_sum / 100.0, "regs": regs, "edit_sec": round(edit_sec, 1)})
        finally:
            restore_orig()
            _free()

    static_b100 = {
        "acc_mean": statistics.mean(r["acc"] * 100 for r in seed_runs), "acc_std": statistics.stdev(r["acc"] * 100 for r in seed_runs),
        "para_mean": statistics.mean(r["clean_para"] * 100 for r in seed_runs), "para_std": statistics.stdev(r["clean_para"] * 100 for r in seed_runs),
        "reg_mean": statistics.mean(r["regs"] for r in seed_runs), "reg_std": statistics.stdev(r["regs"] for r in seed_runs),
        "sec_mean": statistics.mean(r["edit_sec"] for r in seed_runs),
        "seeds": seed_runs,
    }
    print(f"Static C^-1 B=100 ({label}): Acc:{static_b100['acc_mean']:.1f}±{static_b100['acc_std']:.1f}% | Para:{static_b100['para_mean']:.1f}±{static_b100['para_std']:.1f}% | Reg:{static_b100['reg_mean']:.1f}±{static_b100['reg_std']:.1f}", flush=True)

    full_ans_res = {}
    if do_full_answer:
        print("\n================ Part C: Full Multi-Token Answer Eval (B=100 CF & ZsRE) ================", flush=True)
        kl_anchors = _prepare_kl_anchors(model, tok, device, n_anchors=16)
        cf_100 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=42)
        zsre_100 = _load_zsre_missed(model, tok, device, n=100, seed=42)

        for bench_name, items in [("counterfact_b100", cf_100), ("zsre_b100", zsre_100)]:
            bench_res = {}
            for method in ("lora_unconstrained_cap", "lora_kl_cap", "lora_c_inv_static_cap", "lora_c_inv_onl_cap"):
                torch.manual_seed(42)
                op_mats = {l: m.clone() for l, m in base_c_inv.items()} if "c_inv" in method else None
                anchors = kl_anchors if "kl" in method else None
                online = "onl" in method
                try:
                    for i, it in enumerate(items, start=1):
                        if bench_name == "counterfact_b100":
                            p, s, t = it.prompt, it.subject, it.target_true
                        else:
                            p, s, t = it["prompt"], None, it["answer"]
                        dw, keys = _train_fact_lora(model, tok, p, s, t, layers, device, op_mats=op_mats, kl_anchors=anchors, steps=5, lr=5e-3, capture_keys=online, step_offset=i * 5)
                        apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                        if online and op_mats is not None:
                            for l in layers:
                                if l in keys:
                                    sherman_morrison_update(op_mats[l], keys[l], weight=0.05)

                    ft_hits, full_hits = 0, 0
                    for it in items:
                        p = it.prompt if bench_name == "counterfact_b100" else it["prompt"]
                        t = it.target_true if bench_name == "counterfact_b100" else it["answer"]
                        ft_hits += int(eval_prompt_recall(model, tok, p, t, device)[0])
                        full_hits += int(_eval_full_answer_match(model, tok, p, t, device, max_new_tokens=10))
                    bench_res[method] = {"first_token_acc": ft_hits / 100.0, "full_answer_em": full_hits / 100.0}
                    print(f"{bench_name:<18} | {method:<24} | 1st-Tok: {ft_hits:5.1f}% | Full-Ans EM: {full_hits:5.1f}%", flush=True)
                finally:
                    restore_orig()
                    if online and op_mats is not None:
                        del op_mats
                    _free()
            full_ans_res[bench_name] = bench_res

    del model, tok, base_c_inv, orig_weights
    _free()
    return {"static_commutativity_b50": static_comm, "static_b100_3seed": static_b100, "full_answer_eval": full_ans_res}


def main() -> None:
    device = get_device()
    layers = [6, 7, 8, 9, 10]
    all_cf = load_counterfact(max_examples=None)

    out = {}
    out["llama3.2_3b"] = run_static_ablations_for_model("llama3.2_3b", "unsloth/Llama-3.2-3B", Path("cache/qwen7b_llama3b"), all_cf, layers, device, do_full_answer=True)
    Path("results/v1_essentials.json").write_text(json.dumps(out, indent=2))

    out["gemma2_2b"] = run_static_ablations_for_model("gemma2_2b", "unsloth/gemma-2-2b", Path("cache/qwen7b_gemma2b"), all_cf, layers, device, do_full_answer=False)
    Path("results/v1_essentials.json").write_text(json.dumps(out, indent=2))
    print("\nSaved v1 essentials to results/v1_essentials.json")


if __name__ == "__main__":
    main()
