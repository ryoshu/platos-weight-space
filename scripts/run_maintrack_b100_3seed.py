"""Main-Track Experiment 1: 3-Seed Matched-Cap (cap=0.03) B=100 Continual LoRA Benchmark
on BOTH Llama-3.2-3B and Gemma-2-2B.

Compares 5 matched-cap methods across seeds [42, 43, 44] (mean ± std):
  1. lora_unconstrained_cap
  2. lora_ewc_cap
  3. lora_kl_cap
  4. lora_c_inv_onl_cap
  5. lora_kl_c_inv_onl_cap   (Hybrid: KL anchors + Online Sherman-Morrison C^{-1} + 3% cap)
"""

from __future__ import annotations

import gc
import json
import random
import statistics
import time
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
    op_mats=None,
    fisher_mats=None,
    kl_anchors=None,
    steps: int = 5,
    lr: float = 5e-3,
    ewc_lambda: float = 1e-2,
    kl_lambda: float = 2.0,
    capture_keys: bool = False,
    step_offset: int = 0,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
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
        for s in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)

            if fisher_mats is not None:
                ewc_pen = torch.tensor(0.0, device=device)
                for l in layers:
                    ewc_pen = ewc_pen + (lora_b[l].pow(2).squeeze(1) @ (fisher_mats[l] @ lora_a[l].pow(2).squeeze(0)))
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

    with torch.no_grad():
        deltas = {
            l: (lora_b[l].detach() @ ((lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach())).cpu()
            for l in layers
        }
    return deltas, captured_k


def run_model_3seed(label: str, model_name: str, cache_dir: Path, all_cf: list[FactExample], layers: list[int], device: torch.device) -> dict:
    print(f"\n================ 3-Seed Matched-Cap B=100: {label} ================", flush=True)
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

    fisher_dev = {l: torch.load(cache_dir / "fisher" / f"fisher_L{l}.pt", map_location="cpu", weights_only=True).to(device) for l in layers}
    kl_anchors = _prepare_kl_anchors(model, tok, device, n_anchors=16)

    seeds = [42, 43, 44]
    methods = [
        "lora_unconstrained_cap",
        "lora_ewc_cap",
        "lora_kl_cap",
        "lora_c_inv_onl_cap",
        "lora_kl_c_inv_onl_cap",
    ]

    out: dict[str, dict] = {}
    print(f"{'Method (all cap=0.03)':<24} | {'Acc (mean±sd)':>14} | {'Para (mean±sd)':>14} | {'Reg (mean±sd)':>13} | {'Sec':>6}")
    print("-" * 82)

    for method in methods:
        seed_runs = []
        for seed in seeds:
            facts_100 = _select_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=seed)
            torch.manual_seed(seed)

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

                can_hits = 0
                para_sum = 0.0
                for f in facts_100:
                    ok, _, _ = eval_prompt_recall(model, tok, f.prompt, f.target_true, device)
                    can_hits += int(ok)
                    clean_ps = [strip_distractor_prefix(p, f.subject) for p in f.paraphrase_prompts[1:]]
                    para_sum += sum(int(eval_prompt_recall(model, tok, p, f.target_true, device)[0]) for p in clean_ps) / max(len(clean_ps), 1)
                reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="Reg")
                regs = sum(1 for s in reg_stats.values() if not s.recalled)

                seed_runs.append({"seed": seed, "acc": can_hits / 100.0, "clean_para": para_sum / 100.0, "regs": regs, "edit_sec": round(edit_sec, 1)})
            finally:
                restore_orig()
                if online and op_mats is not None:
                    del op_mats
                _free()

        accs = [r["acc"] * 100 for r in seed_runs]
        paras = [r["clean_para"] * 100 for r in seed_runs]
        regs = [r["regs"] for r in seed_runs]
        secs = [r["edit_sec"] for r in seed_runs]
        out[method] = {
            "acc_mean": statistics.mean(accs),
            "acc_std": statistics.stdev(accs),
            "para_mean": statistics.mean(paras),
            "para_std": statistics.stdev(paras),
            "reg_mean": statistics.mean(regs),
            "reg_std": statistics.stdev(regs),
            "sec_mean": statistics.mean(secs),
            "seeds": seed_runs,
        }
        print(
            f"{method:<24} | {out[method]['acc_mean']:5.1f} ± {out[method]['acc_std']:4.1f}% | "
            f"{out[method]['para_mean']:5.1f} ± {out[method]['para_std']:4.1f}% | "
            f"{out[method]['reg_mean']:5.1f} ± {out[method]['reg_std']:4.1f}  | {out[method]['sec_mean']:5.1f}s",
            flush=True,
        )

    del model, tok, base_c_inv, fisher_dev, kl_anchors, orig_weights
    _free()
    return out


def main() -> None:
    device = get_device()
    layers = [6, 7, 8, 9, 10]
    all_cf = load_counterfact(max_examples=None)

    results = {}
    for label, model_name, cdir in [
        ("llama3.2_3b", "unsloth/Llama-3.2-3B", Path("cache/qwen7b_llama3b")),
        ("gemma2_2b", "unsloth/gemma-2-2b", Path("cache/qwen7b_gemma2b")),
    ]:
        results[label] = run_model_3seed(label, model_name, cdir, all_cf, layers, device)
        Path("results/maintrack_b100_3seed.json").write_text(json.dumps(results, indent=2))

    print("\nSaved 3-seed matched-cap B=100 results to results/maintrack_b100_3seed.json")


if __name__ == "__main__":
    main()
