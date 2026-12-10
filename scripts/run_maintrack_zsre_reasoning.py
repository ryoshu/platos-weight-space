"""Main-Track Experiment 3: Second Benchmark (ZsRE, B = 100 sequential edits) +
General Reasoning Preservation (ARC-Easy 200-question MC accuracy + WikiText-2 PPL) on Llama-3.2-3B.

All 5 methods use matched 3% Frobenius norm cap:
  1. lora_unconstrained_cap
  2. lora_ewc_cap
  3. lora_kl_cap
  4. lora_c_inv_onl_cap
  5. lora_kl_c_inv_onl_cap
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.activations import get_device, load_model_and_tokenizer
from src.data import first_target_token_id, load_splits, score_fact_recall
from src.edit import apply_weight_deltas, prepare_covariance_op, sherman_morrison_update
from src.eval import eval_prompt_recall


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def _eval_arc_easy(model, tokenizer, arc_items: list[dict], device: torch.device) -> float:
    """Zero-shot multiple-choice accuracy on ARC-Easy via letter-token log-prob."""
    hits = 0
    for row in arc_items:
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        opts = "\n".join(f"{lab}. {txt}" for lab, txt in zip(labels, texts))
        prompt = f"Question: {q}\n{opts}\nAnswer:"
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        scores = [float(logits[first_target_token_id(tokenizer, lab)].item()) for lab in labels]
        pred_lab = labels[int(max(range(len(scores)), key=lambda i: scores[i]))]
        hits += int(pred_lab == row["answerKey"])
    return hits / max(len(arc_items), 1)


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


def _train_zsre_lora(
    model,
    tokenizer,
    prompt: str,
    answer: str,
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
    tid = first_target_token_id(tokenizer, answer)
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
                    captured_k[layer_idx] = x[0, -1, :].detach().clone()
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


def main() -> None:
    device = get_device()
    cache_dir = Path("cache/qwen7b_llama3b")
    layers = [6, 7, 8, 9, 10]
    splits = load_splits(cache_dir / "splits.json")

    model, tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    zsre_100 = _load_zsre_missed(model, tok, device, n=100, seed=42)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_200 = [arc_ds[i] for i in range(200)]

    wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    val_texts = [r["text"].strip() for r in wt_val if len(r["text"].strip()) > 200][:16]
    ppl_chunks = [tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"] for t in val_texts]

    base_arc = _eval_arc_easy(model, tok, arc_200, device)
    base_ppl = _eval_wikitext_ppl(model, ppl_chunks, device)
    print(f"Unedited Llama-3.2-3B | ARC-Easy(200): {base_arc*100:.1f}% | WT-PPL: {base_ppl:.2f}", flush=True)

    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        base_c_inv[l] = (ci / max(float(torch.diag(ci).mean().item()), 1e-6)).to(device)
    fisher_dev = {l: torch.load(cache_dir / "fisher" / f"fisher_L{l}.pt", map_location="cpu", weights_only=True).to(device) for l in layers}
    kl_anchors = _prepare_kl_anchors(model, tok, device, n_anchors=16)

    methods = [
        "lora_unconstrained_cap",
        "lora_ewc_cap",
        "lora_kl_cap",
        "lora_c_inv_onl_cap",
        "lora_kl_c_inv_onl_cap",
    ]
    results = {"base_arc_easy": base_arc, "base_wikitext_ppl": round(base_ppl, 2), "methods": {}}

    print(f"\n{'Method (ZsRE B=100, cap=0.03)':<28} | {'Acc':>6} | {'Para':>6} | {'CFReg':>5} | {'ARC':>6} | {'WT-PPL':>7} | {'Sec':>6}")
    print("-" * 80)

    for method in methods:
        torch.manual_seed(42)
        op_mats = {l: m.clone() for l, m in base_c_inv.items()} if "c_inv" in method else None
        f_mats = fisher_dev if "ewc" in method else None
        anchors = kl_anchors if "kl" in method else None
        online = "onl" in method

        t0 = time.perf_counter()
        try:
            for i, item in enumerate(zsre_100, start=1):
                dw, keys = _train_zsre_lora(
                    model, tok, item["prompt"], item["answer"], layers, device,
                    op_mats=op_mats, fisher_mats=f_mats, kl_anchors=anchors,
                    steps=5, lr=5e-3, capture_keys=online, step_offset=i * 5,
                )
                apply_weight_deltas(model, dw, max_norm_ratio=0.03)
                if online and op_mats is not None:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)
            edit_sec = time.perf_counter() - t0

            acc = sum(int(eval_prompt_recall(model, tok, it["prompt"], it["answer"], device)[0]) for it in zsre_100) / len(zsre_100)
            para = sum(int(eval_prompt_recall(model, tok, it["rephrase"], it["answer"], device)[0]) for it in zsre_100) / len(zsre_100)
            reg_stats = score_fact_recall(model, tok, splits.regression, device, batch_size=32, desc="CFReg")
            cf_regs = sum(1 for s in reg_stats.values() if not s.recalled)
            arc_acc = _eval_arc_easy(model, tok, arc_200, device)
            ppl = _eval_wikitext_ppl(model, ppl_chunks, device)

            results["methods"][method] = {
                "zsre_acc": acc,
                "zsre_para": para,
                "cf_regs": cf_regs,
                "arc_easy": arc_acc,
                "wikitext_ppl": round(ppl, 2),
                "edit_sec": round(edit_sec, 1),
            }
            print(
                f"{method:<28} | {acc*100:>5.1f}% | {para*100:>5.1f}% | {cf_regs:>5d} | "
                f"{arc_acc*100:>5.1f}% | {ppl:>7.2f} | {edit_sec:>5.1f}s",
                flush=True,
            )
        finally:
            restore_orig()
            if online and op_mats is not None:
                del op_mats
            _free()

    out_path = Path("results/maintrack_zsre_reasoning.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ZsRE + ARC-Easy results to {out_path}")


if __name__ == "__main__":
    main()
