"""Head-to-head B = 100 continual editing benchmark on Llama-3.2-3B and Gemma-2-2B:
  1. lora_unconstrained_5s:  Standard 5-step rank-1 LoRA
  2. lora_ewc_5s:            EWC (WikiText-2 Fisher diagonal penalty: (b^2)^T F (a^2))
  3. lora_kl_5s:             KL-regularized LoRA (WikiText-2 anchor logits KL penalty)
  4. lora_c_inv_cap_5s:      Static C^{-1}-LoRA + 3% Frobenius norm cap
  5. lora_c_inv_onl_cap_5s:  Online Sherman-Morrison C^{-1}-LoRA + 3% Frobenius norm cap
"""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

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


def _compute_or_load_fisher_diag(
    model,
    tokenizer,
    layers: list[int],
    device: torch.device,
    cache_dir: Path,
    n_seqs: int = 40,
    seq_len: int = 128,
) -> dict[int, torch.Tensor]:
    """Compute diagonal empirical Fisher F = E[(dL/dW_down)^2] on WikiText-2."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {l: cache_dir / f"fisher_L{l}.pt" for l in layers}
    if all(p.exists() for p in paths.values()):
        return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in paths.items()}

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    texts = [row["text"] for row in ds if len(row["text"].strip()) > 120][:n_seqs]

    # Temporarily enable grad ONLY on target mlp.down_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    for l in layers:
        model.model.layers[l].mlp.down_proj.weight.requires_grad_(True)

    acc = {
        l: torch.zeros_like(model.model.layers[l].mlp.down_proj.weight, dtype=torch.float32, device="cpu")
        for l in layers
    }
    count = 0
    try:
        for text in tqdm(texts, desc="Computing WikiText-2 Fisher diag"):
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).to(device)
            if enc["input_ids"].shape[1] < 16:
                continue
            model.zero_grad(set_to_none=True)
            out = model(**enc, labels=enc["input_ids"], use_cache=False)
            out.loss.backward()
            for l in layers:
                g = model.model.layers[l].mlp.down_proj.weight.grad
                if g is not None:
                    acc[l].add_(g.detach().float().cpu().pow(2))
            count += 1
    finally:
        model.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.requires_grad_(False)

    fisher = {}
    for l in layers:
        f_mat = acc[l] / max(count, 1)
        # Normalize by mean so lambda_ewc is dimensionless across architectures
        f_norm = f_mat / max(float(f_mat.mean().item()), 1e-12)
        torch.save(f_norm, paths[l])
        fisher[l] = f_norm
    return fisher


@torch.no_grad()
def _prepare_kl_anchors(
    model,
    tokenizer,
    device: torch.device,
    n_anchors: int = 16,
    seq_len: int = 48,
) -> list[tuple[dict, torch.Tensor]]:
    """Precompute unedited next-token log-probs on WikiText-2 anchor prefixes."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [row["text"].strip() for row in ds if len(row["text"].strip()) > 80][:n_anchors]
    anchors = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len).to(device)
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1).detach()
        anchors.append((enc, probs))
    return anchors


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
    return {"B": n, "acc": can_hits / n, "clean_para": clean_para_sum / n, "regs": regs}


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
    op_mats: dict[int, torch.Tensor] | None = None,
    fisher_mats: dict[int, torch.Tensor] | None = None,
    ewc_lambda: float = 1e-2,
    kl_anchors: list[tuple[dict, torch.Tensor]] | None = None,
    kl_lambda: float = 2.0,
    steps: int = 5,
    lr: float = 5e-3,
    capture_keys: bool = False,
    step_offset: int = 0,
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
        for s in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)

            if fisher_mats is not None:
                ewc_pen = torch.tensor(0.0, device=device)
                for l in layers:
                    b2 = lora_b[l].pow(2).squeeze(1)  # (d_out,)
                    a2 = lora_a[l].pow(2).squeeze(0)  # (d_in,)
                    ewc_pen = ewc_pen + (b2 @ (fisher_mats[l] @ a2))
                loss = loss + 0.5 * ewc_lambda * ewc_pen

            if kl_anchors is not None:
                anc_enc, anc_probs = kl_anchors[(step_offset + s) % len(kl_anchors)]
                anc_logits = model(**anc_enc, use_cache=False).logits[:, -1, :].float()
                anc_log_probs = F.log_softmax(anc_logits, dim=-1)
                kl = F.kl_div(anc_log_probs, anc_probs, reduction="batchmean")
                loss = loss + kl_lambda * kl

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


def run_model(
    label: str,
    model_name: str,
    cache_dir: Path,
    all_cf: list[FactExample],
    layers: list[int],
    device: torch.device,
) -> dict:
    print(f"\n================ B=100 Continual Baselines: {label} ================", flush=True)
    splits = load_splits(cache_dir / "splits.json")
    exclude_ids = {f.case_id for f in splits.regression}
    facts_100 = _select_100_missed_facts(all_cf, cache_dir / "recipient_recall.json", exclude_ids, n=100, seed=42)

    covs = {l: torch.load(cache_dir / "cov" / f"cov_layer_{l}.pt", map_location="cpu", weights_only=True) for l in layers}
    base_c_inv: dict[int, torch.Tensor] = {}
    for l in layers:
        ci = prepare_covariance_op(covs[l], layer=l, mode="memit", ridge_lambda=1e-1, cache_dir=cache_dir / "cov_ops").c_inv
        assert ci is not None
        scale = float(torch.diag(ci).mean().item())
        base_c_inv[l] = (ci / max(scale, 1e-6)).to(device)

    model, tok = load_model_and_tokenizer(model_name, device)
    fisher_cpu = _compute_or_load_fisher_diag(model, tok, layers, device, cache_dir=cache_dir / "fisher")
    fisher_dev = {l: f.to(device) for l, f in fisher_cpu.items()}
    kl_anchors = _prepare_kl_anchors(model, tok, device, n_anchors=16)

    for p in model.parameters():
        p.requires_grad_(False)

    checkpoints = [1, 10, 25, 50, 75, 100]
    methods = [
        "lora_unconstrained_5s",
        "lora_ewc_5s",
        "lora_kl_5s",
        "lora_c_inv_cap_5s",
        "lora_c_inv_onl_cap_5s",
    ]

    results: dict[str, dict] = {}
    print(f"\n{'Method':<24} | {'B':>3} | {'Acc':>7} | {'ClnPara':>7} | {'Reg/100':>7} | {'EditSec':>7}")
    print("-" * 70)

    for method in methods:
        torch.manual_seed(42)
        op_mats = None
        fisher_mats = None
        anchors = None
        cap = None
        online = False

        if method == "lora_ewc_5s":
            fisher_mats = fisher_dev
        elif method == "lora_kl_5s":
            anchors = kl_anchors
        elif method == "lora_c_inv_cap_5s":
            op_mats = base_c_inv
            cap = 0.03
        elif method == "lora_c_inv_onl_cap_5s":
            op_mats = {l: m.clone() for l, m in base_c_inv.items()}
            cap = 0.03
            online = True

        accumulated: list[dict[int, torch.Tensor]] = []
        rows: list[dict] = []
        edit_time = 0.0
        try:
            for i, fact in enumerate(facts_100, start=1):
                t0 = time.perf_counter()
                dw, keys = _train_fact_lora(
                    model,
                    tok,
                    fact,
                    layers,
                    device,
                    op_mats=op_mats,
                    fisher_mats=fisher_mats,
                    ewc_lambda=1e-2,
                    kl_anchors=anchors,
                    kl_lambda=2.0,
                    steps=5,
                    lr=5e-3,
                    capture_keys=online,
                    step_offset=i * 5,
                )
                applied = apply_weight_deltas(model, dw, max_norm_ratio=cap)
                accumulated.append(applied)
                if online and op_mats is not None:
                    for l in layers:
                        if l in keys:
                            sherman_morrison_update(op_mats[l], keys[l], weight=0.05)
                edit_time += time.perf_counter() - t0

                if i in checkpoints:
                    res = _eval_checkpoint(model, tok, facts_100[:i], splits.regression, device)
                    res["edit_sec"] = round(edit_time, 1)
                    rows.append(res)
                    print(
                        f"{method:<24} | {i:>3d} | {res['acc']*100:>6.1f}% | "
                        f"{res['clean_para']*100:>6.1f}% | {res['regs']:>7d} | {edit_time:>6.1f}s",
                        flush=True,
                    )
        finally:
            for applied in reversed(accumulated):
                revert_weight_deltas(model, applied)
            if online and op_mats is not None:
                del op_mats
                _free()

        results[method] = {"checkpoints": rows, "total_edit_sec": round(edit_time, 1)}

    del model, tok, base_c_inv, fisher_dev, kl_anchors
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
        out[label] = run_model(label, model_name, cdir, all_cf, layers, device)
        Path("results/continual_baselines.json").write_text(json.dumps(out, indent=2))

    print("\nSaved continual baselines to results/continual_baselines.json")


if __name__ == "__main__":
    main()
