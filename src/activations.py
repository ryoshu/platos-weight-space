"""Hook-based activation extraction, MLP key covariance, and disk caching."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def find_last_subject_token_idx(tokenizer, prompt: str, subject: str) -> int:
    """Return the token index of the last token belonging to `subject` in `prompt`."""
    char_start = prompt.find(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    if char_start == -1:
        return len(input_ids) - 1

    char_end = char_start + len(subject)
    last_idx = None
    for idx, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:
            continue
        if s < char_end and e > char_start:
            last_idx = idx

    return last_idx if last_idx is not None else len(input_ids) - 1


@torch.no_grad()
def extract_subject_activations(
    model,
    tokenizer,
    prompts: Sequence[str],
    subjects: Sequence[str],
    layers: Sequence[int],
    device: torch.device,
    extract_mlp_keys: bool = False,
    desc: str = "Extracting activations",
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Extract residual stream outputs and (optionally) MLP down_proj inputs at the last subject token.

    Runs one prompt at a time (or unpadded) so token indices are exact without padding-side subtleties.
    Returns float32 CPU tensors of shape (N, d_model) and (N, d_ff).
    """
    residuals: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    mlp_keys: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    current_idx = {"pos": 0}
    handles = []

    def make_resid_hook(layer_idx: int):
        def hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            pos = current_idx["pos"]
            residuals[layer_idx].append(h[0, pos, :].detach().float().cpu())

        return hook

    def make_key_hook(layer_idx: int):
        def hook(_module, inp, _output):
            k = inp[0]
            pos = current_idx["pos"]
            mlp_keys[layer_idx].append(k[0, pos, :].detach().float().cpu())

        return hook

    for l in layers:
        layer_mod = model.model.layers[l]
        handles.append(layer_mod.register_forward_hook(make_resid_hook(l)))
        if extract_mlp_keys:
            handles.append(layer_mod.mlp.down_proj.register_forward_hook(make_key_hook(l)))

    try:
        for prompt, subject in tqdm(zip(prompts, subjects), total=len(prompts), desc=desc):
            pos = find_last_subject_token_idx(tokenizer, prompt, subject)
            current_idx["pos"] = pos
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    resid_out = {l: torch.stack(v, dim=0) for l, v in residuals.items()}
    key_out = {l: torch.stack(v, dim=0) for l, v in mlp_keys.items()} if extract_mlp_keys else {}
    return resid_out, key_out


@torch.no_grad()
def compute_or_load_key_covariance(
    model,
    tokenizer,
    layers: Sequence[int],
    device: torch.device,
    cache_dir: Path,
    n_tokens: int = 10_000,
    seq_len: int = 256,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> dict[int, torch.Tensor]:
    """Compute or load empirical uncentered covariance C = E[k k^T] of MLP down_proj inputs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = {l: cache_dir / f"cov_layer_{l}.pt" for l in layers}

    if all(p.exists() for p in cached_paths.values()):
        return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in cached_paths.items()}

    ds = load_dataset(dataset_name, dataset_config, split="train")
    texts = [row["text"] for row in ds if row["text"].strip()]

    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    acc: dict[int, torch.Tensor] = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in layers}
    total_tokens = 0

    handles = []

    def make_cov_hook(layer_idx: int):
        def hook(_module, inp, _output):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)

        return hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_cov_hook(l)))

    try:
        pbar = tqdm(total=n_tokens, desc="Computing MLP key covariance")
        for text in texts:
            if total_tokens >= n_tokens:
                break
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            ).to(device)
            n_tok = int(enc["input_ids"].shape[1])
            if n_tok < 8:
                continue
            model(**enc, use_cache=False)
            total_tokens += n_tok
            pbar.update(n_tok)
        pbar.close()
    finally:
        for h in handles:
            h.remove()

    covs: dict[int, torch.Tensor] = {}
    for l in layers:
        cov = (acc[l] / max(total_tokens, 1)).to(torch.float32)
        torch.save(cov, cached_paths[l])
        covs[l] = cov

    return covs
