"""Closed-form Procrustes-guided MLP weight editors (Rotation Edits, MEMIT, AlphaEdit)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from src.procrustes import ProcrustesMap

EditMode = Literal["ridge", "memit", "alphaedit"]


@dataclass
class PrecomputedCovarianceOp:
    """Precomputed operator from unrelated-key covariance C for fast repeated edits."""

    layer: int
    mode: EditMode
    c_inv: torch.Tensor | None = None      # (d_ff, d_ff) for memit
    projector: torch.Tensor | None = None  # (d_ff, d_ff) for alphaedit


def prepare_covariance_op(
    cov: torch.Tensor | None,
    layer: int,
    mode: EditMode,
    ridge_lambda: float = 1e-1,
    nullspace_ratio: float = 1e-2,
    cache_dir: Path | None = None,
) -> PrecomputedCovarianceOp:
    """Precompute (C + lambda I)^{-1} for MEMIT or null-space projector P for AlphaEdit."""
    if mode == "ridge" or cov is None:
        return PrecomputedCovarianceOp(layer=layer, mode="ridge")

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tag = f"lam{ridge_lambda:g}" if mode == "memit" else f"ns{nullspace_ratio:g}"
        cache_path = cache_dir / f"op_{mode}_L{layer}_{tag}.pt"
        if cache_path.exists():
            tensor = torch.load(cache_path, map_location="cpu", weights_only=True)
            if mode == "memit":
                return PrecomputedCovarianceOp(layer=layer, mode="memit", c_inv=tensor)
            return PrecomputedCovarianceOp(layer=layer, mode="alphaedit", projector=tensor)

    d_ff = cov.shape[0]

    if mode == "memit":
        cov64 = cov.to(torch.float64)
        mean_diag = float(torch.diag(cov64).mean().item())
        reg = ridge_lambda * max(mean_diag, 1e-6)
        mat = cov64 + reg * torch.eye(d_ff, dtype=torch.float64)
        c_inv = torch.linalg.inv(mat).to(torch.float32)
        if cache_path is not None:
            torch.save(c_inv, cache_path)
        return PrecomputedCovarianceOp(layer=layer, mode="memit", c_inv=c_inv)

    if mode == "alphaedit":
        # Symmetrize and run eigh in float32 (~4-5x faster than float64 on 8192x8192).
        cov32 = 0.5 * (cov.float() + cov.float().T)
        eigvals, eigvecs = torch.linalg.eigh(cov32)
        cutoff = nullspace_ratio * float(eigvals.max().item())
        null_mask = eigvals <= cutoff
        if int(null_mask.sum().item()) == 0:
            k_null = max(1, d_ff // 4)
            u_null = eigvecs[:, :k_null]
        else:
            u_null = eigvecs[:, null_mask]
        projector = (u_null @ u_null.T).to(torch.float32)
        if cache_path is not None:
            torch.save(projector, cache_path)
        return PrecomputedCovarianceOp(layer=layer, mode="alphaedit", projector=projector)

    raise ValueError(f"Unknown edit mode: {mode}")


def compute_paraphrase_target_shift(
    donor_states: torch.Tensor,
    recipient_states: torch.Tensor,
    pmap: ProcrustesMap,
    top_k: int | None = None,
) -> torch.Tensor:
    """Compute target residual shift delta_h in recipient space from P paraphrase activations.

    Args:
        donor_states: (P, d_D) donor residual states across paraphrases of fact f.
        recipient_states: (P, d_R) recipient residual states on the same paraphrases.
        pmap: Fitted ProcrustesMap for this layer.
        top_k: If set and P > 1, project the mean shift onto the top-k right singular vectors
            of the paraphrase delta matrix to suppress prompt-specific noise.
    """
    mapped = pmap.transform(donor_states)  # (P, d_R)
    deltas = mapped - recipient_states.float()  # (P, d_R)
    mean_delta = deltas.mean(dim=0)

    if top_k is None or deltas.shape[0] <= 1:
        return mean_delta

    k = min(top_k, deltas.shape[0], deltas.shape[1])
    _, _, vh = torch.linalg.svd(deltas.to(torch.float64), full_matrices=False)
    basis = vh[:k, :].to(torch.float32)  # (k, d_R)
    return (mean_delta @ basis.T) @ basis


def compute_down_proj_delta(
    delta_v: torch.Tensor,
    k_r: torch.Tensor,
    op: PrecomputedCovarianceOp,
    ridge_lambda: float = 1e-2,
) -> torch.Tensor:
    """Compute rank-1 weight update Delta W_down of shape (d_model, d_ff).

    Args:
        delta_v: (d_model,) target residual shift at this layer.
        k_r: (d_ff,) recipient MLP input key (mean across paraphrases of fact f).
        op: PrecomputedCovarianceOp specifying ridge, memit, or alphaedit.
    """
    dv = delta_v.float()
    k = k_r.float()

    if op.mode == "ridge":
        denom = float((k @ k).item()) + ridge_lambda
        u = k / denom
    elif op.mode == "memit":
        assert op.c_inv is not None
        u_raw = op.c_inv @ k
        denom = float((k @ u_raw).item()) + ridge_lambda
        u = u_raw / denom
    elif op.mode == "alphaedit":
        assert op.projector is not None
        u_raw = op.projector @ k
        denom = float((k @ u_raw).item()) + ridge_lambda
        u = u_raw / denom
    else:
        raise ValueError(f"Unknown edit mode: {op.mode}")

    return torch.outer(dv, u)  # (d_model, d_ff)


def compute_multilayer_procrustes_deltas(
    donor_states_by_layer: dict[int, torch.Tensor],
    recipient_states_by_layer: dict[int, torch.Tensor],
    recipient_keys_by_layer: dict[int, torch.Tensor],
    pmaps: dict[int, ProcrustesMap],
    cov_ops: dict[int, PrecomputedCovarianceOp],
    top_k: int | None = 1,
    layer_weight_scale: float | None = None,
    ridge_lambda: float = 1e-2,
) -> dict[int, torch.Tensor]:
    """Compute distributed MLP down_proj deltas across all target layers for a single fact."""
    layers = sorted(pmaps.keys())
    scale = (1.0 / len(layers)) if layer_weight_scale is None else layer_weight_scale

    deltas: dict[int, torch.Tensor] = {}
    for l in layers:
        delta_h = compute_paraphrase_target_shift(
            donor_states=donor_states_by_layer[l],
            recipient_states=recipient_states_by_layer[l],
            pmap=pmaps[l],
            top_k=top_k,
        )
        mean_k = recipient_keys_by_layer[l].float().mean(dim=0)
        deltas[l] = compute_down_proj_delta(
            delta_v=scale * delta_h,
            k_r=mean_k,
            op=cov_ops[l],
            ridge_lambda=ridge_lambda,
        )
    return deltas


@torch.no_grad()
def apply_weight_deltas(
    model,
    deltas: dict[int, torch.Tensor],
    max_norm_ratio: float | None = None,
) -> dict[int, torch.Tensor]:
    """Add per-layer delta matrices in-place to `mlp.down_proj.weight`.

    If `max_norm_ratio` is set, clips each layer's delta Frobenius norm to at most
    `max_norm_ratio * ||W_down||_F` to prevent catastrophic outlier regressions.
    Returns the exact applied deltas (for exact reversion).
    """
    applied: dict[int, torch.Tensor] = {}
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        dw_cast = dw.to(device=w.device, dtype=torch.float32)
        if max_norm_ratio is not None:
            w_norm = float(w.float().norm().item())
            dw_norm = float(dw_cast.norm().item())
            cap = max_norm_ratio * w_norm
            if dw_norm > cap and dw_norm > 0:
                dw_cast = dw_cast * (cap / dw_norm)
        dw_final = dw_cast.to(dtype=w.dtype)
        w.add_(dw_final)
        applied[l] = dw_final
    return applied


@torch.no_grad()
def revert_weight_deltas(model, deltas: dict[int, torch.Tensor]) -> None:
    """Subtract per-layer delta matrices in-place to restore original weights."""
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w.sub_(dw.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def sherman_morrison_update(c_inv: torch.Tensor, k: torch.Tensor, weight: float = 0.05) -> None:
    """In-place rank-1 inverse update: (C + w k k^T)^{-1} = C^{-1} - w (C^{-1} k)(C^{-1} k)^T / (1 + w k^T C^{-1} k).

    Supports negative `weight` for rank-1 downdating (belief revision).
    """
    u = c_inv @ k
    denom = 1.0 + weight * float((k @ u).item())
    if denom > 1e-6:
        c_inv.addr_(u, u, alpha=-(weight / denom))


def strip_distractor_prefix(prompt: str, subject: str) -> str:
    """Strip CounterFact's random prepended distractor sentence before `subject`."""
    idx = prompt.find(subject)
    if idx <= 0:
        return prompt.strip()
    prefix = prompt[:idx]
    cut = -1
    for sep in (". ", "! ", "? ", "\n"):
        pos = prefix.rfind(sep)
        if pos != -1:
            cut = max(cut, pos + len(sep))
    return prompt[cut:].strip() if cut != -1 else prompt.strip()


@torch.no_grad()
def apply_sequential_procrustes_edit(
    model,
    tokenizer,
    prompt: str,
    subject: str,
    donor_states_by_layer: dict[int, torch.Tensor],
    pmaps: dict[int, ProcrustesMap],
    cov_ops: dict[int, PrecomputedCovarianceOp],
    device: torch.device,
    step_scale: float = 1.0,
    ridge_lambda: float = 1e-1,
    max_norm_ratio: float | None = 0.03,
) -> dict[int, torch.Tensor]:
    """Sequential MEMIT-style layer-by-layer edit using live updated hidden states and keys.

    For each layer l_i (with r = m - i layers remaining), runs a forward pass on the
    currently edited model to read the live (h_R, k_R) at the last subject token, computes
    the remaining residual toward the Procrustes target, applies `(step_scale / r) * delta_h`
    to `mlp.down_proj.weight`, and proceeds to l_{i+1}.
    Returns applied deltas per layer for exact reversion.
    """
    from src.activations import find_last_subject_token_idx

    layers = sorted(pmaps.keys())
    pos = find_last_subject_token_idx(tokenizer, prompt, subject)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)

    applied: dict[int, torch.Tensor] = {}
    num_layers = len(layers)

    for i, l in enumerate(layers):
        remaining = num_layers - i
        captured: dict[str, torch.Tensor] = {}

        def resid_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h[0, pos, :].detach().float().cpu()

        def key_hook(_mod, inp, _out):
            captured["k"] = inp[0][0, pos, :].detach().float().cpu()

        layer_mod = model.model.layers[l]
        h1 = layer_mod.register_forward_hook(resid_hook)
        h2 = layer_mod.mlp.down_proj.register_forward_hook(key_hook)
        try:
            model(**enc, use_cache=False)
        finally:
            h1.remove()
            h2.remove()

        donor_h = donor_states_by_layer[l]
        if donor_h.ndim == 2:
            donor_h = donor_h.mean(dim=0)
        target_h = pmaps[l].transform(donor_h.unsqueeze(0)).squeeze(0)
        live_delta = target_h - captured["h"]

        dw = compute_down_proj_delta(
            delta_v=(step_scale / remaining) * live_delta,
            k_r=captured["k"],
            op=cov_ops[l],
            ridge_lambda=ridge_lambda,
        )
        applied_l = apply_weight_deltas(model, {l: dw}, max_norm_ratio=max_norm_ratio)
        applied[l] = applied_l[l]

    return applied
