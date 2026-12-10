"""Layer-wise orthogonal Procrustes alignment and Plato's Key inference-time swap baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from src.activations import find_last_subject_token_idx
from src.data import FactExample, RecallStat, first_target_token_id


@dataclass
class ProcrustesMap:
    layer: int
    mu_donor: torch.Tensor       # (d_D,)
    mu_recipient: torch.Tensor   # (d_R,)
    rotation: torch.Tensor       # (d_D, d_R)
    scale: float

    def transform(self, h_donor: torch.Tensor) -> torch.Tensor:
        """Map donor hidden states (..., d_D) into recipient coordinate space (..., d_R)."""
        centered = h_donor.float() - self.mu_donor.to(h_donor.device, dtype=torch.float32)
        rotated = centered @ self.rotation.to(h_donor.device, dtype=torch.float32)
        return self.mu_recipient.to(h_donor.device, dtype=torch.float32) + self.scale * rotated

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "layer": self.layer,
                "mu_donor": self.mu_donor.cpu(),
                "mu_recipient": self.mu_recipient.cpu(),
                "rotation": self.rotation.cpu(),
                "scale": self.scale,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "ProcrustesMap":
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            layer=int(data["layer"]),
            mu_donor=data["mu_donor"],
            mu_recipient=data["mu_recipient"],
            rotation=data["rotation"],
            scale=float(data["scale"]),
        )


def fit_procrustes(
    h_donor: torch.Tensor,
    h_recipient: torch.Tensor,
    layer: int,
) -> ProcrustesMap:
    """Fit closed-form orthogonal Procrustes rotation + global scale (thin SVD).

    Supports unequal hidden dimensions d_D != d_R via partial orthogonal M = U @ V^T.
    """
    xd_raw = h_donor.to(torch.float64)
    xr_raw = h_recipient.to(torch.float64)

    mu_d = xd_raw.mean(dim=0)
    mu_r = xr_raw.mean(dim=0)

    xd = xd_raw - mu_d
    xr = xr_raw - mu_r

    # Cross-covariance (d_D, d_R)
    cross = xd.T @ xr
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh  # (d_D, d_R)

    denom = float((xd * xd).sum().item())
    scale = float(s.sum().item() / max(denom, 1e-12))

    return ProcrustesMap(
        layer=layer,
        mu_donor=mu_d.to(torch.float32),
        mu_recipient=mu_r.to(torch.float32),
        rotation=rotation.to(torch.float32),
        scale=scale,
    )


@torch.no_grad()
def evaluate_platos_key_swap(
    recipient_model,
    recipient_tokenizer,
    fact: FactExample,
    donor_hidden: torch.Tensor,
    pmap: ProcrustesMap,
    device: torch.device,
    prompt: str | None = None,
) -> RecallStat:
    """Gate 0 baseline: swap rotated donor hidden state into recipient at a single layer."""
    use_prompt = prompt if prompt is not None else fact.prompt
    pos = find_last_subject_token_idx(recipient_tokenizer, use_prompt, fact.subject)
    target_vec = pmap.transform(donor_hidden.unsqueeze(0)).squeeze(0).to(device)

    def swap_hook(_module, _inp, output):
        if isinstance(output, tuple):
            h = output[0].clone()
            h[0, pos, :] = target_vec.to(h.dtype)
            return (h,) + output[1:]
        h = output.clone()
        h[0, pos, :] = target_vec.to(h.dtype)
        return h

    handle = recipient_model.model.layers[pmap.layer].register_forward_hook(swap_hook)
    try:
        enc = recipient_tokenizer(use_prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = recipient_model(**enc, use_cache=False).logits[0, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        tid = first_target_token_id(recipient_tokenizer, fact.target_true)
        top_id = int(torch.argmax(logits).item())
        rank = int((logits > logits[tid]).sum().item()) + 1
        prob = float(probs[tid].item())
        return RecallStat(
            case_id=fact.case_id,
            recalled=(top_id == tid),
            target_rank=rank,
            target_prob=prob,
            predicted_token=recipient_tokenizer.decode([top_id]),
        )
    finally:
        handle.remove()
