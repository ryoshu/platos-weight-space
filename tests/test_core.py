"""Unit tests for Procrustes alignment, paraphrase denoising, and null-space MLP weight edits."""

from __future__ import annotations

import torch

from src.edit import (
    compute_down_proj_delta,
    compute_paraphrase_target_shift,
    prepare_covariance_op,
    sherman_morrison_update,
)
from src.procrustes import ProcrustesMap, fit_procrustes


def test_procrustes_recovers_rotation_and_scale_unequal_dims():
    torch.manual_seed(0)
    n, d_d, d_r = 400, 48, 32

    # Ground-truth partial orthogonal matrix Q (d_d, d_r) with Q^T Q = I
    q, _ = torch.linalg.qr(torch.randn(d_d, d_r, dtype=torch.float64))
    true_scale = 2.35
    mu_d = torch.randn(d_d, dtype=torch.float64)
    mu_r = torch.randn(d_r, dtype=torch.float64)

    # Generate donor points lying in the column space of Q so mapping is exact
    z = torch.randn(n, d_r, dtype=torch.float64)
    h_d = (z @ q.T + mu_d).float()
    h_r = (true_scale * z + mu_r).float()

    pmap = fit_procrustes(h_d, h_r, layer=8)
    recon = pmap.transform(h_d)

    assert abs(pmap.scale - true_scale) < 1e-4
    assert torch.allclose(recon, h_r, atol=1e-3)


def test_paraphrase_target_shift_denoises_orthogonal_noise():
    torch.manual_seed(1)
    d = 32
    # Exact identity Procrustes map
    pmap = ProcrustesMap(
        layer=6,
        mu_donor=torch.zeros(d),
        mu_recipient=torch.zeros(d),
        rotation=torch.eye(d),
        scale=1.0,
    )

    true_dir = torch.zeros(d)
    true_dir[0] = 5.0
    # 6 paraphrases sharing true_dir + small orthogonal noise
    noise = torch.randn(6, d) * 0.1
    noise[:, 0] = 0.0
    donor_states = true_dir.unsqueeze(0) + noise
    recip_states = torch.zeros(6, d)

    shift = compute_paraphrase_target_shift(donor_states, recip_states, pmap, top_k=1)
    # Cosine similarity with true_dir should be > 0.995
    cos = float(torch.nn.functional.cosine_similarity(shift, true_dir, dim=0).item())
    assert cos > 0.995


def test_memit_and_alphaedit_preserve_unrelated_keys_better_than_ridge():
    torch.manual_seed(2)
    d_model, d_ff = 32, 64

    # Create a low-rank subspace of unrelated keys (rank 20)
    u_unrel, _ = torch.linalg.qr(torch.randn(d_ff, 20))
    k_unrelated = torch.randn(200, 20) @ u_unrel.T  # (200, d_ff)
    cov = (k_unrelated.T @ k_unrelated) / k_unrelated.shape[0]

    # Fact key has both an unrelated component and a fresh orthogonal component
    k_fact = 0.5 * u_unrel[:, 0] + 1.0 * torch.randn(d_ff)
    delta_v = torch.randn(d_model)

    op_ridge = prepare_covariance_op(None, layer=8, mode="ridge")
    op_memit = prepare_covariance_op(cov, layer=8, mode="memit", ridge_lambda=1e-4)
    op_alpha = prepare_covariance_op(cov, layer=8, mode="alphaedit", nullspace_ratio=1e-4)

    dw_ridge = compute_down_proj_delta(delta_v, k_fact, op_ridge, ridge_lambda=1e-6)
    dw_memit = compute_down_proj_delta(delta_v, k_fact, op_memit, ridge_lambda=1e-6)
    dw_alpha = compute_down_proj_delta(delta_v, k_fact, op_alpha, ridge_lambda=1e-6)

    # All three should hit the target shift delta_v on k_fact
    assert torch.allclose(dw_ridge @ k_fact, delta_v, atol=1e-3)
    assert torch.allclose(dw_memit @ k_fact, delta_v, atol=1e-3)
    assert torch.allclose(dw_alpha @ k_fact, delta_v, atol=1e-3)

    # Unrelated-key perturbation norm: MEMIT & AlphaEdit should be drastically lower than ridge
    err_ridge = float((dw_ridge @ k_unrelated.T).norm().item())
    err_memit = float((dw_memit @ k_unrelated.T).norm().item())
    err_alpha = float((dw_alpha @ k_unrelated.T).norm().item())

    assert err_memit < err_ridge * 0.05
    assert err_alpha < 1e-4


def test_sherman_morrison_matches_exact_inverse():
    torch.manual_seed(3)
    d = 32
    a = torch.randn(64, d, dtype=torch.float64)
    c = (a.T @ a) / 64 + 0.5 * torch.eye(d, dtype=torch.float64)
    c_inv = torch.linalg.inv(c)

    k = torch.randn(d, dtype=torch.float64)
    w = 0.25
    exact = torch.linalg.inv(c + w * torch.outer(k, k))

    c_inv_updated = c_inv.clone()
    sherman_morrison_update(c_inv_updated, k, weight=w)
    assert torch.allclose(c_inv_updated, exact, atol=1e-6)

    # Verify downdate (-w) restores original C^{-1}
    sherman_morrison_update(c_inv_updated, k, weight=-w)
    assert torch.allclose(c_inv_updated, c_inv, atol=1e-6)
