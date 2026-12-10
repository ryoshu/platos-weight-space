"""Generate publication-grade figures from results/*.json into figures/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "figure.dpi": 200,
    }
)

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)


def make_fig1_cross_family_procrustes() -> None:
    """Fig 1: Cross-family zero-gradient Procrustes editing (Llama-3.2-3B & Gemma-2-2B)."""
    seq = json.loads(Path("results/sequential_eval.json").read_text())
    sweep = json.loads(Path("results/sweep_results.json").read_text())
    gemma = json.loads(Path("results/stage3_pair2_gemma.json").read_text())

    labels = ["Unedited", "Plato's Key\n(L8, inf.)", "Ridge\n(Ide-style)", "MEMIT\n($C^{-1}$, Ours)"]

    llama_dark = [
        seq["unedited_recipient"]["dark"]["can"] * 100,
        seq["platos_key_L8"]["dark"]["can"] * 100,
        sweep["ridge_s0.2_cap0.03_can"]["dark"]["canonical_acc"] * 100,
        seq["parallel_memit_s0.2"]["dark"]["can"] * 100,
    ]
    llama_reg = [
        0.0,
        0.0,
        sweep["ridge_s0.2_cap0.03_can"]["overall"]["mean_regressions"],
        seq["parallel_memit_s0.2"]["overall"]["mean_reg"],
    ]

    gemma_dark = [
        gemma["unedited_gemma2b"]["dark"]["can"] * 100,
        gemma["platos_key_L8"]["dark"]["can"] * 100,
        gemma["ridge_s0.20_cap0.03"]["dark"]["can"] * 100,
        gemma["prefkey_memit_s0.20"]["dark"]["can"] * 100,
    ]
    gemma_reg = [
        0.0,
        0.0,
        gemma["ridge_s0.20_cap0.03"]["overall"]["mean_reg"],
        gemma["prefkey_memit_s0.20"]["overall"]["mean_reg"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    x = np.arange(len(labels))
    colors = ["#8d99ae", "#457b9d", "#e63946", "#2a9d8f"]

    for ax, title, dark, reg in [
        (axes[0], "Qwen2.5-7B → Llama-3.2-3B (Layers 6–10)", llama_dark, llama_reg),
        (axes[1], "Qwen2.5-7B → Gemma-2-2B (Layers 6–10)", gemma_dark, gemma_reg),
    ]:
        bars = ax.bar(x, dark, width=0.58, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Dark-Memory Rescue (%)")
        ax.set_ylim(0, 44)
        for bar, d_val, r_val in zip(bars, dark, reg):
            note = f"{d_val:.0f}%\n({r_val:.2f} reg)" if r_val > 0 else f"{d_val:.0f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                d_val + 1.2,
                note,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if bar.get_facecolor()[:3] == (0.16470588235294117, 0.615686274509804, 0.5607843137254902) else "normal",
            )

    axes[1].annotate(
        "Ridge collapses:\n33.14 reg/100!",
        xy=(2, 6.5),
        xytext=(2.0, 22),
        ha="center",
        fontsize=8.5,
        color="#c1121f",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.2),
    )

    fig.suptitle("Cross-Family Zero-Gradient Procrustes Editing: $C^{-1}$ Fixes Rotation Edits' Regression Collapse", fontsize=12.5, fontweight="bold")
    fig.savefig(OUT_DIR / "fig1_cross_family_procrustes.png", dpi=200)
    plt.close(fig)


def make_fig2_continual_b100() -> None:
    """Fig 2: 3-seed matched-cap (0.03) B = 100 continual LoRA comparison on Llama-3.2-3B & Gemma-2-2B."""
    data = json.loads(Path("results/maintrack_b100_3seed.json").read_text())

    methods = [
        ("lora_unconstrained_cap", "Std LoRA", "#8d99ae", "o"),
        ("lora_ewc_cap", "EWC (Fisher)", "#f4a261", "s"),
        ("lora_kl_cap", "KL-LoRA", "#457b9d", "^"),
        ("lora_c_inv_onl_cap", "Online $C^{-1}$-LoRA", "#2a9d8f", "D"),
        ("lora_kl_c_inv_onl_cap", "KL + Online $C^{-1}$ (Ours)", "#1b4332", "*"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
    for ax, (key, title) in zip(axes, [("llama3.2_3b", "Llama-3.2-3B (B = 100, 3 seeds)"), ("gemma2_2b", "Gemma-2-2B (B = 100, 3 seeds)")]):
        for m_key, m_label, color, marker in methods:
            r = data[key][m_key]
            acc, acc_sd = r["acc_mean"], r["acc_std"]
            reg, reg_sd = r["reg_mean"], r["reg_std"]
            ms = 12 if marker == "*" else 8
            ax.errorbar(
                reg, acc, xerr=reg_sd, yerr=acc_sd,
                fmt=marker, color=color, ecolor=color, elinewidth=1.1, capsize=3,
                markersize=ms, markeredgecolor="black", markeredgewidth=0.7, label=m_label, zorder=4,
            )

        ax.set_title(title)
        ax.set_xlabel("Unrelated Regressions (/100)  → better (fewer)")
        ax.set_ylabel("B = 100 Retention Accuracy (%)  ↑ better")
        ax.invert_xaxis()
        ax.set_ylim(64, 100)
        ax.set_xlim(36, 3)

    axes[0].legend(loc="lower left", fontsize=8.3)
    fig.suptitle("3-Seed Matched-Cap (3%) B = 100 Sequential Edits: Input-Space $C^{-1}$ + KL Anchors", fontsize=12.0, fontweight="bold")
    fig.savefig(OUT_DIR / "fig2_continual_b100_baselines.png", dpi=200)
    plt.close(fig)


def make_fig3_lifelong_b1000_and_sft() -> None:
    """Fig 3: Dual-panel B = 1 -> 1,000 + Post-SFT Edits Decay (Old50 retention & WikiText-2 PPL)."""
    b500 = json.loads(Path("results/b500_and_decay.json").read_text())
    b1000 = json.loads(Path("results/b1000_and_decay.json").read_text())
    base_ppl = b1000["base_wikitext_ppl"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)

    series = [
        ("lora_unconstrained_5s", b500["lora_unconstrained_5s"], "Standard LoRA (to B=500)", "#e63946", "--", "o"),
        ("lora_nullspace_cap_5s", b1000["lora_nullspace_cap_5s"], "AlphaEdit Null-Space LoRA", "#457b9d", "-.", "s"),
        ("lora_c_inv_onl_cap_5s", b1000["lora_c_inv_onl_cap_5s"], "Online $C^{-1}$-LoRA (Ours)", "#2a9d8f", "-", "D"),
    ]

    for key, rec, label, color, ls, marker in series:
        ckpts = rec["checkpoints"]
        xs = [c["B"] for c in ckpts]
        old50 = [c["oldest50_acc"] * 100 for c in ckpts]
        ppls = [c["wikitext_ppl"] for c in ckpts]

        ax1.plot(xs, old50, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5)
        ax2.plot(xs, ppls, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5)

        # Plot Post-SFT point slightly to the right of final B
        post = rec["post_sft"]
        x_sft = xs[-1] + 55
        ax1.plot([xs[-1], x_sft], [old50[-1], post["oldest50_acc"] * 100], color=color, linestyle=":", linewidth=1.6)
        ax1.scatter([x_sft], [post["oldest50_acc"] * 100], color=color, marker="*", s=140, edgecolors="black", linewidth=0.6, zorder=5)

        ax2.plot([xs[-1], x_sft], [ppls[-1], post["wikitext_ppl"]], color=color, linestyle=":", linewidth=1.6)
        ax2.scatter([x_sft], [post["wikitext_ppl"]], color=color, marker="*", s=140, edgecolors="black", linewidth=0.6, zorder=5)

    ax1.set_title("Long-Horizon Retention (Edits 1–50)")
    ax1.set_xlabel("Sequential Edits (B)  [★ = after 50-step downstream SFT]")
    ax1.set_ylabel("Oldest-50 Recall (%)")
    ax1.set_ylim(45, 105)
    ax1.set_xlim(-20, 1120)
    ax1.legend(loc="lower left", fontsize=8.5)
    ax1.annotate("0% decay\n(+SFT: 82%)", xy=(1055, 82), xytext=(820, 88), fontsize=8.5, color="#1b4332", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#1b4332", lw=1.1))

    ax2.axhline(base_ppl, color="black", linestyle=":", linewidth=1.1, label=f"Unedited Base PPL ({base_ppl:.2f})")
    ax2.set_title("Fluency Preservation (WikiText-2 Perplexity)")
    ax2.set_xlabel("Sequential Edits (B)  [★ = after 50-step downstream SFT]")
    ax2.set_ylabel("WikiText-2 Perplexity  ← better")
    ax2.set_ylim(8, 49)
    ax2.set_xlim(-20, 1120)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)
    ax2.annotate("AlphaEdit cliff\n(31.19)", xy=(1000, 31.19), xytext=(740, 33.5), fontsize=8.5, color="#457b9d", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.1))
    ax2.annotate("SFT heals PPL\n19.25 → 13.83", xy=(1055, 13.83), xytext=(730, 11.2), fontsize=8.5, color="#1b4332", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#1b4332", lw=1.1))

    fig.suptitle("Scaling to B = 1,000 Sequential Edits & Downstream SFT 'Edits Decay' (Llama-3.2-3B)", fontsize=12.5, fontweight="bold")
    fig.savefig(OUT_DIR / "fig3_lifelong_b1000_and_sft.png", dpi=200)
    plt.close(fig)


def make_fig4_zsre_and_arc() -> None:
    """Fig 4: ZsRE B = 100 continual editing + ARC-Easy general reasoning preservation."""
    d = json.loads(Path("results/maintrack_zsre_reasoning.json").read_text())
    base_arc = d["base_arc_easy"] * 100
    ms = d["methods"]

    order = [
        ("lora_unconstrained_cap", "Std LoRA"),
        ("lora_ewc_cap", "EWC\n(Fisher)"),
        ("lora_kl_cap", "KL-LoRA"),
        ("lora_c_inv_onl_cap", "Online $C^{-1}$\n(Ours)"),
        ("lora_kl_c_inv_onl_cap", "KL + Online $C^{-1}$\n(Ours)"),
    ]
    labels = [lab for _, lab in order]
    zsre_acc = [ms[k]["zsre_acc"] * 100 for k, _ in order]
    zsre_para = [ms[k]["zsre_para"] * 100 for k, _ in order]
    arc_acc = [ms[k]["arc_easy"] * 100 for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, zsre_acc, width=w, label="ZsRE Recall", color="#2a9d8f", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, zsre_para, width=w, label="ZsRE Rephrase", color="#457b9d", edgecolor="black", linewidth=0.6)
    ax1.set_title("ZsRE Continual Editing (B = 100, all cap = 3%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 92)
    ax1.legend(loc="upper left", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    colors2 = ["#8d99ae", "#f4a261", "#457b9d", "#2a9d8f", "#1b4332"]
    b3 = ax2.bar(x, arc_acc, width=0.55, color=colors2, edgecolor="black", linewidth=0.6)
    ax2.axhline(base_arc, color="black", linestyle="--", linewidth=1.2, label=f"Unedited ARC-Easy ({base_arc:.1f}%)")
    ax2.set_title("General Science Reasoning After 100 ZsRE Edits")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("ARC-Easy (200) Accuracy (%)")
    ax2.set_ylim(0, 92)
    ax2.legend(loc="upper left", fontsize=8.5)
    for bar in b3:
        h = bar.get_height()
        if h > 70:
            ax2.text(bar.get_x() + bar.get_width() / 2, h - 5.5, f"{h:.1f}%", ha="center", va="top", fontsize=8.5, fontweight="bold", color="white")
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)

    fig.suptitle("Second Benchmark (ZsRE) & General Reasoning Preservation (ARC-Easy) on Llama-3.2-3B", fontsize=12.2, fontweight="bold")
    fig.savefig(OUT_DIR / "fig4_zsre_and_arc_easy.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_cross_family_procrustes()
    make_fig2_continual_b100()
    make_fig3_lifelong_b1000_and_sft()
    make_fig4_zsre_and_arc()
    print("Generated 4 figures in figures/")
