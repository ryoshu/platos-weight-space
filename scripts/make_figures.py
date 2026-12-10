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
    """Fig 2: B = 100 5-way continual LoRA comparison on Llama-3.2-3B & Gemma-2-2B."""
    data = json.loads(Path("results/continual_baselines.json").read_text())

    methods = [
        ("lora_unconstrained_5s", "Std LoRA", "#8d99ae", "o"),
        ("lora_ewc_5s", "EWC (Fisher)", "#f4a261", "s"),
        ("lora_kl_5s", "KL-LoRA", "#457b9d", "^"),
        ("lora_c_inv_cap_5s", "Static $C^{-1}$-LoRA", "#52b788", "D"),
        ("lora_c_inv_onl_cap_5s", "Online $C^{-1}$-LoRA (Ours)", "#1b4332", "*"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for ax, (key, title) in zip(axes, [("llama3.2_3b", "Llama-3.2-3B (B = 100)"), ("gemma2_2b", "Gemma-2-2B (B = 100)")]):
        for m_key, m_label, color, marker in methods:
            last = data[key][m_key]["checkpoints"][-1]
            acc = last["acc"] * 100
            para = last["clean_para"] * 100
            reg = last["regs"]
            ms = 14 if marker == "*" else 9
            ax.scatter(reg, acc, s=ms**2, color=color, marker=marker, edgecolors="black", linewidth=0.7, label=m_label, zorder=4)
            offset_y = 2.2 if acc < 93 else -4.2
            offset_x = 0.6
            ax.annotate(
                f"{m_label.split(' ')[0]}\n({acc:.0f}% / {para:.0f}%p)",
                (reg, acc),
                xytext=(reg + offset_x, acc + offset_y),
                fontsize=8,
                color=color,
                fontweight="bold" if "Online" in m_label else "normal",
            )

        ax.set_title(title)
        ax.set_xlabel("Unrelated Regressions (/100)  → better (fewer)")
        ax.set_ylabel("B = 100 Retention Accuracy (%)  ↑ better")
        ax.invert_xaxis()
        ax.set_ylim(58, 102)
        ax.set_xlim(36, 5)

    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("B = 100 Sequential Continual Edits (Zero Replay): Online $C^{-1}$-LoRA Sweeps EWC & KL-LoRA", fontsize=12.2, fontweight="bold")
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


if __name__ == "__main__":
    make_fig1_cross_family_procrustes()
    make_fig2_continual_b100()
    make_fig3_lifelong_b1000_and_sft()
    print("Generated 3 figures in figures/")
