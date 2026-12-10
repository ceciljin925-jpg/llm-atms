"""Generate publication-grade vector figure for Step 7 E4 (Merge-Threshold Sensitivity on Dev-Val-10).

Outputs (saved under results/step7_e4_threshold_qwen235b/):
  - fig_e4_threshold_sensitivity.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E4_DIR = ROOT / "results/step7_e4_threshold_qwen235b"
SUMMARY_PATH = E4_DIR / "summary.json"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pts = data["points"]
    thetas = sorted(pts[k]["theta_hi"] for k in pts)
    ordered = [pts[f"theta_{t:.2f}"] for t in thetas]

    overall = [p["Overall"] for p in ordered]
    ipa = [p["All_IPA"] for p in ordered]
    sr = [p["All_SR"] for p in ordered]
    pr = [p["All_PR"] for p in ordered]
    susp = [p["suspension_rate_pct_mean"] for p in ordered]
    mcalls = [p["merge_confirm_calls_mean"] for p in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=300)

    # Panel (a): Accuracy vs theta_hi
    ax1.axvspan(0.775, 0.925, color="#EAF2F8", alpha=0.75, zorder=0, label="Stable Plateau [0.78, 0.92]")
    ax1.axvline(0.92, color="#555555", linestyle=":", linewidth=1.1, zorder=1)
    ax1.text(0.916, 100.5, "Frozen Default\n(0.92)", ha="right", va="top", fontsize=7.5, color="#444444")

    ax1.plot(thetas, overall, color="#1F4E79", marker="o", lw=2.3, ms=5.8, label="Overall Acc (%)", zorder=4)
    ax1.plot(thetas, ipa, color="#2E7D32", marker="s", lw=1.7, ls="--", ms=4.8, label="IPA (%)", zorder=3)
    ax1.plot(thetas, pr, color="#B85D19", marker="^", lw=1.4, ls="-.", ms=4.5, label="PR (%)", zorder=2)
    ax1.plot(thetas, sr, color="#7B4EA3", marker="d", lw=1.4, ls=":", ms=4.5, label="SR (%)", zorder=2)

    for x, y in zip(thetas, overall):
        dy = 3.2 if x != 0.96 else 3.5
        ax1.text(x, y + dy, f"{y:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#1F4E79", fontweight="bold")

    ax1.annotate(
        "Under-merge cliff\n(SR 40%, PR 50%)",
        xy=(0.958, 56.2),
        xytext=(0.865, 46.0),
        ha="center",
        fontsize=7.5,
        color="#8B1E1E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#C0392B", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.8),
    )

    ax1.set_xlabel(r"Auto-Merge Cosine Threshold $\theta_{\mathrm{hi}}$")
    ax1.set_ylabel("Accuracy on STALE Dev-Val-10 (%)")
    ax1.set_xticks(thetas)
    ax1.set_xticklabels([f"{t:.2f}" for t in thetas])
    ax1.set_xlim(0.765, 0.975)
    ax1.set_ylim(30, 104)
    ax1.grid(linestyle="--", alpha=0.32)
    ax1.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.4)
    ax1.set_title(r"(a) Accuracy Sensitivity vs. $\theta_{\mathrm{hi}}$ (Qwen3-235B)")

    # Panel (b): Suspension Rate & Gray-Zone LLM Verifier Calls
    ax2.axhline(56.0, color="#C0392B", linestyle="--", linewidth=1.2, alpha=0.85, label="Un-gated v3 Over-Suspension (~56%)")
    ax2.axvline(0.92, color="#555555", linestyle=":", linewidth=1.1, zorder=1)
    ax2.text(0.916, 61.5, "Frozen\n(0.92)", ha="right", va="top", fontsize=7.4, color="#444444")
    ax2.plot(thetas, susp, color="#D97736", marker="o", lw=2.1, ms=5.5, label="v4.1 Derived-Mem Suspension (%)")
    for x, y in zip(thetas, susp):
        ax2.text(x, y - 2.6, f"{y:.1f}%", ha="center", va="top", fontsize=7.5, color="#A85216")

    ax2.set_xlabel(r"Auto-Merge Cosine Threshold $\theta_{\mathrm{hi}}$")
    ax2.set_ylabel("Derived-Memory Suspension Rate (%)", color="#A85216")
    ax2.tick_params(axis="y", labelcolor="#A85216")
    ax2.set_xticks(thetas)
    ax2.set_xticklabels([f"{t:.2f}" for t in thetas])
    ax2.set_xlim(0.765, 0.975)
    ax2.set_ylim(0, 66)
    ax2.grid(linestyle="--", alpha=0.32)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(thetas, mcalls, color="#1F4E79", marker="s", lw=1.8, ls="-.", ms=4.8, label="Gray-Zone LLM Calls / Scenario")
    ax2b.set_ylabel("Gray-Zone Verifier Calls / Scenario", color="#1F4E79")
    ax2b.tick_params(axis="y", labelcolor="#1F4E79")
    ax2b.set_ylim(24, 58)

    lines_a, labels_a = ax2.get_legend_handles_labels()
    lines_b, labels_b = ax2b.get_legend_handles_labels()
    ax2.legend(lines_a + lines_b, labels_a + labels_b, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="lower left", fontsize=7.3)
    ax2.set_title("(b) Controlled Graph Health & Verifier Load")

    fig.tight_layout()
    fig.savefig(E4_DIR / "fig_e4_threshold_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(E4_DIR / "fig_e4_threshold_sensitivity.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"E4_FIG_SAVED: {E4_DIR / 'fig_e4_threshold_sensitivity.pdf'}")


if __name__ == "__main__":
    main()
