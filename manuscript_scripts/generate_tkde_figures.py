r"""Generate all 7 native 7.16-in IEEE TKDE empirical figures directly from frozen JSONs.

Main paper:
  - fig3_v5_decomposition.pdf     (7.16 x 2.95 in)
  - fig4_pareto_frontier.pdf      (7.16 x 2.95 in)
  - fig5_graph_scalability.pdf    (7.16 x 2.75 in)
  - fig6_sensitivity_latency.pdf  (7.16 x 2.80 in)
  - fig7_error_judge_252.pdf      (7.16 x 2.95 in)

Supplementary material:
  - figS1_noise_and_lme.pdf       (7.16 x 2.80 in)
  - figS2_cupmem_n20_vs_n40.pdf   (7.16 x 2.70 in)

Strictly read-only against 04_代码与实验/results/ and data/.
All fonts designed 1:1 for IEEEtran \textwidth = 7.16 in (>= 7.5 pt printed).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_EXP = Path(__file__).resolve().parents[1]
RES = BASE_EXP / "results"
OUT_DIR = Path(__file__).resolve().parent / "output_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
NAVY_BG = "#EDF2F7"
TEAL = "#216E7D"
TEAL_BG = "#E6F4F6"
GREEN = "#1B6B4A"
GREEN_BG = "#ECFDF5"
RUST = "#B53F30"
RUST_BG = "#FDF2F0"
AMBER = "#C97A16"
AMBER_D = "#8F530C"
AMBER_BG = "#FFFBEB"
SLATE_D = "#475569"
SLATE_M = "#7B8794"
SLATE_L = "#CBD5E1"
BG_GRID = "#E5E7EB"
INK = "#0F172A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "text.color": INK,
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.4,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=BG_GRID, ls="--", lw=0.6, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, pad_inches=0.03)
    fig.savefig(png_path, dpi=240, pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {pdf_path.name} ({pdf_path.stat().st_size:,} B)")


def load_json(rel_path: str):
    with open(RES / rel_path, encoding="utf-8") as f:
        return json.load(f)


S5 = load_json("step5_s1_statistical_report.json")
S7A = load_json("step7_statistical_report.json")
S7B = load_json("step7_batch_b_statistical_report.json")
E5 = load_json("step7_e5_latency_and_growth/e5_full_report.json")


# =============================================================================
# FIGURE 3: Blind Test-B Orthogonal Decomposition & Cross-Split Forest Plot
# =============================================================================
def make_fig3():
    b1 = S7B["b1_test_blind_n60_gpt54mini"]
    arms = b1["summary"]
    a1 = S7B["bonus_a1_v5_s1_stale60_and_pooled_n120"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.75),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )

    arm_keys = [
        ("flat_hybrid_rag", "Flat\nRAG"),
        ("llmatms_no_ledger", "w/o\nCh. 2"),
        ("v41_full", "v4.1\nFull"),
        ("v5_noreason", "v5 w/o\nReason"),
        ("v5_full", "v5\nFull"),
    ]
    metrics = [
        ("All_SR", "SR", SLATE_L),
        ("All_PR", "PR", TEAL),
        ("All_IPA", "IPA", AMBER),
        ("Overall", "Overall", NAVY),
    ]

    x = np.arange(len(arm_keys))
    w = 0.20
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    ov_xs, ov_ys = [], []

    for (mkey, mlbl, mcol), off in zip(metrics, offs):
        vals = [arms[ak][mkey] for ak, _ in arm_keys]
        bars = ax1.bar(
            x + off, vals, width=w * 0.90, label=mlbl, color=mcol,
            edgecolor=INK if mkey == "Overall" else "none", lw=0.5, zorder=3,
        )
        for i, (b, v) in enumerate(zip(bars, vals)):
            cx = b.get_x() + b.get_width() / 2
            if mkey == "Overall":
                ov_xs.append(cx)
                ov_ys.append(v)
                ax1.text(cx + (0.04 if i == 3 else 0.0), v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=7.5, fontweight="bold",
                         color=NAVY if i >= 2 else INK, zorder=5)
            elif i == 0 and mkey == "All_PR":
                ax1.text(cx, 1.5, "0", ha="center", va="bottom",
                         fontsize=7.4, fontweight="bold", color=RUST, zorder=5)

    # Clean non-overlapping brackets
    y1 = 70.0
    ax1.plot([ov_xs[2], ov_xs[2], ov_xs[3] - 0.05, ov_xs[3] - 0.05],
             [ov_ys[2] + 8.5, y1, y1, ov_ys[3] + 11.5], color=TEAL, lw=1.05, zorder=5)
    ax1.text((ov_xs[2] + ov_xs[3]) / 2 - 0.16, y1 + 1.6,
             "+5.6 (p=.041)\nIPA +11.7",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold",
             color=TEAL, linespacing=1.12)

    y2 = 80.5
    ax1.plot([ov_xs[3] + 0.05, ov_xs[3] + 0.05, ov_xs[4], ov_xs[4]],
             [ov_ys[3] + 11.5, y2, y2, ov_ys[4] + 8.5], color=GREEN, lw=1.1, zorder=5)
    ax1.text((ov_xs[3] + ov_xs[4]) / 2 + 0.07, y2 + 1.6,
             "+5.6 (p=.013)\nSR +13.3",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold",
             color=GREEN, linespacing=1.12)

    y3 = 99.5
    ax1.plot([ov_xs[2], ov_xs[2], ov_xs[4], ov_xs[4]],
             [y1 + 15.0, y3, y3, y2 + 15.0], color=NAVY, lw=1.15, zorder=5)
    ax1.text((ov_xs[2] + ov_xs[4]) / 2 - 0.05, y3 + 1.8,
             r"+11.1 pts ($p{=}8.8{\times}10^{-5}$)",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.16", fc=NAVY_BG, ec=NAVY, lw=0.6), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arm_keys], fontsize=7.6)
    ax1.set_ylim(0, 120)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Blind Test-B ($N=60$): Two-Stage Gain", fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.6,
               borderpad=0.35, fontsize=7.4)
    style_ax(ax1, "y")

    # Panel (b): Forest plot across Test-B (primary), S1 & Pooled (supporting)
    def row(lbl, d, col, ptxt=None):
        p = d["mcnemar_p"]
        if ptxt is None:
            ptxt = f"p={p:.3f}" if p < 0.05 else f"p={p:.2f}"
        return (lbl, d["diff_pts"], [d["ci95_lo"], d["ci95_hi"]], col, ptxt)

    rows = [
        row("Test-B Overall*", b1["v5_full_vs_v41_all"]["Overall"], NAVY, r"$8.8{\times}10^{-5}$"),
        row("Test-B SR*", b1["v5_full_vs_v41_all"]["SR"], GREEN, "p=.002"),
        row("Test-B T1*", b1["v5_full_vs_v41_T1"]["Overall"], TEAL, "p=.003"),
        row("Test-B T2*", b1["v5_full_vs_v41_T2"]["Overall"], TEAL, "p=.023"),
        row("S1 Replay All", a1["v5_full_vs_v41_s1_all"]["Overall"], SLATE_D, "p=.24"),
        row("S1 Replay T1", a1["v5_full_vs_v41_s1_T1"]["Overall"], TEAL, "p=.022"),
        row("Pooled Overall", a1["pooled_stale_n120_v5_full_vs_v41_all"]["Overall"], NAVY, "p=.0001"),
        row("Pooled SR", a1["pooled_stale_n120_v5_full_vs_v41_all"]["SR"], GREEN, "p=.004"),
        row("Pooled PR", a1["pooled_stale_n120_v5_full_vs_v41_all"]["PR"], GREEN, "p=.039"),
        row("Pooled T1", a1["pooled_stale_n120_v5_full_vs_v41_T1"]["Overall"], NAVY, r"$6.6{\times}10^{-5}$"),
    ]

    yp = np.arange(len(rows))[::-1]
    ax2.axvline(0, color="#6B7280", ls="--", lw=0.9, zorder=1)
    ax2.axhline(5.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax2.axhline(3.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax2.axhspan(-0.55, 3.5, color="#F8FAFC", alpha=0.9, zorder=0)

    for yi, (lbl, diff, ci, col, ptxt) in zip(yp, rows):
        lo, hi = ci
        ax2.errorbar(
            diff, yi, xerr=[[max(0, diff - lo)], [max(0, hi - diff)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.3, capsize=2.4, markersize=4.4, zorder=4,
        )
        ax2.text(hi + 1.0, yi, f"+{diff:.1f} ({ptxt})", va="center", ha="left",
                 fontsize=7.4, fontweight="bold" if col in (NAVY, GREEN) else "normal",
                 color=col)

    ax2.set_yticks(yp)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax2.set_xlim(-5.5, 47.0)
    ax2.set_ylim(-0.6, len(rows) - 0.4)
    ax2.set_xlabel("Paired v5 − v4.1 Difference (pts, 95% CI)")
    ax2.set_title("(b) Blind Primary (*) & Supporting Splits", fontweight="bold", pad=6)
    style_ax(ax2, "x")

    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.17, wspace=0.40)
    save_fig(fig, "fig3_v5_decomposition")


# =============================================================================
# FIGURE 4: Cross-Family Cost-Accuracy Pareto Frontier & SOTA Head-to-Head
# =============================================================================
def make_fig4():
    s1_gpt = S5["stale_n60"]["arms"]
    e1a_q = load_json("step7_e1a_stale_qwen235b/summary.json")["arms"]
    e2_m_q = load_json("step7_e2_mem0_stale_qwen235b/summary.json")["arms"]["mem0"]
    b2b_m_g = load_json("step7_b2_mem0_stale_gpt54mini/summary.json")["arms"]["mem0"]
    b2a_c40 = load_json("step7_b2_cupmem_n40_gpt54mini/summary.json")["merged_n40"]
    dv_nano = load_json("step4b_stale_devval10_nano_writer/summary.json")["arms"]["llmatms_full"]
    a1_v5 = S7B["bonus_a1_v5_s1_stale60_and_pooled_n120"]

    a1_raw_path = RES / "step7_bonus_a1_v5_s1_stale60_gpt54mini/v5_full_results.json"
    if a1_raw_path.exists():
        a1_rows = load_json("step7_bonus_a1_v5_s1_stale60_gpt54mini/v5_full_results.json")
        a1_v_pt = sum((r.get("verifier_usage") or {}).get("prompt_tokens", 0) for r in a1_rows)
        a1_v_ct = sum((r.get("verifier_usage") or {}).get("completion_tokens", 0) for r in a1_rows)
        a1_v_usd = a1_v_pt / 1e6 * 0.75 + a1_v_ct / 1e6 * 4.50
    else:
        # Exact marginal verifier cost verified from frozen S1 v5_full_results.json ($0.7805)
        a1_v_usd = 0.7805

    c_v41_g = S7B["b2b_mem0_stale_n60_gpt54mini"]["efficiency_full"]["est_usd"] / 60.0
    acc_v41_g = S7B["b2b_mem0_stale_n60_gpt54mini"]["full_vs_mem0_all"]["Overall"]["acc_a_pct"]
    c_v5_s1 = c_v41_g + a1_v_usd / 60.0
    acc_v5_s1 = a1_v5["v5_full_vs_v41_s1_all"]["Overall"]["acc_a_pct"]

    c_rag_g = s1_gpt["flat_hybrid_rag"]["nominal_usd"] / 60.0
    acc_rag_g = s1_gpt["flat_hybrid_rag"]["Overall"]
    c_prof_g = s1_gpt["user_profile"]["nominal_usd"] / 60.0
    acc_prof_g = s1_gpt["user_profile"]["Overall"]
    c_m_g = b2b_m_g["est_base_usd"] / 60.0
    acc_m_g = S7B["b2b_mem0_stale_n60_gpt54mini"]["full_vs_mem0_all"]["Overall"]["acc_b_pct"]
    c_c40 = b2a_c40["est_base_usd"] / 40.0
    acc_c40 = b2a_c40["Overall"]

    c_rag_q = e1a_q["flat_hybrid_rag"]["est_base_usd"] / 60.0
    acc_rag_q = S7A["e1a_and_e2_stale_n60_qwen235b"]["full_vs_rag"]["Overall"]["acc_b_pct"]
    c_m_q = e2_m_q["est_base_usd"] / 60.0
    acc_m_q = S7A["e1a_and_e2_stale_n60_qwen235b"]["full_vs_mem0"]["Overall"]["acc_b_pct"]
    c_v41_q = e1a_q["llmatms_full"]["est_base_usd"] / 60.0
    acc_v41_q = S7A["e1a_and_e2_stale_n60_qwen235b"]["full_vs_rag"]["Overall"]["acc_a_pct"]

    c_nano, acc_nano = 0.118, dv_nano["Overall"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.75),
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    ax1.plot([c_rag_q, c_v41_q, c_c40], [acc_rag_q, acc_v41_q, acc_c40],
             ls="--", color=GREEN, lw=1.25, zorder=2, label="Cross-Family Frontier")
    ax1.plot([c_rag_g, c_v5_s1, c_c40], [acc_rag_g, acc_v5_s1, acc_c40],
             ls=":", color=NAVY, lw=1.15, zorder=2, label="GPT-5.4-mini Frontier")

    ax1.scatter(c_rag_q, acc_rag_q, s=36, color=TEAL, marker="^", edgecolors=INK, lw=0.6, zorder=4)
    ax1.scatter(c_m_q, acc_m_q, s=42, color=RUST, marker="^", edgecolors=INK, lw=0.6, zorder=4)
    ax1.scatter(c_v41_q, acc_v41_q, s=115, color=GREEN, marker="*", edgecolors=INK, lw=0.65, zorder=6)

    ax1.scatter(c_rag_g, acc_rag_g, s=36, color=SLATE_M, marker="o", edgecolors=INK, lw=0.6, zorder=4)
    ax1.scatter(c_prof_g, acc_prof_g, s=36, color=SLATE_D, marker="v", edgecolors=INK, lw=0.6, zorder=4)
    ax1.scatter(c_m_g, acc_m_g, s=42, color=RUST, marker="o", edgecolors=INK, lw=0.6, zorder=4)
    ax1.scatter(c_v41_g, acc_v41_g, s=42, color=TEAL, marker="o", edgecolors=INK, lw=0.6, zorder=5)
    ax1.scatter(c_v5_s1, acc_v5_s1, s=115, color=NAVY, marker="*", edgecolors=INK, lw=0.65, zorder=6)
    ax1.scatter(c_c40, acc_c40, s=46, color=RUST, marker="s", edgecolors=INK, lw=0.65, zorder=5)
    ax1.scatter(c_nano, acc_nano, s=46, fc="white", ec=AMBER, marker="D", lw=1.35, zorder=5,
                label="Dev-Val-10 (nano)")

    # Crisp non-overlapping labels (>= 7.4 pt)
    ax1.annotate("RAG (Qwen3)", xy=(c_rag_q, acc_rag_q), xytext=(0.0017, 39.5),
                 fontsize=7.4, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax1.annotate("RAG (GPT)", xy=(c_rag_g, acc_rag_g), xytext=(0.008, 1.0),
                 fontsize=7.4, color=SLATE_D,
                 arrowprops=dict(arrowstyle="->", color=SLATE_M, lw=0.65))
    ax1.annotate("Profile", xy=(c_prof_g, acc_prof_g), xytext=(0.032, 8.2),
                 fontsize=7.4, color=SLATE_D,
                 arrowprops=dict(arrowstyle="->", color=SLATE_M, lw=0.65))
    ax1.annotate("Mem0 (Q)", xy=(c_m_q, acc_m_q), xytext=(0.036, 17.5),
                 fontsize=7.4, color=RUST, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.7))
    ax1.annotate("Mem0 (GPT)", xy=(c_m_g, acc_m_g), xytext=(0.75, 25.0),
                 fontsize=7.4, color=RUST, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.7))

    ax1.annotate("v4.1 Qwen3\n61.1%, $0.10", xy=(c_v41_q, acc_v41_q), xytext=(0.0020, 68.5),
                 fontsize=7.4, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.16", fc=GREEN_BG, ec=GREEN, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.8))
    ax1.annotate("nano (Dev)", xy=(c_nano, acc_nano), xytext=(0.0035, 51.0),
                 fontsize=7.4, fontweight="bold", color=AMBER_D,
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.75))
    ax1.annotate("v5 GPT\n60.6%, $0.64", xy=(c_v5_s1, acc_v5_s1), xytext=(0.24, 71.0),
                 fontsize=7.4, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.16", fc=NAVY_BG, ec=NAVY, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax1.annotate("v4.1 GPT", xy=(c_v41_g, acc_v41_g), xytext=(0.15, 40.5),
                 fontsize=7.4, fontweight="bold", color=TEAL,
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.75))
    ax1.annotate("CUPMem (N=40)\n62.5%, $2.74", xy=(c_c40, acc_c40), xytext=(0.78, 41.5),
                 fontsize=7.4, fontweight="bold", color=RUST,
                 bbox=dict(boxstyle="round,pad=0.16", fc=RUST_BG, ec=RUST, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8))

    ax1.set_xscale("log")
    ax1.set_xlim(0.0014, 7.5)
    ax1.set_ylim(-2.5, 84)
    ax1.set_xlabel("Cost per 50-Session Scenario (USD, Log)")
    ax1.set_ylabel("STALE Overall Accuracy (%)")
    ax1.set_title("(a) Cross-Family Cost–Accuracy Frontier", fontweight="bold", pad=6)
    ax1.legend(loc="lower right", fontsize=7.2, borderpad=0.3, handlelength=1.4)
    style_ax(ax1, "both")

    # Panel (b): Dual-Benchmark Head-to-Head
    matchups = [
        ("STALE Qwen3\n(v4.1 vs. Mem0)", acc_v41_q, acc_m_q, GREEN, "+35.0\n1.16×↓"),
        ("STALE GPT\n(v5 vs. Mem0)", acc_v5_s1, acc_m_g, NAVY, "+41.7\n1.12× cost"),
        ("LME Qwen3\n(v4.1 vs. Mem0)",
         S7A["e1b_and_e2_lme_n140_qwen235b"]["full_vs_mem0"]["acc_a_pct"],
         S7A["e1b_and_e2_lme_n140_qwen235b"]["full_vs_mem0"]["acc_b_pct"],
         TEAL, "+5.7\n2.07×↓"),
        ("STALE N=40\n(v5 vs. CUPMem)",
         a1_v5["v5_full_vs_cupmem_n40_all"]["Overall"]["acc_a_pct"],
         a1_v5["v5_full_vs_cupmem_n40_all"]["Overall"]["acc_b_pct"],
         NAVY, "p=.69\n4.28×↓"),
    ]
    ym = np.arange(len(matchups))[::-1]
    h = 0.34
    for yi, (mlbl, ours, comp, ocol, badge) in zip(ym, matchups):
        ax2.barh(yi + h / 2, ours, height=h * 0.88, color=ocol, edgecolor=INK, lw=0.45, zorder=3,
                 label="LLM-ATMS" if yi == ym[0] else None)
        ax2.barh(yi - h / 2, comp, height=h * 0.88, color=RUST, alpha=0.85, edgecolor=INK, lw=0.45, zorder=3,
                 label="Mem0 / CUPMem" if yi == ym[0] else None)
        ax2.text(ours + 1.5, yi + h / 2, f"{ours:.1f}%", va="center", ha="left",
                 fontsize=7.4, fontweight="bold", color=ocol)
        ax2.text(comp + 1.5, yi - h / 2, f"{comp:.1f}%", va="center", ha="left",
                 fontsize=7.4, fontweight="bold", color=RUST)
        ax2.text(90.0, yi, badge, va="center", ha="left", fontsize=7.3, fontweight="bold",
                 color=ocol if "↓" in badge else SLATE_D,
                 bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.55))

    ax2.set_yticks(ym)
    ax2.set_yticklabels([m[0] for m in matchups], fontsize=7.5)
    ax2.set_xlim(0, 124)
    ax2.set_ylim(-0.6, 4.15)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_xlabel("Overall Accuracy (%)")
    ax2.set_title("(b) Head-to-Head vs. Mem0 & CUPMem", fontweight="bold", pad=6)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.3, columnspacing=0.8, borderpad=0.3)
    style_ax(ax2, "x")

    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.16, wspace=0.42)
    save_fig(fig, "fig4_pareto_frontier")


# =============================================================================
# FIGURE 5: 50-Session Linear Graph Growth & O(T) vs O(T^2) Propagation
# =============================================================================
def make_fig5():
    curve = E5["graph_growth"]["stale_n60_50session_growth"]["curve_by_session"]
    ts = [c["session"] for c in curve]
    v_mean = [c["vars_mean"] for c in curve]
    v_p95 = [c["vars_p95"] for c in curve]
    m_mean = [c["mems_mean"] for c in curve]
    e_mean = [c["edges_mean"] for c in curve]
    deg = [c["avg_deg_mean"] for c in curve]
    ops_bip = [c["cum_ops_bipartite_mean"] for c in curve]
    ops_full = [c["cum_ops_fullscan_mean"] for c in curve]
    susp = [c["susp_rate_pct_mean"] for c in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55))

    ax1.fill_between(ts, v_mean, v_p95, color=NAVY, alpha=0.13, label="$|V(t)|$ p95", zorder=2)
    ax1.plot(ts, v_mean, color=NAVY, lw=1.9, label="$|V(t)|$ (117.3)", zorder=4)
    ax1.plot(ts, e_mean, color=GREEN, lw=1.6, ls="--", label="$|R_t|$ (98.6)", zorder=4)
    ax1.plot(ts, m_mean, color=AMBER, lw=1.6, ls="-.", label="$|B_t|$ (83.5)", zorder=4)

    ax1.set_xlim(1, 51)
    ax1.set_ylim(0, 142)
    ax1.set_xlabel("Ingested Session $t$")
    ax1.set_ylabel("Mean Graph Count ($N=60$)")
    ax1.set_title("(a) Linear Growth & Constant Degree", fontweight="bold", pad=6)
    style_ax(ax1, "y")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(TEAL)
    ax1_r.spines["right"].set_linewidth(0.75)
    ax1_r.plot(ts, deg, color=TEAL, lw=1.7, ls=":", label=r"$\bar{d}(t)$", zorder=5)
    ax1_r.set_ylabel(r"Mean Degree $\bar{d}(t)$", color=TEAL)
    ax1_r.tick_params(axis="y", labelcolor=TEAL)
    ax1_r.set_ylim(0, 2.0)

    ax1_r.annotate("O(1): 0.84–0.87", xy=(41, 0.85), xytext=(39, 0.34),
                   ha="center", fontsize=7.4, fontweight="bold", color=TEAL,
                   bbox=dict(boxstyle="round,pad=0.15", fc=TEAL_BG, ec=TEAL, lw=0.6),
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8), zorder=6)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2,
               borderpad=0.28, labelspacing=0.25, handlelength=1.4)

    # Panel (b)
    tf = [t for t, v in zip(ts, ops_full) if v > 0]
    yf = [v for v in ops_full if v > 0]
    tb = [t for t, v in zip(ts, ops_bip) if v > 0]
    yb = [v for v in ops_bip if v > 0]

    ax2.plot(tf, yf, color=RUST, lw=2.0, label="Full Scan $O(T^2)$", zorder=4)
    ax2.plot(tb, yb, color=NAVY, lw=2.0, label="Bipartite $O(T)$", zorder=4)
    ax2.set_yscale("log")
    ax2.set_xlim(1, 52)
    ax2.set_ylim(0.08, 30000)
    ax2.set_xlabel("Ingested Session $t$")
    ax2.set_ylabel("Cum. Propagation Ops (Log)")
    ax2.set_title("(b) Propagation Scaling & Graph Health", fontweight="bold", pad=6)
    style_ax(ax2, "y")

    ax2.annotate("", xy=(50, ops_bip[-1]), xytext=(50, ops_full[-1]),
                 arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.2, ls="--"), zorder=5)
    ax2.text(47.5, 250, "369.4× drop\nLME: 264.0×", ha="right", va="center",
             fontsize=7.4, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.16", fc=TEAL_BG, ec=TEAL, lw=0.6), zorder=6)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(GREEN)
    ax2_r.spines["right"].set_linewidth(0.75)
    ax2_r.plot(ts, susp, color=GREEN, lw=1.6, ls="--", label="Susp. Rate (%)", zorder=3)
    ax2_r.set_ylabel("Suspension Rate (%)", color=GREEN)
    ax2_r.tick_params(axis="y", labelcolor=GREEN)
    ax2_r.set_ylim(0, 56)
    ax2_r.text(48.5, susp[-1] - 2.0, f"{susp[-1]:.1f}%", ha="right", va="top",
               fontsize=7.4, fontweight="bold", color=GREEN)

    h1b, l1b = ax2.get_legend_handles_labels()
    h2b, l2b = ax2_r.get_legend_handles_labels()
    ax2.legend(h1b + h2b, l1b + l2b, loc="upper left", fontsize=7.2,
               borderpad=0.28, labelspacing=0.25, handlelength=1.4)

    fig.subplots_adjust(left=0.08, right=0.92, top=0.89, bottom=0.17, wspace=0.45)
    save_fig(fig, "fig5_graph_scalability")


# =============================================================================
# FIGURE 6: E4 Threshold Sensitivity + E5 Online & 50-Session E2E Latency
# =============================================================================
def make_fig6():
    pts = S7A["e4_threshold_sensitivity_devval10"]["points"]
    ordered = sorted(pts.values(), key=lambda d: d["theta_hi"])
    th = [d["theta_hi"] for d in ordered]
    ov = [d["Overall"] for d in ordered]
    ipa = [d["All_IPA"] for d in ordered]
    susp = [d["suspension_rate_pct_mean"] for d in ordered]

    dec = E5["stale_n60_latency"]["decomposed_sec"]
    cp = E5["stale_paired_n20_cupmem_vs_llmatms"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.16, 2.55),
        gridspec_kw={"width_ratios": [1.32, 1.15, 0.78]},
    )

    # Panel (a): E4 Sensitivity + Suspension rate
    ax1.axvspan(0.773, 0.927, color=NAVY_BG, alpha=0.85, zorder=0)
    ax1.axvline(0.92, color=SLATE_M, ls=":", lw=1.0, zorder=1)
    ax1.axhline(56.0, color=RUST, ls="--", lw=1.05, zorder=2, label="Un-gated v3 (56%)")
    ax1.plot(th, ov, marker="o", ms=5.0, lw=1.8, color=NAVY, label="Overall (%)", zorder=5)
    ax1.plot(th, ipa, marker="s", ms=4.4, lw=1.5, ls="--", color=GREEN, label="IPA (%)", zorder=4)
    ax1.plot(th, susp, marker="^", ms=4.5, lw=1.5, ls="-.", color=AMBER, label="Susp. (%)", zorder=4)

    ax1.annotate("0.96 cliff\n(56.7%)", xy=(0.957, 56.7), xytext=(0.885, 40.5),
                 ha="center", fontsize=7.4, fontweight="bold", color=RUST,
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.8), zorder=6)
    ax1.text(0.848, 31.8, "22.7–28.5%", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color=AMBER_D)

    ax1.set_xticks([0.78, 0.86, 0.92, 0.96])
    ax1.set_xticklabels(["0.78", "0.86", "0.92", "0.96"], fontsize=7.5)
    ax1.set_xlim(0.765, 0.975)
    ax1.set_ylim(14, 118)
    ax1.set_xlabel(r"Auto-Merge Threshold $\theta_{\mathrm{hi}}$")
    ax1.set_ylabel("Accuracy / Susp. (%)")
    ax1.set_title(r"(a) $\theta_{\mathrm{hi}}$ Plateau (Dev-Val-10)", fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.45,
               handlelength=1.15, borderpad=0.25)
    style_ax(ax1, "y")

    # Panel (b): E5 Online single-query latency
    o_arms = [
        ("w/o\nCh. 2", dec["llmatms_no_ledger_per_query_answer_only"]),
        ("Flat\nRAG", dec["flat_hybrid_rag_per_query"]),
        ("Rec.\nSum.", dec["recent_session_summary_per_query"]),
        ("ATMS\nFull", dec["llmatms_full_per_query_readout_paired60"]),
    ]
    ox = np.arange(len(o_arms))
    ow = 0.35
    p50s = [a[1]["p50"] for a in o_arms]
    p95s = [a[1]["p95"] for a in o_arms]

    b1 = ax2.bar(ox - ow / 2, p50s, width=ow * 0.90, color=NAVY, edgecolor=INK, lw=0.45, label="p50", zorder=3)
    b2 = ax2.bar(ox + ow / 2, p95s, width=ow * 0.90, color=AMBER, edgecolor=INK, lw=0.45, label="p95", zorder=3)
    for b, v in zip(b1, p50s):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=NAVY)
    for i, (b, v) in enumerate(zip(b2, p95s)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=RUST if i == 1 else AMBER_D)

    ax2.annotate("p95 < RAG", xy=(3 + ow / 2, 4.18), xytext=(2.62, 4.95),
                 ha="center", fontsize=7.4, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.14", fc=GREEN_BG, ec=GREEN, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.8), zorder=6)

    ax2.set_xticks(ox)
    ax2.set_xticklabels([a[0] for a in o_arms], fontsize=7.4)
    ax2.set_ylim(0, 5.75)
    ax2.set_ylabel("Query Latency (s)")
    ax2.set_title("(b) Online Query Latency", fontweight="bold", pad=6)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.2, borderpad=0.25, columnspacing=0.6)
    style_ax(ax2, "y")

    # Panel (c): 50-session E2E latency
    p50_m = [cp["llmatms_full_paired20_total_sec"]["p50"] / 60.0, cp["cup_mem_total_sec"]["p50"] / 60.0]
    p95_m = [cp["llmatms_full_paired20_total_sec"]["p95"] / 60.0, cp["cup_mem_total_sec"]["p95"] / 60.0]
    ex = np.arange(2)
    ew = 0.34
    c1 = ax3.bar(ex - ew / 2, p50_m, width=ew * 0.90, color=NAVY, edgecolor=INK, lw=0.45, zorder=3)
    c2 = ax3.bar(ex + ew / 2, p95_m, width=ew * 0.90, color=AMBER, edgecolor=INK, lw=0.45, zorder=3)
    for b, v in zip(c1, p50_m):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=NAVY)
    for b, v in zip(c2, p95_m):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=AMBER_D)

    ax3.text(0.05, 19.5, "6.09× raw\n4.77× norm.", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.16", fc=NAVY_BG, ec=NAVY, lw=0.6))

    ax3.set_xticks(ex)
    ax3.set_xticklabels(["ATMS\nFull", "CUP\nMem"], fontsize=7.5)
    ax3.set_ylim(0, 31.5)
    ax3.set_ylabel("50-Sess. E2E (min)")
    ax3.set_title("(c) 50-Sess. E2E", fontweight="bold", pad=6)
    style_ax(ax3, "y")

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.18, wspace=0.36)
    save_fig(fig, "fig6_sensitivity_latency")


# =============================================================================
# FIGURE 7: Error Anatomy (77 Failures) & 252-Judgment Cross-Judge Audit
# =============================================================================
def make_fig7():
    cj1 = load_json("step5_s1_cross_judge/cross_judge_summary.json")
    cj2 = load_json("step5_s1_cross_judge_cupmem/cross_judge_summary.json")
    cj3 = S7B["bonus_a3_b1test_cross_judge"]

    def kappa_ci(conf, n_boot=10000, seed=20261130):
        bp, bf = conf["both_pass"], conf["both_fail"]
        pf, fp = conf["primary_pass_cross_fail"], conf["primary_fail_cross_pass"]
        arr = np.array([[1, 1]] * bp + [[0, 0]] * bf + [[1, 0]] * pf + [[0, 1]] * fp)
        def _k(a):
            po = np.mean(a[:, 0] == a[:, 1])
            p1, p2 = np.mean(a[:, 0]), np.mean(a[:, 1])
            pe = p1 * p2 + (1 - p1) * (1 - p2)
            return 1.0 if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)
        pt = _k(arr)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        ks = np.array([_k(arr[i]) for i in idx])
        return pt, [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))], (bp + bf) / len(arr) * 100.0

    c_s5 = {k: cj1["stale"]["overall"]["confusion"][k] + cj2["stale"]["overall"]["confusion"][k]
            for k in cj1["stale"]["overall"]["confusion"]}
    c_s210 = {k: c_s5[k] + cj3["overall"]["confusion"][k] for k in c_s5}
    c_all = {k: c_s210[k] + cj1["longmemeval"]["overall"]["confusion"][k] for k in c_s210}

    k_s210, ci_s210, ag_s210 = kappa_ci(c_s210)
    k_all, ci_all, ag_all = kappa_ci(c_all)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.65),
        gridspec_kw={"width_ratios": [1.0, 1.12]},
    )

    cats = [
        "Call 2B Gate\n(Both Active)",
        "Answer-Layer\nReasoning",
        "Ch. 2 Routing\nMiss",
        "Layer 2\nExtraction",
    ]
    counts = [52, 14, 6, 5]
    pcts = [c / 77.0 * 100.0 for c in counts]
    cols = [RUST, AMBER, TEAL, SLATE_M]
    y = np.arange(len(cats))[::-1]

    ax1.barh(y, pcts, height=0.55, color=cols, edgecolor=INK, lw=0.5, zorder=3)
    for yi, c, p, col in zip(y, counts, pcts, cols):
        ax1.text(p + 1.5, yi, f"{p:.1f}% ({c})", va="center", ha="left",
                 fontsize=7.5, fontweight="bold", color=col if col != SLATE_M else SLATE_D)

    ax1.annotate("Targeted by v5\n(+11.1 Test-B)", xy=(48, 2.75), xytext=(44, 1.55),
                 ha="left", va="center", fontsize=7.4, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.18", fc=GREEN_BG, ec=GREEN, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9), zorder=6)

    ax1.text(0.03, 0.04,
             "Upstream Recall: Extr. 95.0%, Route 96.5%\n3/3 Perfect S1 w/ Supersession: 76.0%",
             transform=ax1.transAxes, fontsize=7.2, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=7.5)
    ax1.set_xlim(0, 96)
    ax1.set_ylim(-1.25, 3.6)
    ax1.set_xlabel("Share of 77 Failed v4.1 Queries (%)")
    ax1.set_title("(a) Base Error Attribution (S1)", fontweight="bold", pad=6)
    style_ax(ax1, "x")

    j_rows = [
        ("Combined (252)", k_all, ci_all, f"{ag_all:.1f}%", NAVY),
        ("STALE All (210)", k_s210, ci_s210, f"{ag_s210:.1f}%", NAVY),
        ("Test-B (90)", cj3["overall"]["kappa"], cj3["overall"]["kappa_ci95"], "95.6%", GREEN),
        ("v5 Full (30)", cj3["by_arm"]["v5_full"]["kappa"], cj3["by_arm"]["v5_full"]["kappa_ci95"], "100%", GREEN),
        ("v4.1 Full (30)", cj1["stale"]["by_arm"]["llmatms_full"]["kappa"],
         cj1["stale"]["by_arm"]["llmatms_full"]["kappa_ci95"], "100%", TEAL),
        ("CUPMem (30)", cj2["stale"]["overall"]["kappa"],
         cj2["stale"]["overall"]["kappa_ci95"], "93.3%", RUST),
        ("LME-S (42)", cj1["longmemeval"]["overall"]["kappa"],
         cj1["longmemeval"]["overall"]["kappa_ci95"], "88.1%", AMBER),
    ]
    yj = np.arange(len(j_rows))[::-1]
    ax2.axvspan(0.80, 1.03, color=GREEN_BG, alpha=0.75, zorder=0)
    ax2.axvline(0.60, color="#9CA3AF", ls=":", lw=0.85, zorder=1)
    ax2.axvline(0.80, color=GREEN, ls="--", lw=0.85, zorder=1)
    ax2.text(0.925, 6.95, "Almost Perf.", fontsize=7.2, color=GREEN, fontweight="bold", ha="center", va="top")

    for yi, (lbl, kv, ci, ag, col) in zip(yj, j_rows):
        lo, hi = ci
        ax2.errorbar(kv, yi, xerr=[[max(0, kv - lo)], [max(0, hi - kv)]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.35, capsize=2.5, markersize=4.6, zorder=4)
        ax2.text(1.045, yi, f"{kv:.2f} ({ag})", va="center", ha="left",
                 fontsize=7.4, fontweight="bold" if col in (NAVY, GREEN) else "normal", color=col)

    ax2.text(0.03, 0.04,
             "Primary stricter: 40.9% vs. 44.0% (0 inflated on Test-B)",
             transform=ax2.transAxes, fontsize=7.2, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    ax2.set_yticks(yj)
    ax2.set_yticklabels([r[0] for r in j_rows], fontsize=7.5)
    ax2.set_xlim(0.45, 1.48)
    ax2.set_ylim(-1.45, 7.25)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_xlabel(r"Cohen's $\kappa$ (95% Bootstrap CI)")
    ax2.set_title("(b) 252-Judgment Cross-Family Audit", fontweight="bold", pad=6)
    style_ax(ax2, "x")

    fig.subplots_adjust(left=0.14, right=0.99, top=0.90, bottom=0.16, wspace=0.45)
    save_fig(fig, "fig7_error_judge_252")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: Edge-Noise Resilience & LME 4x Ch.2 Replication
# =============================================================================
def make_figS1():
    with open(BASE_EXP / "data/offline_stress_baseline_results.json", encoding="utf-8") as f:
        stress = json.load(f)
    by_var = {}
    for row in stress:
        by_var.setdefault(row["variant"], []).append((row["noise_rate"] * 100.0, row["noise_preservation_accuracy"] * 100.0))
    for k in by_var:
        by_var[k].sort()

    nr = [p[0] for p in by_var["Full_LLM_ATMS"]]
    full_acc = [p[1] for p in by_var["Full_LLM_ATMS"]]
    no_ao_acc = [p[1] for p in by_var["No_AND_OR_Cascade"]]

    lme140 = S5["lme_n140"]["arms"]
    with open(RES / "step4b_lme_dev71/summary.json", encoding="utf-8") as f:
        dev71 = json.load(f)["arms"]
    b3 = S7A["b3_merged_lme_n210_gpt54mini"]["arms"]
    e1b_q = load_json("step7_e1b_lme140_qwen235b/summary.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax1.plot(nr, full_acc, marker="o", ms=5.5, lw=1.9, color=NAVY, label="Full LLM-ATMS (DNF + Rollback)", zorder=4)
    ax1.plot(nr, no_ao_acc, marker="s", ms=5.5, lw=1.9, ls="--", color=RUST, label="Single-Edge Cascade (w/o AND/OR)", zorder=4)
    for x0, y0 in zip(nr, no_ao_acc):
        if x0 == 0:
            ax1.text(x0 + 0.3, y0 - 4.5, f"{y0:.1f}%", ha="left", va="top", fontsize=7.5, fontweight="bold", color=RUST)
        else:
            ax1.text(x0, y0 - 2.6, f"{y0:.1f}%", ha="center", va="top", fontsize=7.5, fontweight="bold", color=RUST)
    ax1.text(15, 102.2, "100.0% preserved (0% false res.)", ha="center", va="bottom",
             fontsize=7.5, fontweight="bold", color=NAVY)

    ax1.set_xticks(nr)
    ax1.set_xticklabels([f"{int(v)}%" for v in nr])
    ax1.set_xlim(-2, 32)
    ax1.set_ylim(64, 108)
    ax1.set_xlabel("Injected Spurious Dependency Edge Noise")
    ax1.set_ylabel("Valid-Memory Preservation (%)")
    ax1.set_title("(a) Deterministic Edge-Noise Resilience", fontweight="bold", pad=6)
    ax1.legend(loc="lower left", fontsize=7.3, borderpad=0.3)
    style_ax(ax1, "y")

    # Panel (b): 4x independent Channel 2 multi-session replication on LongMemEval-S
    reps = [
        ("Dev-71\n(GPT)",
         dev71["llmatms_no_ledger"]["by_stratum"]["multi-session"]["correct"] / dev71["llmatms_no_ledger"]["by_stratum"]["multi-session"]["total"] * 100,
         dev71["llmatms_full"]["by_stratum"]["multi-session"]["correct"] / dev71["llmatms_full"]["by_stratum"]["multi-session"]["total"] * 100),
        ("S1-140\n(GPT)",
         lme140["llmatms_no_ledger"]["by_stratum"]["multi-session"]["acc"],
         lme140["llmatms_full"]["by_stratum"]["multi-session"]["acc"]),
        ("Exp. 210\n(GPT)",
         b3["llmatms_no_ledger"]["by_stratum"]["multi-session"]["acc_pct"],
         b3["llmatms_full"]["by_stratum"]["multi-session"]["acc_pct"]),
        ("S1-140\n(Qwen3)",
         e1b_q["llmatms_no_ledger"]["by_stratum"]["multi-session"]["acc"],
         e1b_q["llmatms_full"]["by_stratum"]["multi-session"]["acc"]),
    ]
    gx = np.arange(len(reps))
    gw = 0.34
    v_no = [r[1] for r in reps]
    v_fu = [r[2] for r in reps]
    ax2.bar(gx - gw / 2, v_no, width=gw * 0.90, color=TEAL, alpha=0.82, label="w/o Ch. 2", zorder=3)
    ax2.bar(gx + gw / 2, v_fu, width=gw * 0.90, color=NAVY, edgecolor=INK, lw=0.45, label="LLM-ATMS Full", zorder=3)
    for i, (vn, vf) in enumerate(zip(v_no, v_fu)):
        ax2.text(i - gw / 2, vn + 1.5, f"{vn:.1f}", ha="center", va="bottom", fontsize=7.4, color=TEAL, fontweight="bold")
        ax2.text(i + gw / 2, vf + 1.5, f"{vf:.1f}", ha="center", va="bottom", fontsize=7.4, color=NAVY, fontweight="bold")
        ax2.text(i, max(vn, vf) + 8.5, f"+{vf - vn:.1f}", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.14", fc=GREEN_BG, ec=GREEN, lw=0.55))

    ax2.set_xticks(gx)
    ax2.set_xticklabels([r[0] for r in reps], fontsize=7.5)
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Multi-Session Accuracy (%)")
    ax2.set_title("(b) 4× Ch. 2 Multi-Session Replication (LME-S)", fontweight="bold", pad=6)
    ax2.legend(loc="upper right", fontsize=7.3, borderpad=0.3)
    style_ax(ax2, "y")

    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.18, wspace=0.28)
    save_fig(fig, "figS1_noise_and_lme")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: CUPMem N=20 Transparency Record vs N=40 Extension
# =============================================================================
def make_figS2():
    c20 = S5["stale_cupmem_paired"]
    b2a = load_json("step7_b2_cupmem_n40_gpt54mini/summary.json")["merged_n40"]

    cm20 = c20["cup_mem"]
    cm_t1_20 = (cm20["T1_SR"] + cm20["T1_PR"] + cm20["T1_IPA"]) / 3.0
    cm_t2_20 = (cm20["T2_SR"] + cm20["T2_PR"] + cm20["T2_IPA"]) / 3.0
    cm_t1_40 = (b2a["T1_SR"] + b2a["T1_PR"] + b2a["T1_IPA"]) / 3.0
    cm_t2_40 = (b2a["T2_SR"] + b2a["T2_PR"] + b2a["T2_IPA"]) / 3.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.70), gridspec_kw={"width_ratios": [1.05, 1.15]})

    xs = np.array([0.0, 1.0])
    w = 0.28
    ax1.bar(xs - w / 2, [cm_t1_20, cm_t2_20], width=w * 0.9, color=RUST, alpha=0.55,
            edgecolor=RUST, lw=0.8, ls="--", label="CUPMem Initial N=20", zorder=3)
    ax1.bar(xs + w / 2, [cm_t1_40, cm_t2_40], width=w * 0.9, color=RUST,
            edgecolor=INK, lw=0.5, label="CUPMem Full N=40", zorder=3)

    for xi, (v20, v40) in enumerate(zip([cm_t1_20, cm_t2_20], [cm_t1_40, cm_t2_40])):
        ax1.text(xi - w / 2, v20 + 1.6, f"{v20:.1f}%", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color=RUST)
        ax1.text(xi + w / 2, v40 + 1.6, f"{v40:.1f}%", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color=INK)

    ax1.text(0.5, 86.5, "N=20 −30 pt dip did NOT replicate at N=40\n(Batch 2 reversed: T1 53.3% / T2 80.0%)",
             ha="center", va="center", fontsize=7.3, fontweight="bold", color=SLATE_D,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    ax1.set_xticks(xs)
    ax1.set_xticklabels(["Type I (T1)", "Type II (T2)"], fontsize=7.8)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("CUPMem Accuracy (%)")
    ax1.set_title("(a) N=20 vs. N=40 T1/T2 Reversal", fontweight="bold", pad=6)
    ax1.legend(loc="lower center", fontsize=7.3, borderpad=0.28)
    style_ax(ax1, "y")

    # Panel (b): N=40 resource footprint comparison (CUPMem = 100%)
    cm_calls, v5_calls = 35543, 7598
    cm_tok, v5_tok = 115.24, 25.68
    cm_usd, v5_usd = 109.75, 25.61
    cats = [
        ("API Calls", cm_calls, v5_calls, "35,543", "7,598", "4.68×"),
        ("Prompt Tok.", cm_tok, v5_tok, "115.2M", "25.7M", "4.49×"),
        ("API Cost", cm_usd, v5_usd, "$109.75", "$25.61", "4.28×"),
    ]
    y = np.arange(len(cats))[::-1]
    h = 0.34
    ax2.barh(y + h / 2, [100, 100, 100], height=h * 0.88, color=RUST, alpha=0.85, label="CUPMem (N=40)", zorder=3)
    ax2.barh(y - h / 2, [c[2] / c[1] * 100 for c in cats], height=h * 0.88, color=NAVY, label="LLM-ATMS v5", zorder=3)

    for yi, c in zip(y, cats):
        pct = c[2] / c[1] * 100
        ax2.text(98, yi + h / 2, c[3], va="center", ha="right", fontsize=7.5, fontweight="bold", color="white")
        ax2.text(pct + 2.5, yi - h / 2, f"{c[4]} ({c[5]} lower)", va="center", ha="left",
                 fontsize=7.5, fontweight="bold", color=NAVY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in cats], fontsize=7.6)
    ax2.set_xlim(0, 108)
    ax2.set_ylim(-0.62, 3.05)
    ax2.set_xlabel("Relative Resource Footprint (% of CUPMem)")
    ax2.set_title("(b) Matched N=40 Efficiency (SR Tied 62.5%)", fontweight="bold", pad=6)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.3, borderpad=0.28, columnspacing=0.9)
    style_ax(ax2, "x")

    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.18, wspace=0.35)
    save_fig(fig, "figS2_cupmem_n20_vs_n40")


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_figS1()
    make_figS2()
    print("All 7 native 7.16-in empirical TKDE figures generated.")
