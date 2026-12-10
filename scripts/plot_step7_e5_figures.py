"""Generate publication-grade vector figures for Step 7 E5 (Latency & 50-Session Graph Growth).

Outputs (saved under results/step7_e5_latency_and_growth/ so thesis archive stays untouched):
  - fig_e5_latency_p50_p95.pdf / .png
  - fig_e5_50session_graph_growth.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E5_DIR = ROOT / "results/step7_e5_latency_and_growth"
REPORT_PATH = E5_DIR / "e5_full_report.json"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def plot_latency(rep: dict) -> None:
    d = rep["stale_n60_latency"]["decomposed_sec"]
    p20 = rep["stale_paired_n20_cupmem_vs_llmatms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)

    # Panel A: Online per-query readout latency (p50 & p95) on STALE N=60
    methods = [
        "LLM-ATMS\n(No Ledger)",
        "Flat Hybrid\nRAG",
        "Recent\nSummary",
        "LLM-ATMS\n(Full)",
    ]
    p50s = [
        d["llmatms_no_ledger_per_query_answer_only"]["p50"],
        d["flat_hybrid_rag_per_query"]["p50"],
        d["recent_session_summary_per_query"]["p50"],
        d["llmatms_full_per_query_readout_paired60"]["p50"],
    ]
    p95s = [
        d["llmatms_no_ledger_per_query_answer_only"]["p95"],
        d["flat_hybrid_rag_per_query"]["p95"],
        d["recent_session_summary_per_query"]["p95"],
        d["llmatms_full_per_query_readout_paired60"]["p95"],
    ]
    x = np.arange(len(methods))
    w = 0.34
    b1 = ax1.bar(x - w / 2, p50s, w, label="p50 (Median)", color="#2B5B84", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, p95s, w, label="p95 (Tail)", color="#D97736", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}s", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.set_ylabel("Online Query Latency (seconds)")
    ax1.set_ylim(0, 4.7)
    ax1.set_title("(a) Online Readout Latency (STALE N=60)")
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 50-Session End-to-End Scenario Latency (Paired N=20, CUP-Mem vs LLM-ATMS)
    m2 = ["LLM-ATMS\n(Full, N=20)", "CUP-Mem\n(Official, N=20)"]
    p50_2 = [p20["llmatms_full_paired20_total_sec"]["p50"] / 60.0, p20["cup_mem_total_sec"]["p50"] / 60.0]
    p95_2 = [p20["llmatms_full_paired20_total_sec"]["p95"] / 60.0, p20["cup_mem_total_sec"]["p95"] / 60.0]
    x2 = np.arange(len(m2))
    b3 = ax2.bar(x2 - w / 2, p50_2, w, label="p50 (Median)", color="#2B5B84", edgecolor="black", linewidth=0.5)
    b4 = ax2.bar(x2 + w / 2, p95_2, w, label="p95 (Tail)", color="#D97736", edgecolor="black", linewidth=0.5)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}m", ha="center", va="bottom", fontsize=8)
    ax2.annotate(
        "6.09x faster (p50)\n4.77x normalized by calls",
        xy=(0, p50_2[0] + 1.2),
        xytext=(0.12, 16.5),
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FB", ec="#667788", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#445566", lw=0.8),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m2)
    ax2.set_ylabel("50-Session End-to-End Time (minutes)")
    ax2.set_ylim(0, 31)
    ax2.set_title("(b) 50-Session End-to-End Latency (Paired N=20)")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(E5_DIR / "fig_e5_latency_p50_p95.pdf", bbox_inches="tight")
    fig.savefig(E5_DIR / "fig_e5_latency_p50_p95.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_growth(rep: dict) -> None:
    curve = rep["graph_growth"]["stale_n60_50session_growth"]["curve_by_session"]
    sessions = [c["session"] for c in curve]
    v_mean = [c["vars_mean"] for c in curve]
    v_p95 = [c["vars_p95"] for c in curve]
    m_mean = [c["mems_mean"] for c in curve]
    e_mean = [c["edges_mean"] for c in curve]
    deg = [c["avg_deg_mean"] for c in curve]
    susp = [c["susp_rate_pct_mean"] for c in curve]
    ops_bip = [c["cum_ops_bipartite_mean"] for c in curve]
    ops_scan = [c["cum_ops_fullscan_mean"] for c in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=300)

    # Panel A: Linear Graph Size & Constant Sparsity
    ax1.plot(sessions, v_mean, color="#1F4E79", lw=2.0, label=r"World-State Vars $|V(t)|$ (mean)")
    ax1.fill_between(sessions, v_mean, v_p95, color="#1F4E79", alpha=0.14, label=r"$|V(t)|$ up to p95")
    ax1.plot(sessions, e_mean, color="#2E7D32", lw=1.7, ls="--", label=r"Bipartite Edges $|E(t)|$")
    ax1.plot(sessions, m_mean, color="#B85D19", lw=1.7, ls="-.", label=r"Derived Memories $|M(t)|$")
    ax1.set_xlabel("Ingested Session Index $t$")
    ax1.set_ylabel("Graph Count (Mean across N=60)")
    ax1.set_xlim(1, 50)
    ax1.set_ylim(0, 140)
    ax1.grid(linestyle="--", alpha=0.32)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(sessions, deg, color="#6A1B9A", lw=1.5, ls=":", label=r"Avg Var Degree $\bar{d}(t)$")
    ax1b.set_ylabel(r"Avg Variable Degree $\bar{d}(t)$", color="#6A1B9A")
    ax1b.tick_params(axis="y", labelcolor="#6A1B9A")
    ax1b.set_ylim(0.0, 2.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left", fontsize=7.6)
    ax1.set_title("(a) Linear Graph Growth & Constant $O(1)$ Sparsity")

    # Panel B: O(T) vs O(T^2) Cumulative Propagation Ops & Healthy Suspension Rate
    ax2.plot(sessions, ops_scan, color="#C0392B", lw=2.0, label="Full-Scan Ablation $O(T^2)$")
    ax2.plot(sessions, ops_bip, color="#1F4E79", lw=2.2, label="Bipartite Index $O(T)$ (369.4x fewer)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Ingested Session Index $t$")
    ax2.set_ylabel("Cumulative Propagation Scan Ops (log)")
    ax2.set_xlim(1, 50)
    ax2.set_ylim(0.1, 80000)
    ax2.grid(linestyle="--", alpha=0.32)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(sessions, susp, color="#2E7D32", lw=1.5, ls="--", label="Derived Memory Suspension Rate (%)")
    ax2b.set_ylabel("Suspension Rate (%)", color="#2E7D32")
    ax2b.tick_params(axis="y", labelcolor="#2E7D32")
    ax2b.set_ylim(0, 40)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=False, loc="upper left", fontsize=7.6)
    ax2.set_title("(b) Propagation Ops Scaling & Graph Health")

    fig.tight_layout()
    fig.savefig(E5_DIR / "fig_e5_50session_graph_growth.pdf", bbox_inches="tight")
    fig.savefig(E5_DIR / "fig_e5_50session_graph_growth.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    plot_latency(rep)
    plot_growth(rep)
    print("E5_FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
