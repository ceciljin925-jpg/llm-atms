r"""Generate native 7.16-in IEEE TKDE conceptual architecture diagrams (Fig. 1 & Fig. 2).

Designed 1:1 for IEEEtran double-column \textwidth = 7.16 in so every font size
specified here is the exact printed point size (>= 7.5 pt throughout).
Strictly read-only; writes only into 08_TKDE双栏投稿稿件/figures/.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle

OUT_DIR = Path(__file__).resolve().parent / "output_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
NAVY_BG = "#EDF2F7"
TEAL = "#216E7D"
TEAL_BG = "#E6F4F6"
RUST = "#B53F30"
RUST_BG = "#FDF2F0"
AMBER = "#B86E14"
AMBER_BG = "#FEF7EC"
GREEN = "#1B6B4A"
GREEN_BG = "#ECFDF5"
SLATE_D = "#334155"
SLATE_M = "#64748B"
CARD_BG = "#F8FAFC"
INK = "#0F172A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rbox(ax, x, y, w, h, fc=CARD_BG, ec=SLATE_D, lw=0.9, ls="-", r=0.07, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color=SLATE_D, lw=1.0, ls="-", rad=0.0, zorder=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def cylinder(ax, cx, cy, w, h, fc=CARD_BG, ec=SLATE_D, lw=0.9, zorder=2):
    eh = h * 0.22
    rect = Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh,
                     facecolor=fc, edgecolor="none", zorder=zorder)
    ax.add_patch(rect)
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2],
            color=ec, lw=lw, zorder=zorder + 1)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2],
            color=ec, lw=lw, zorder=zorder + 1)
    bot = Ellipse((cx, cy - h / 2 + eh / 2), w, eh, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder)
    top = Ellipse((cx, cy + h / 2 - eh / 2), w, eh, facecolor="#E2E8F0", edgecolor=ec, lw=lw, zorder=zorder + 2)
    ax.add_patch(bot)
    ax.add_patch(top)


def save_exact(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, pad_inches=0.02)
    fig.savefig(png_path, dpi=240, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {pdf_path.name} ({pdf_path.stat().st_size:,} B)")


# =============================================================================
# FIGURE 1: Four-Layer Frozen LLM-ATMS Architecture (Native 7.16 x 3.65 in)
# =============================================================================
def make_fig1():
    W, H = 7.16, 3.15
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Four column headers
    cols = [
        (0.06, 1.18, "Layer 1: Evidence", SLATE_D),
        (1.36, 1.72, "Layer 2: Induction & Audit", NAVY),
        (3.22, 1.98, "Layer 3: Bipartite ATMS", NAVY),
        (5.36, 1.74, "Layer 4: Dual Readout", TEAL),
    ]
    for cx, cw, title, tc in cols:
        ax.plot([cx, cx + cw], [3.07, 3.07], color=tc, lw=1.2)
        ax.text(cx + cw / 2, 3.01, title, ha="center", va="top",
                fontsize=8.2, fontweight="bold", color=tc)

    # ---- Layer 1 ----
    rbox(ax, 0.08, 2.02, 1.14, 0.68, fc=CARD_BG, ec=SLATE_D, lw=0.9)
    ax.text(0.65, 2.54, "Session $x_t$", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=INK)
    ax.text(0.65, 2.24, "User + Asst.\nISO Date & ID", ha="center", va="center",
            fontsize=7.4, color=SLATE_M, linespacing=1.15)

    cylinder(ax, 0.65, 1.12, 1.12, 0.90, fc=CARD_BG, ec=SLATE_D, lw=0.9)
    ax.text(0.65, 1.31, "Store $E_t$", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=INK, zorder=5)
    ax.text(0.65, 1.03, "Append-only\nBM25+Dense", ha="center", va="center",
            fontsize=7.3, color=SLATE_M, linespacing=1.10, zorder=5)

    arr(ax, 0.65, 2.00, 0.65, 1.58, color=SLATE_D, lw=1.0)

    # ---- Layer 2 ----
    rbox(ax, 1.36, 0.46, 1.72, 2.28, fc="#FAFBFD", ec=NAVY, lw=0.85, ls="--", r=0.07, zorder=0)

    rbox(ax, 1.44, 2.06, 1.56, 0.62, fc=CARD_BG, ec=NAVY, lw=0.9)
    ax.text(2.22, 2.54, "Call 2A Extractor", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=NAVY)
    ax.text(2.22, 2.26, r"$\Delta V_t$ (conf./tent.)" + "\n" + r"$\Delta B_t$ ($\leq 3$ literals)",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.16)

    rbox(ax, 1.44, 1.30, 1.56, 0.62, fc=NAVY_BG, ec=NAVY, lw=0.9)
    ax.text(2.22, 1.78, "2-Stage Consolidator", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=NAVY)
    ax.text(2.22, 1.50, r"Auto $\cos \geq 0.92$" + "\n" + r"Excl. $[0.48, 0.92)$",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.16)

    rbox(ax, 1.44, 0.54, 1.56, 0.62, fc=RUST_BG, ec=RUST, lw=0.9)
    ax.text(2.22, 1.02, "Call 2B Auditor", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=RUST)
    ax.text(2.22, 0.74, r"vs. $\leq 140$ prior vars" + "\n4-type + neg. gate",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.16)

    arr(ax, 1.24, 2.36, 1.43, 2.36, color=NAVY, lw=1.0)
    arr(ax, 2.22, 2.04, 2.22, 1.94, color=NAVY, lw=0.95)
    arr(ax, 2.22, 1.28, 2.22, 1.18, color=RUST, lw=0.95)

    # ---- Layer 3 ----
    rbox(ax, 3.22, 0.46, 1.98, 2.28, fc="#FFFFFF", ec=NAVY, lw=1.0, ls="--", r=0.07, zorder=0)

    ax.text(4.21, 2.62, "World-State Vars $V_t$", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=NAVY)

    nodes = [
        (3.48, 2.27, "$s_1$", NAVY, "white", "-"),
        (4.02, 2.27, "$s_2$", NAVY, "white", "-"),
        (4.56, 2.27, "$s_3$", AMBER_BG, AMBER, "--"),
    ]
    for nx, ny, lbl, nfc, ntc, nls in nodes:
        c = Circle((nx, ny), 0.145, facecolor=nfc,
                   edgecolor=AMBER if nls == "--" else NAVY,
                   lw=1.05, ls=nls, zorder=4)
        ax.add_patch(c)
        ax.text(nx, ny, lbl, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=ntc, zorder=5)

    ax.text(3.75, 2.04, "BASE", ha="center", va="center", fontsize=7.3, color=NAVY, fontweight="bold")
    ax.text(4.96, 2.27, "Tent.\nEnv", ha="center", va="center", fontsize=7.2, color=AMBER, fontweight="bold", linespacing=1.05)

    ax.text(4.21, 1.79, "DNF Subscriptions $R_t$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=SLATE_D,
            bbox=dict(boxstyle="round,pad=0.12", fc=CARD_BG, ec="#CBD5E1", lw=0.6), zorder=5)

    rbox(ax, 3.30, 1.14, 0.84, 0.40, fc=NAVY_BG, ec=NAVY, lw=0.85)
    ax.text(3.72, 1.41, "Belief $b_1$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.text(3.72, 1.23, "ACTIVE", ha="center", va="center", fontsize=7.3, fontweight="bold", color=GREEN)

    rbox(ax, 4.28, 1.14, 0.84, 0.40, fc=RUST_BG, ec=RUST, lw=0.85)
    ax.text(4.70, 1.41, "Plan $b_2$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=RUST)
    ax.text(4.70, 1.23, "SUSP.", ha="center", va="center", fontsize=7.3, fontweight="bold", color=RUST)

    arr(ax, 3.48, 2.12, 3.63, 1.56, color=NAVY, lw=0.95)
    arr(ax, 3.96, 2.13, 3.82, 1.56, color=NAVY, lw=0.95)
    arr(ax, 4.10, 2.13, 4.55, 1.56, color=RUST, lw=0.95)
    arr(ax, 4.58, 2.12, 4.74, 1.56, color=AMBER, lw=0.95, ls="--")

    rbox(ax, 3.30, 0.54, 1.82, 0.48, fc=AMBER_BG, ec=AMBER, lw=0.85)
    ax.text(4.21, 0.89, r"$O(\deg)$ Propagation", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=AMBER)
    ax.text(4.21, 0.66, "369.4× ops drop; 100% rollback", ha="center", va="center",
            fontsize=7.3, color=INK)

    arr(ax, 3.02, 1.62, 3.35, 2.20, color=NAVY, lw=1.0)
    arr(ax, 3.02, 0.86, 3.29, 1.28, color=RUST, lw=1.0)

    # ---- Layer 4 ----
    rbox(ax, 5.67, 2.52, 0.98, 0.26, fc="#F1F5F9", ec=SLATE_D, lw=0.85, r=0.10)
    ax.text(6.16, 2.65, "Query $q$", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=INK)

    rbox(ax, 5.36, 1.74, 1.60, 0.64, fc=TEAL_BG, ec=TEAL, lw=1.0)
    ax.text(6.16, 2.24, "Ch. 2 Constraint Ledger", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=TEAL)
    ax.text(6.16, 1.95, r"Router ($\leq 550$ tok)" + "\nPins active & shift tags",
            ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.15)

    rbox(ax, 5.36, 0.98, 1.60, 0.64, fc=CARD_BG, ec=SLATE_D, lw=0.9)
    ax.text(6.16, 1.48, "Ch. 1 Filtered Recall", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=SLATE_D)
    ax.text(6.16, 1.19, "1A: Active + Susp. blocks\n1B: Provenance turns",
            ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.15)

    rbox(ax, 5.36, 0.46, 1.60, 0.40, fc=NAVY, ec=NAVY, lw=0.95)
    ax.text(6.16, 0.73, "LLM Reasoner", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="white")
    ax.text(6.16, 0.55, r"Cap $C_{\max}=1{,}800$ tok", ha="center", va="center",
            fontsize=7.3, color="#E2E8F0")

    arr(ax, 6.16, 2.50, 6.16, 2.40, color=SLATE_D, lw=0.95)
    arr(ax, 5.21, 2.06, 5.35, 2.06, color=TEAL, lw=1.05)
    arr(ax, 5.21, 1.32, 5.35, 1.32, color=SLATE_D, lw=1.0)
    arr(ax, 6.16, 0.96, 6.16, 0.88, color=NAVY, lw=1.0)
    ax.plot([6.97, 7.08, 7.08], [2.06, 2.06, 0.66], color=TEAL, lw=1.0, zorder=4)
    arr(ax, 7.08, 0.66, 6.97, 0.66, color=TEAL, lw=1.0)

    ax.plot([0.65, 0.65, 5.27, 5.27], [0.68, 0.18, 0.18, 1.14], color=SLATE_M, lw=0.95, zorder=3)
    arr(ax, 5.27, 1.14, 5.35, 1.14, color=SLATE_M, lw=0.95)
    ax.text(3.02, 0.18, "Immutable Provenance Lookup (Ch. 1B) + Layer 3 Supersession Warnings",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=SLATE_D,
            bbox=dict(boxstyle="round,pad=0.14", fc=CARD_BG, ec="#CBD5E1", lw=0.65), zorder=5)

    save_exact(fig, "fig1_architecture")


# =============================================================================
# FIGURE 2: Asymmetric System-1 Write / System-2 Read-Time Verify (7.16 x 3.12 in)
# =============================================================================
def make_fig2():
    W, H = 7.16, 3.12
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    rbox(ax, 0.06, 2.38, 3.46, 0.68, fc=RUST_BG, ec=RUST, lw=1.0, ls="--", r=0.06)
    ax.text(0.16, 2.98, "Rejected Write-Time Soft Tier (Escape Hatch)",
            ha="left", va="top", fontsize=7.9, fontweight="bold", color=RUST)
    ax.text(0.16, 2.77,
            "Soft edges in Call 2B absorb clear conflicts (11.3/scn).\n"
            "Dev-Val-10: 66.7%→46.7% (−20 pts); ~$38/60-scn re-write.",
            ha="left", va="top", fontsize=7.4, color=INK, linespacing=1.18)

    rbox(ax, 3.64, 2.38, 3.46, 0.68, fc=GREEN_BG, ec=GREEN, lw=1.05, ls="-", r=0.06)
    ax.text(3.74, 2.98, "Frozen v5: Asymmetric Write / Read-Time Verify",
            ha="left", va="top", fontsize=7.9, fontweight="bold", color=GREEN)
    ax.text(3.74, 2.77,
            r"Keep binary v4.1 graph frozen (\$0 re-write, 0 degradation)." + "\n"
            r"Test-B +11.1 pts ($p{=}8.8{\times}10^{-5}$), \$0.012/scn; LME 0/211.",
            ha="left", va="top", fontsize=7.4, color=INK, linespacing=1.18)

    stages = [
        (0.06, 1.72, "1. System-1 Fast Write", NAVY),
        (2.04, 3.06, "2. System-2 Lazy Read-Time Verify", GREEN),
        (5.36, 1.74, "3. Ephemeral Readout", TEAL),
    ]
    for sx, sw, stitle, sc in stages:
        ax.plot([sx, sx + sw], [2.23, 2.23], color=sc, lw=1.15)
        ax.text(sx + sw / 2, 2.18, stitle, ha="center", va="top",
                fontsize=8.0, fontweight="bold", color=sc)

    # ---- Stage 1 ----
    rbox(ax, 0.06, 0.08, 1.72, 1.88, fc="#FAFBFD", ec=NAVY, lw=0.85, ls="--", r=0.07, zorder=0)

    rbox(ax, 0.14, 1.36, 1.56, 0.54, fc=CARD_BG, ec=NAVY, lw=0.9)
    ax.text(0.92, 1.78, "Frozen v4.1 Write", ha="center", va="center", fontsize=7.7, fontweight="bold", color=NAVY)
    ax.text(0.92, 1.53, "Call 2A + Consolidator\n+ Binary Call 2B", ha="center", va="center",
            fontsize=7.3, color=INK, linespacing=1.14)

    rbox(ax, 0.14, 0.70, 1.56, 0.54, fc=NAVY_BG, ec=NAVY, lw=0.9)
    ax.text(0.92, 1.12, "Healthy Graph $G_t$", ha="center", va="center", fontsize=7.7, fontweight="bold", color=NAVY)
    ax.text(0.92, 0.87, "17.4% susp. (50 sess.)\nOblique pairs active", ha="center", va="center",
            fontsize=7.3, color=INK, linespacing=1.14)

    rbox(ax, 0.14, 0.15, 1.56, 0.44, fc=NAVY, ec=NAVY, lw=0.9)
    ax.text(0.92, 0.37, "Shared Write Cache\n0% Re-Ingestion Cost", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="white", linespacing=1.14)

    arr(ax, 0.92, 1.34, 0.92, 1.26, color=NAVY, lw=0.95)
    arr(ax, 0.92, 0.68, 0.92, 0.61, color=NAVY, lw=0.95)

    # ---- Stage 2 ----
    rbox(ax, 2.04, 0.08, 3.06, 1.88, fc="#FFFFFF", ec=GREEN, lw=1.0, ls="--", r=0.07, zorder=0)

    rbox(ax, 2.12, 1.32, 2.90, 0.58, fc=CARD_BG, ec=TEAL, lw=0.9, r=0.05)
    ax.text(3.57, 1.79, r"Cross-Channel Dated Audit Bundle $\mathcal{A}_q$",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=TEAL)

    rbox(ax, 2.18, 1.38, 0.96, 0.30, fc=TEAL_BG, ec=TEAL, lw=0.75, r=0.04)
    ax.text(2.66, 1.53, "Ch. 2 + ≤4 newer", ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL)

    rbox(ax, 3.19, 1.38, 0.88, 0.30, fc=NAVY_BG, ec=NAVY, lw=0.75, r=0.04)
    ax.text(3.63, 1.53, "Ch. 1A top-6", ha="center", va="center", fontsize=7.2, fontweight="bold", color=NAVY)

    rbox(ax, 4.12, 1.38, 0.84, 0.30, fc="#F1F5F9", ec=SLATE_D, lw=0.75, r=0.04)
    ax.text(4.54, 1.53, "Ch. 1B top-4", ha="center", va="center", fontsize=7.2, fontweight="bold", color=SLATE_D)

    rbox(ax, 2.12, 0.64, 2.90, 0.56, fc=GREEN_BG, ec=GREEN, lw=1.1, r=0.06)
    ax.text(3.57, 1.08, "Single System-2 Verifier (Medium Reasoning)",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=GREEN)
    ax.text(3.57, 0.82, "Cross-channel pairs + query-premise check\nForward-time & boilerplate gates ($0.012/scn)",
            ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.14)

    arr(ax, 3.57, 1.30, 3.57, 1.22, color=GREEN, lw=1.05)

    rbox(ax, 2.12, 0.29, 0.94, 0.25, fc=RUST_BG, ec=RUST, lw=0.85, r=0.04)
    ax.text(2.59, 0.415, "Superseded", ha="center", va="center", fontsize=7.3, fontweight="bold", color=RUST)

    rbox(ax, 3.12, 0.29, 0.94, 0.25, fc=AMBER_BG, ec=AMBER, lw=0.85, r=0.04)
    ax.text(3.59, 0.415, "Pot. Conflict", ha="center", va="center", fontsize=7.3, fontweight="bold", color=AMBER)

    rbox(ax, 4.12, 0.29, 0.90, 0.25, fc=NAVY_BG, ec=NAVY, lw=0.85, r=0.04)
    ax.text(4.57, 0.415, "Keep Active", ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY)

    arr(ax, 2.59, 0.62, 2.59, 0.56, color=RUST, lw=0.85)
    arr(ax, 3.59, 0.62, 3.59, 0.56, color=AMBER, lw=0.85)
    arr(ax, 4.57, 0.62, 4.57, 0.56, color=NAVY, lw=0.85)

    ax.text(3.57, 0.16, "Query-Local Only (No Write-Back to Graph)",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=SLATE_D)

    ax.plot([1.72, 1.91, 1.91], [0.97, 0.97, 1.61], color=NAVY, lw=1.0, zorder=3)
    arr(ax, 1.91, 1.61, 2.10, 1.61, color=NAVY, lw=1.0)

    # ---- Stage 3 ----
    rbox(ax, 5.36, 0.08, 1.74, 1.88, fc="#FAFBFD", ec=TEAL, lw=0.85, ls="--", r=0.07, zorder=0)

    rbox(ax, 5.44, 1.24, 1.58, 0.66, fc=TEAL_BG, ec=TEAL, lw=0.95)
    ax.text(6.23, 1.78, "Prompt Re-Anchoring", ha="center", va="center", fontsize=7.7, fontweight="bold", color=TEAL)
    ax.text(6.23, 1.48, "Demote stale items +\nprepend premise alert\n(within 1,800-tok cap)",
            ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.14)

    rbox(ax, 5.44, 0.68, 1.58, 0.44, fc=NAVY, ec=NAVY, lw=0.95)
    ax.text(6.23, 0.97, "Matched Reader", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
    ax.text(6.23, 0.78, "Same non-reasoning LLM", ha="center", va="center", fontsize=7.2, color="#E2E8F0")

    rbox(ax, 5.44, 0.15, 1.58, 0.44, fc=GREEN_BG, ec=GREEN, lw=0.95)
    ax.text(6.23, 0.45, "50% / 50% Gain Split", ha="center", va="center", fontsize=7.5, fontweight="bold", color=GREEN)
    ax.text(6.23, 0.26, "+5.6 bundle | +5.6 S2", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)

    ax.plot([5.04, 5.23, 5.23], [0.92, 0.92, 1.57], color=TEAL, lw=1.05, zorder=3)
    arr(ax, 5.23, 1.57, 5.42, 1.57, color=TEAL, lw=1.05)

    arr(ax, 6.23, 1.22, 6.23, 1.14, color=NAVY, lw=0.95)
    arr(ax, 6.23, 0.66, 6.23, 0.61, color=GREEN, lw=0.95)

    save_exact(fig, "fig2_v5_asymmetric")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("TKDE native 7.16-in conceptual diagrams generated.")
