r"""Generate native 7.16-in IEEE TKDE conceptual architecture diagrams (Fig. 1 & Fig. 2).

Styled in restrained TikZ / IEEE-TKDE print aesthetics:
  - 90% crisp monochrome white/gray technical schematic with sharp 2pt corners
  - Times / STIX typography matching IEEEtran body text and math notation
  - At most two understated print accents: academic steel blue (core novel modules)
    and muted crimson (invalidated / rejected states)
  - Designed 1:1 for \textwidth = 7.16 in so every font size is true printed pt (>= 7.4 pt).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle

OUT_DIR = Path(__file__).resolve().parent / "output_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Restrained IEEE / TikZ academic print palette
INK = "#111111"
LINE = "#2B2B2B"
MUTED = "#4D4D4D"
LANE_BG = "#F7F7F7"
LANE_EC = "#9E9E9E"
HDR_BG = "#EAEAEA"
CARD_BG = "#FFFFFF"
SHADE_BG = "#EFEFEF"

# Only two subtle semantic print accents
BLUE = "#1F4E79"       # core novel contribution modules
BLUE_BG = "#F1F5F9"
RED = "#9E2A2B"        # superseded / rejected / conflict states
RED_BG = "#FBF4F4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, fc=CARD_BG, ec=LINE, lw=0.80, ls="-", r=0.022, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color=LINE, lw=0.85, ls="-", rad=0.0, zorder=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def cylinder(ax, cx, cy, w, h, fc=CARD_BG, ec=LINE, lw=0.80, zorder=2):
    eh = h * 0.20
    rect = Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh,
                     facecolor=fc, edgecolor="none", zorder=zorder)
    ax.add_patch(rect)
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2],
            color=ec, lw=lw, zorder=zorder + 1)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2],
            color=ec, lw=lw, zorder=zorder + 1)
    bot = Ellipse((cx, cy - h / 2 + eh / 2), w, eh, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder)
    top = Ellipse((cx, cy + h / 2 - eh / 2), w, eh, facecolor=SHADE_BG, edgecolor=ec, lw=lw, zorder=zorder + 2)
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
# FIGURE 1: Four-Layer Frozen LLM-ATMS Architecture (Native 7.16 x 3.15 in)
# =============================================================================
def make_fig1():
    W, H = 7.16, 3.15
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Understated monochrome column headers (TikZ schematic headers)
    cols = [
        (0.06, 1.18, "Layer 1: Evidence"),
        (1.36, 1.72, "Layer 2: Induction & Audit"),
        (3.22, 1.98, "Layer 3: Bipartite ATMS"),
        (5.36, 1.74, "Layer 4: Dual Readout"),
    ]
    for cx, cw, title in cols:
        box(ax, cx, 2.86, cw, 0.22, fc=HDR_BG, ec=LANE_EC, lw=0.60, r=0.015, zorder=1)
        ax.text(cx + cw / 2, 2.97, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=INK)

    # ---- Layer 1 ----
    box(ax, 0.06, 0.44, 1.18, 2.34, fc=LANE_BG, ec=LANE_EC, lw=0.65, ls="--", r=0.02, zorder=0)

    box(ax, 0.12, 1.98, 1.06, 0.68, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(0.65, 2.50, r"Session $x_t$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=INK)
    ax.text(0.65, 2.20, "User + Asst.\nISO Date & ID", ha="center", va="center",
            fontsize=7.6, color=MUTED, linespacing=1.15)

    cylinder(ax, 0.65, 1.10, 1.04, 0.88, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(0.65, 1.30, r"Store $E_t$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=INK, zorder=5)
    ax.text(0.65, 1.01, "Append-only\nBM25 + Dense", ha="center", va="center",
            fontsize=7.4, color=MUTED, linespacing=1.12, zorder=5)

    arr(ax, 0.65, 1.96, 0.65, 1.56, color=LINE, lw=0.85)

    # ---- Layer 2 ----
    box(ax, 1.36, 0.44, 1.72, 2.34, fc=LANE_BG, ec=LANE_EC, lw=0.65, ls="--", r=0.02, zorder=0)

    box(ax, 1.44, 2.04, 1.56, 0.64, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(2.22, 2.53, "Call 2A Extractor", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=INK)
    ax.text(2.22, 2.24, r"$\Delta V_t$ (conf./tent.)" + "\n" + r"$\Delta B_t$ ($\leq 3$ literals)",
            ha="center", va="center", fontsize=7.6, color=MUTED, linespacing=1.16)

    box(ax, 1.44, 1.28, 1.56, 0.64, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(2.22, 1.77, "2-Stage Consolidator", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=INK)
    ax.text(2.22, 1.48, r"Auto $\cos \geq 0.92$" + "\n" + r"Excl. $[0.48, 0.92)$",
            ha="center", va="center", fontsize=7.6, color=MUTED, linespacing=1.16)

    box(ax, 1.44, 0.52, 1.56, 0.64, fc=CARD_BG, ec=RED, lw=0.85)
    ax.text(2.22, 1.01, "Call 2B Auditor", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=RED)
    ax.text(2.22, 0.72, r"vs. $\leq 140$ prior vars" + "\n4-type + neg. gate",
            ha="center", va="center", fontsize=7.6, color=MUTED, linespacing=1.16)

    arr(ax, 1.20, 2.36, 1.42, 2.36, color=LINE, lw=0.90)
    arr(ax, 2.22, 2.02, 2.22, 1.94, color=LINE, lw=0.85)
    arr(ax, 2.22, 1.26, 2.22, 1.18, color=LINE, lw=0.85)

    # ---- Layer 3 (Core Bipartite ATMS: subtle academic blue frame) ----
    box(ax, 3.22, 0.44, 1.98, 2.34, fc=CARD_BG, ec=BLUE, lw=0.90, ls="--", r=0.02, zorder=0)

    ax.text(4.21, 2.66, r"World-State Variables $V_t$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=BLUE)

    nodes = [
        (3.48, 2.29, "$s_1$", BLUE_BG, BLUE, BLUE, "-"),
        (4.02, 2.29, "$s_2$", BLUE_BG, BLUE, BLUE, "-"),
        (4.56, 2.29, "$s_3$", CARD_BG, LINE, INK, "--"),
    ]
    for nx, ny, lbl, nfc, nec, ntc, nls in nodes:
        c = Circle((nx, ny), 0.145, facecolor=nfc, edgecolor=nec, lw=0.95, ls=nls, zorder=4)
        ax.add_patch(c)
        ax.text(nx, ny, lbl, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=ntc, zorder=5)

    ax.text(3.75, 2.05, "BASE", ha="center", va="center", fontsize=7.4, color=BLUE, fontweight="bold")
    ax.text(4.96, 2.29, "Tent.\nEnv", ha="center", va="center", fontsize=7.4, color=MUTED,
            style="italic", linespacing=1.08)

    ax.text(4.21, 1.80, r"DNF Subscriptions $R_t$", ha="center", va="center",
            fontsize=7.6, color=INK,
            bbox=dict(boxstyle="square,pad=0.14", fc=CARD_BG, ec=LANE_EC, lw=0.55), zorder=5)

    box(ax, 3.30, 1.14, 0.84, 0.40, fc=BLUE_BG, ec=BLUE, lw=0.80)
    ax.text(3.72, 1.42, r"Belief $b_1$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(3.72, 1.23, "ACTIVE", ha="center", va="center", fontsize=7.3, fontweight="bold", color=BLUE)

    box(ax, 4.28, 1.14, 0.84, 0.40, fc=RED_BG, ec=RED, lw=0.80)
    ax.text(4.70, 1.42, r"Plan $b_2$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(4.70, 1.23, "SUSP.", ha="center", va="center", fontsize=7.3, fontweight="bold", color=RED)

    arr(ax, 3.48, 2.14, 3.63, 1.56, color=LINE, lw=0.85)
    arr(ax, 3.96, 2.15, 3.82, 1.56, color=LINE, lw=0.85)
    arr(ax, 4.10, 2.15, 4.55, 1.56, color=RED, lw=0.85)
    arr(ax, 4.58, 2.14, 4.74, 1.56, color=MUTED, lw=0.85, ls="--")

    box(ax, 3.30, 0.52, 1.82, 0.48, fc=LANE_BG, ec=LINE, lw=0.75)
    ax.text(4.21, 0.88, r"$O(\deg)$ Reactive Propagation", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=INK)
    ax.text(4.21, 0.65, r"369.4$\times$ ops drop; 100% rollback", ha="center", va="center",
            fontsize=7.5, color=MUTED)

    arr(ax, 3.02, 1.60, 3.35, 2.22, color=LINE, lw=0.90)
    arr(ax, 3.02, 0.84, 3.29, 1.28, color=RED, lw=0.90)

    # ---- Layer 4 ----
    box(ax, 5.36, 0.44, 1.74, 2.34, fc=LANE_BG, ec=LANE_EC, lw=0.65, ls="--", r=0.02, zorder=0)

    box(ax, 5.69, 2.46, 0.96, 0.25, fc=CARD_BG, ec=LINE, lw=0.80, r=0.02)
    ax.text(6.17, 2.585, r"Query $q$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=INK)

    box(ax, 5.42, 1.72, 1.50, 0.62, fc=BLUE_BG, ec=BLUE, lw=0.85)
    ax.text(6.17, 2.20, "Ch. 2 Constraint Ledger", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=BLUE)
    ax.text(6.17, 1.91, r"Router ($\leq 550$ tok)" + "\nPins active & shift tags",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.15)

    box(ax, 5.42, 1.00, 1.50, 0.62, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(6.17, 1.48, "Ch. 1 Filtered Recall", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=INK)
    ax.text(6.17, 1.19, "1A: Active + Susp. blocks\n1B: Provenance turns",
            ha="center", va="center", fontsize=7.4, color=MUTED, linespacing=1.15)

    # Technical output block (light neutral shade + crisp double-weight border, NOT a dark web CTA)
    box(ax, 5.42, 0.50, 1.50, 0.40, fc=SHADE_BG, ec=INK, lw=1.05)
    ax.text(6.17, 0.77, "LLM Reasoner", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=INK)
    ax.text(6.17, 0.59, r"Budget $C_{\max}=1{,}800$ tok", ha="center", va="center",
            fontsize=7.4, color=MUTED)

    arr(ax, 6.17, 2.44, 6.17, 2.36, color=LINE, lw=0.85)
    arr(ax, 5.21, 2.03, 5.40, 2.03, color=BLUE, lw=0.95)
    arr(ax, 5.21, 1.31, 5.40, 1.31, color=LINE, lw=0.90)
    arr(ax, 6.17, 0.98, 6.17, 0.92, color=LINE, lw=0.90)
    # Bypass wire from Ch. 2 to LLM Reasoner
    ax.plot([6.94, 7.04, 7.04], [2.03, 2.03, 0.70], color=BLUE, lw=0.90, zorder=4)
    arr(ax, 7.04, 0.70, 6.94, 0.70, color=BLUE, lw=0.90)

    # Bottom provenance bus (Layer 1 -> Layer 4 Ch. 1B)
    ax.plot([0.65, 0.65, 5.30, 5.30], [0.66, 0.17, 0.17, 1.14], color=MUTED, lw=0.85, zorder=3)
    arr(ax, 5.30, 1.14, 5.40, 1.14, color=MUTED, lw=0.85)
    ax.text(2.98, 0.17, "Immutable Provenance Lookup (Ch. 1B) + Layer 3 Supersession Warnings",
            ha="center", va="center", fontsize=7.6, color=INK,
            bbox=dict(boxstyle="square,pad=0.16", fc=CARD_BG, ec=LANE_EC, lw=0.55), zorder=5)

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

    # Top contrast banner: restrained print contrast (dashed crimson vs solid steel blue)
    box(ax, 0.06, 2.38, 3.46, 0.67, fc=RED_BG, ec=RED, lw=0.85, ls="--", r=0.02)
    ax.text(0.16, 2.97, "Rejected: Write-Time Soft Tier (Escape Hatch)",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color=RED)
    ax.text(0.16, 2.76,
            "Soft edges in Call 2B absorb clear conflicts (11.3/scn).\n"
            r"Dev-Val-10: 66.7% $\to$ 46.7% ($-$20 pts); $\sim$\$38/60-scn re-write.",
            ha="left", va="top", fontsize=7.6, color=INK, linespacing=1.18)

    box(ax, 3.64, 2.38, 3.46, 0.67, fc=BLUE_BG, ec=BLUE, lw=0.90, ls="-", r=0.02)
    ax.text(3.74, 2.97, "Frozen v5: Asymmetric Write / Read-Time Verify",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color=BLUE)
    ax.text(3.74, 2.76,
            r"Keep binary v4.1 graph frozen (\$0 re-write, 0 degradation)." + "\n"
            r"Test-B +11.1 pts ($p{=}8.8{\times}10^{-5}$), \$0.012/scn; LME 0/211.",
            ha="left", va="top", fontsize=7.6, color=INK, linespacing=1.18)

    # Understated monochrome stage headers
    stages = [
        (0.06, 1.72, "1. System-1 Fast Write"),
        (2.04, 3.06, "2. System-2 Lazy Read-Time Verify"),
        (5.36, 1.74, "3. Ephemeral Readout"),
    ]
    for sx, sw, stitle in stages:
        box(ax, sx, 2.04, sw, 0.21, fc=HDR_BG, ec=LANE_EC, lw=0.60, r=0.015, zorder=1)
        ax.text(sx + sw / 2, 2.145, stitle, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=INK)

    # ---- Stage 1 ----
    box(ax, 0.06, 0.08, 1.72, 1.90, fc=LANE_BG, ec=LANE_EC, lw=0.65, ls="--", r=0.02, zorder=0)

    box(ax, 0.14, 1.38, 1.56, 0.52, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(0.92, 1.78, "Frozen v4.1 Write", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)
    ax.text(0.92, 1.54, "Call 2A + Consolidator\n+ Binary Call 2B", ha="center", va="center",
            fontsize=7.4, color=MUTED, linespacing=1.14)

    box(ax, 0.14, 0.72, 1.56, 0.52, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(0.92, 1.12, r"Healthy Graph $G_t$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)
    ax.text(0.92, 0.88, "17.4% susp. (50 sess.)\nOblique pairs active", ha="center", va="center",
            fontsize=7.4, color=MUTED, linespacing=1.14)

    box(ax, 0.14, 0.15, 1.56, 0.44, fc=SHADE_BG, ec=LINE, lw=0.85)
    ax.text(0.92, 0.37, "Shared Write Cache\n0% Re-Ingestion Cost", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=INK, linespacing=1.15)

    arr(ax, 0.92, 1.36, 0.92, 1.26, color=LINE, lw=0.85)
    arr(ax, 0.92, 0.70, 0.92, 0.61, color=LINE, lw=0.85)

    # ---- Stage 2 (Core verifier contribution: subtle academic blue frame) ----
    box(ax, 2.04, 0.08, 3.06, 1.90, fc=CARD_BG, ec=BLUE, lw=0.90, ls="--", r=0.02, zorder=0)

    box(ax, 2.12, 1.32, 2.90, 0.58, fc=LANE_BG, ec=LINE, lw=0.75, r=0.02)
    ax.text(3.57, 1.79, r"Cross-Channel Dated Audit Bundle $\mathcal{A}_q$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

    box(ax, 2.18, 1.38, 0.96, 0.30, fc=CARD_BG, ec=BLUE, lw=0.75, r=0.015)
    ax.text(2.66, 1.53, r"Ch. 2 + $\leq$4 newer", ha="center", va="center", fontsize=7.4, color=BLUE, fontweight="bold")

    box(ax, 3.19, 1.38, 0.88, 0.30, fc=CARD_BG, ec=LINE, lw=0.70, r=0.015)
    ax.text(3.63, 1.53, "Ch. 1A top-6", ha="center", va="center", fontsize=7.4, color=INK)

    box(ax, 4.12, 1.38, 0.84, 0.30, fc=CARD_BG, ec=LINE, lw=0.70, r=0.015)
    ax.text(4.54, 1.53, "Ch. 1B top-4", ha="center", va="center", fontsize=7.4, color=INK)

    box(ax, 2.12, 0.64, 2.90, 0.56, fc=BLUE_BG, ec=BLUE, lw=0.95, r=0.02)
    ax.text(3.57, 1.08, "Single System-2 Verifier (Medium Reasoning)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLUE)
    ax.text(3.57, 0.82, "Cross-channel pairs + query-premise check\nForward-time & boilerplate gates ($0.012/scn)",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.14)

    arr(ax, 3.57, 1.30, 3.57, 1.22, color=BLUE, lw=0.90)

    box(ax, 2.12, 0.29, 0.94, 0.25, fc=RED_BG, ec=RED, lw=0.80, r=0.015)
    ax.text(2.59, 0.415, "Superseded", ha="center", va="center", fontsize=7.5, fontweight="bold", color=RED)

    box(ax, 3.12, 0.29, 0.94, 0.25, fc=CARD_BG, ec=LINE, lw=0.75, ls="--", r=0.015)
    ax.text(3.59, 0.415, "Pot. Conflict", ha="center", va="center", fontsize=7.5, color=INK)

    box(ax, 4.12, 0.29, 0.90, 0.25, fc=CARD_BG, ec=LINE, lw=0.75, r=0.015)
    ax.text(4.57, 0.415, "Keep Active", ha="center", va="center", fontsize=7.5, color=INK)

    arr(ax, 2.59, 0.62, 2.59, 0.56, color=RED, lw=0.80)
    arr(ax, 3.59, 0.62, 3.59, 0.56, color=MUTED, lw=0.80)
    arr(ax, 4.57, 0.62, 4.57, 0.56, color=LINE, lw=0.80)

    ax.text(3.57, 0.16, "Query-Local Only (No Write-Back to Graph)",
            ha="center", va="center", fontsize=7.4, style="italic", color=MUTED)

    ax.plot([1.72, 1.91, 1.91], [0.98, 0.98, 1.61], color=LINE, lw=0.90, zorder=3)
    arr(ax, 1.91, 1.61, 2.10, 1.61, color=LINE, lw=0.90)

    # ---- Stage 3 ----
    box(ax, 5.36, 0.08, 1.74, 1.90, fc=LANE_BG, ec=LANE_EC, lw=0.65, ls="--", r=0.02, zorder=0)

    box(ax, 5.44, 1.24, 1.58, 0.66, fc=CARD_BG, ec=BLUE, lw=0.85)
    ax.text(6.23, 1.78, "Prompt Re-Anchoring", ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLUE)
    ax.text(6.23, 1.48, "Demote stale items +\nprepend premise alert\n(within 1,800-tok cap)",
            ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.14)

    box(ax, 5.44, 0.68, 1.58, 0.44, fc=SHADE_BG, ec=INK, lw=0.95)
    ax.text(6.23, 0.97, "Matched Reader", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(6.23, 0.78, "Same non-reasoning LLM", ha="center", va="center", fontsize=7.4, color=MUTED)

    box(ax, 5.44, 0.15, 1.58, 0.44, fc=CARD_BG, ec=LINE, lw=0.80)
    ax.text(6.23, 0.45, "50% / 50% Gain Split", ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK)
    ax.text(6.23, 0.26, "+5.6 bundle | +5.6 S2", ha="center", va="center", fontsize=7.5, color=BLUE, fontweight="bold")

    ax.plot([5.04, 5.23, 5.23], [0.92, 0.92, 1.57], color=BLUE, lw=0.90, zorder=3)
    arr(ax, 5.23, 1.57, 5.42, 1.57, color=BLUE, lw=0.90)

    arr(ax, 6.23, 1.22, 6.23, 1.14, color=LINE, lw=0.85)
    arr(ax, 6.23, 0.66, 6.23, 0.61, color=LINE, lw=0.85)

    save_exact(fig, "fig2_v5_asymmetric")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("TKDE native 7.16-in conceptual diagrams generated.")
