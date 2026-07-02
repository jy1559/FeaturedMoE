#!/usr/bin/env python3
"""Unified routing profile heatmap — corrected data + paper-consistent design."""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path(__file__).resolve().parents[2] / "new_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _pick_font():
    try:
        import matplotlib.font_manager as fm
        available = {f.name for f in fm.fontManager.ttflist}
        for c in ("Linux Biolinum O", "Nimbus Sans", "DejaVu Sans"):
            if c in available:
                return c
    except Exception:
        pass
    return "DejaVu Sans"


mpl.rcParams.update({
    "font.family": _pick_font(),
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── Family metadata ────────────────────────────────────────────────────────
FAM_NAMES  = ["Memory", "Focus", "Tempo", "Popularity"]
FAM_COLORS = ["#5F7F9D", "#D89332", "#4F9B48", "#B279A2"]   # from data.py

# Lighter diagonal cell backgrounds (family color mixed ~50% with white)
def _lighten(hex_color, amount=0.50):
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) / 255 for i in (0, 2, 4)]
    r2 = r * (1 - amount) + amount
    g2 = g * (1 - amount) + amount
    b2 = b * (1 - amount) + amount
    return "#{:02X}{:02X}{:02X}".format(int(r2*255), int(g2*255), int(b2*255))

DIAG_BG   = [_lighten(c, 0.52) for c in FAM_COLORS]
OFF_BG    = "#E9ECEF"   # matches data.py light_gray
OVERALL_BG = "#F5F6F8"  # near-white, visually distinct

# ── Data from data.py PROFILE_BARS ────────────────────────────────────────
# Column order: Memory, Focus, Tempo, Popularity  (matches legend order)
# Row order:    Memory, Focus, Tempo, Popularity  sessions
DATA = np.array([
    [25.4, 26.5, 26.1, 21.9],   # Memory sessions   (Repeat-heavy)
    [19.6, 33.8, 25.9, 20.7],   # Focus sessions    (Narrow-focus)
    [20.9, 25.2, 31.5, 22.5],   # Tempo sessions    (Fast-tempo)
    [19.4, 27.7, 26.2, 26.7],   # Popularity sess.  (Broad-exposure)
])
OVERALL = DATA.mean(axis=0)     # [21.3, 28.3, 27.4, 23.0]

SESS_LABELS = ["Memory\nsessions", "Focus\nsessions",
               "Tempo\nsessions", "Popularity\nsessions"]

N_SESS, N_FAM = DATA.shape


def _hex_to_rgb01(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255 for i in (0, 2, 4))


# ══════════════════════════════════════════════════════════════════════════
# Heatmap
# ══════════════════════════════════════════════════════════════════════════
def _lerp_rgb(base_hex, fam_hex, alpha):
    """Blend base_hex toward fam_hex by alpha (0=base, 1=full family color)."""
    rb, gb, bb = _hex_to_rgb01(base_hex)
    rf, gf, bf = _hex_to_rgb01(fam_hex)
    return (rb + alpha * (rf - rb), gb + alpha * (gf - gb), bb + alpha * (bf - bb))


def make_heatmap():
    fig_w, fig_h = 3.33, 2.40
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    LIGHT_BASE  = "#FAFBFC"   # near-white anchor
    SAT_SESSION = 0.70        # max blend for session rows
    SAT_OVERALL = 0.38        # lighter blend for the summary row
    T_MIN       = 0.10        # minimum shade so no cell is pure white

    # Per-column normalization so the matched diagonal is always the darkest
    col_min = DATA.min(axis=0)
    col_max = DATA.max(axis=0)
    col_rng = col_max - col_min

    # ── Build cell color array (N_SESS+1 rows × N_FAM cols, RGB) ─────────
    cell_rgb = np.ones((N_SESS + 1, N_FAM, 3))

    for i in range(N_SESS):
        for j in range(N_FAM):
            t = (DATA[i, j] - col_min[j]) / col_rng[j]   # 0→1 within column
            alpha = T_MIN + t * (SAT_SESSION - T_MIN)
            cell_rgb[i, j] = _lerp_rgb(LIGHT_BASE, FAM_COLORS[j], alpha)

    for j in range(N_FAM):
        t = (OVERALL[j] - col_min[j]) / col_rng[j]
        alpha = T_MIN + t * (SAT_OVERALL - T_MIN)
        cell_rgb[N_SESS, j] = _lerp_rgb(LIGHT_BASE, FAM_COLORS[j], alpha)

    ax.imshow(cell_rgb, aspect="auto", interpolation="nearest",
              extent=(-0.5, N_FAM - 0.5, N_SESS + 0.5, -0.5))

    # ── Cell text ─────────────────────────────────────────────────────────
    TEXT_COLOR = "#1F2933"
    for i in range(N_SESS):
        for j in range(N_FAM):
            bold = (i == j)
            ax.text(j, i, f"{DATA[i, j]:.1f}",
                    ha="center", va="center",
                    fontsize=8, color=TEXT_COLOR,
                    fontweight="bold" if bold else "normal")
            if bold:
                rect = mpatches.FancyBboxPatch(
                    (j - 0.435, i - 0.41), 0.87, 0.82,
                    boxstyle="round,pad=0.03",
                    linewidth=1.5, edgecolor=FAM_COLORS[j],
                    facecolor="none", transform=ax.transData, zorder=4)
                ax.add_patch(rect)

    # Overall row
    for j in range(N_FAM):
        ax.text(j, N_SESS, f"{OVERALL[j]:.1f}",
                ha="center", va="center",
                fontsize=8, color="#4A5260",
                fontstyle="italic")

    # ── Separator line ────────────────────────────────────────────────────
    ax.axhline(N_SESS - 0.5, color="#9AA4AE", linewidth=1.1, zorder=5)

    # ── Grid lines between cells ──────────────────────────────────────────
    for xi in np.arange(-0.5, N_FAM, 1):
        ax.axvline(xi, color="white", linewidth=1.6, zorder=3)
    for yi in np.arange(-0.5, N_SESS + 1, 1):
        ax.axhline(yi, color="white", linewidth=1.6, zorder=3)

    # ── Axes labels ───────────────────────────────────────────────────────
    ax.set_xticks(range(N_FAM))
    ax.set_xticklabels(FAM_NAMES, fontsize=8)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Expert Group", fontsize=8, labelpad=5)
    for tick, color in zip(ax.xaxis.get_ticklabels(), FAM_COLORS):
        tick.set_color(color)
        tick.set_fontweight("semibold")

    row_labels = SESS_LABELS + ["Overall"]
    ax.set_yticks(range(N_SESS + 1))
    ax.set_yticklabels(
        SESS_LABELS + ["Overall"],
        fontsize=7.5, va="center"
    )
    # Italicise "Overall" y-label
    ax.get_yticklabels()[-1].set_fontstyle("italic")
    ax.get_yticklabels()[-1].set_color("#4A5260")

    ax.tick_params(length=0, pad=4)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(-0.5, N_FAM - 0.5)
    ax.set_ylim(N_SESS + 0.5, -0.5)

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout(pad=0.25)
    out = OUT_DIR / "fig_main_profile_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════
# Grouped bar (updated data, kept for reference)
# ══════════════════════════════════════════════════════════════════════════
def make_grouped_bar():
    n_groups = N_SESS + 1
    data_all = np.vstack([DATA, OVERALL])
    group_labels = ["Memory", "Focus", "Tempo", "Popularity", "Overall"]

    bar_w = 0.16
    x_base = np.array([0.0, 1.0, 2.0, 3.0, 4.18])
    offsets = (np.arange(N_FAM) - (N_FAM - 1) / 2) * bar_w

    fig, ax = plt.subplots(figsize=(3.33, 1.85))
    for j in range(N_FAM):
        ax.bar(x_base + offsets[j], data_all[:, j],
               width=bar_w * 0.90, color=FAM_COLORS[j], zorder=3)

    ax.axhline(25.0, linestyle="--", linewidth=0.85, color="#5A5A5A", zorder=2)
    ax.axvline((x_base[3] + x_base[4]) / 2, linestyle=":",
               linewidth=0.8, color="#CCCCCC", zorder=1)

    ax.set_xticks(x_base)
    ax.set_xticklabels(group_labels, fontsize=7.5)
    for tick, color in zip(ax.xaxis.get_ticklabels()[:4], FAM_COLORS):
        tick.set_color(color)
    ax.xaxis.get_ticklabels()[-1].set_color("#4A4A4A")

    ax.set_ylabel("Route share (%)", fontsize=7.5)
    ax.set_ylim(16, 37)
    ax.set_yticks([20, 25, 30, 35])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D5DAE0", linewidth=0.5, alpha=0.6, zorder=0)
    ax.spines["left"].set_color("#7E8790")
    ax.spines["bottom"].set_color("#7E8790")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=2, color="#7E8790", labelcolor="#1F2933")

    plt.tight_layout(pad=0.3)
    out = OUT_DIR / "fig_main_profile_grouped_bar.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    make_heatmap()
    make_grouped_bar()
    print(f"\nDone → {OUT_DIR}")
