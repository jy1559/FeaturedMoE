#!/usr/bin/env python3
"""Regenerate RouteRec CIKM figure PDFs from editable data.py."""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

sys.path = [p for p in sys.path if "/usr/local/lib/python3.12/dist-packages" not in p]

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "new_figures_gen"
sys.path.insert(0, str(ROOT))

import data as D  # noqa: E402


# ---------------------------------------------------------------------------
# Font: prefer Linux Biolinum O (sans-serif partner to the paper's Libertine)
# ---------------------------------------------------------------------------
def _pick_font() -> str:
    try:
        import matplotlib.font_manager as fm
        available = {f.name for f in fm.fontManager.ttflist}
        for candidate in ("Linux Biolinum O", "Nimbus Sans", "DejaVu Sans"):
            if candidate in available:
                return candidate
    except Exception:
        pass
    return "DejaVu Sans"


_FONT = _pick_font()

mpl.rcParams.update(
    {
        "font.family": _FONT,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "_legend" in name:
        # Use tight bbox so the saved PDF is exactly as wide as the legend content.
        fig.savefig(OUT_DIR / name, bbox_inches="tight", pad_inches=0.04)
    elif name in D.PAGE_SIZES_PT:
        fig.set_size_inches(*figure_inches_from_pts(*D.PAGE_SIZES_PT[name]), forward=True)
        fig.savefig(OUT_DIR / name)
    else:
        fig.savefig(OUT_DIR / name, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def figure_inches_from_pts(width_pts: float, height_pts: float) -> tuple[float, float]:
    return width_pts / 72.0, height_pts / 72.0


def clean_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color="#D5DAE0", linewidth=0.5, alpha=0.5, zorder=0)
    ax.spines["left"].set_color("#7E8790")
    ax.spines["bottom"].set_color("#7E8790")
    ax.tick_params(axis="both", length=2.5, color="#7E8790", labelcolor="#1F2933")


def set_panel_style(ax: plt.Axes, labelsize: float = 8, ticksize: float = 7) -> None:
    ax.xaxis.label.set_size(labelsize)
    ax.yaxis.label.set_size(labelsize)
    ax.tick_params(axis="both", labelsize=ticksize)


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Legend strips
# ---------------------------------------------------------------------------

def draw_legend(name: str) -> None:
    items = D.LEGENDS[name]
    n = len(items)

    # Font size chosen so rendered text ≈ 6–7 pt at column width.
    # With bbox_inches="tight", the final PDF width depends on content;
    # LaTeX scales it to \columnwidth which gives ~6 pt for fontsize=16.
    fs = 16

    if name == "fig_app_dataset_family_pca_legend.pdf":
        # Displayed at 0.55\columnwidth ≈ 132 pt; PDF at 290 pt → scale 0.455 → ~7 pt.
        size = figure_inches_from_pts(290, 64)
        ncol = 3
    elif name == "fig_main_profile_legend.pdf":
        size = figure_inches_from_pts(480, 52)
        ncol = 4
    elif name == "fig_app_metric_legend.pdf":
        size = figure_inches_from_pts(260, 52)
        ncol = 2
    elif name == "fig_app_scope_org_legend.pdf":
        # Displayed inside 0.48\columnwidth subfig (≈ 115 pt); PDF 260 pt → scale 0.44 → ~7 pt.
        size = figure_inches_from_pts(260, 56)
        ncol = 2
    elif name == "fig_app_scope_temporal_legend.pdf":
        # Same 0.48\columnwidth context as org legend.
        size = figure_inches_from_pts(260, 44)
        ncol = 3
    elif name == "fig_main_cue_family_legend.pdf":
        # Full-column strip; 5 items in one row.
        size = figure_inches_from_pts(760, 48)
        ncol = 5
    elif n >= 5:
        size = figure_inches_from_pts(720, 48)
        ncol = n
    else:
        size = figure_inches_from_pts(520, 48)
        ncol = n

    fig, ax = plt.subplots(figsize=size)
    ax.axis("off")
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none", label=label)
        for label, color in items
    ]
    leg = ax.legend(
        handles=handles,
        loc="center",
        ncol=ncol,
        frameon=False,
        handlelength=1.0,
        handleheight=0.85,
        handletextpad=0.50,
        columnspacing=1.0,
        borderaxespad=0,
        fontsize=fs,
    )
    for text in leg.get_texts():
        text.set_color("#25282B")
    save(fig, name)


# ---------------------------------------------------------------------------
# Bar plots
# ---------------------------------------------------------------------------
# Scale factor for most bar figures ≈ 0.228 (included at 0.485 col ≈ 116 pt,
# figure PDF ≈ 511 pt). Target: axis labels ~7 pt, ticks/annotations ~6.5 pt.
_BAR_LABEL_FS = 31
_BAR_TICK_FS  = 27
_BAR_ANNOT_FS = 27


def draw_bar(name: str, spec: D.SeriesSpec) -> None:
    width = 7.1 if "foursquare" not in name else 7.3
    fig, ax = plt.subplots(figsize=(width, 4.55))
    xs = np.arange(len(spec.labels))
    legend_name = (
        name.replace("_kuairec", "_legend")
            .replace("_foursquare", "_legend")
            .replace("_ml_1m", "_legend")
    )
    colors = [c for _, c in D.LEGENDS.get(legend_name, D.LEGENDS["fig_main_cue_perturb_legend.pdf"])]
    colors = colors[: len(spec.labels)]

    bars = ax.bar(
        xs, spec.values, width=0.60,
        color=colors, edgecolor="white", linewidth=0.7, zorder=3,
    )
    ax.set_ylabel(spec.ylabel)
    ax.set_ylim(*spec.ylim)
    if spec.yticks:
        ax.set_yticks(spec.yticks)
    ax.set_xticks(xs)
    ax.set_xticklabels([])

    set_panel_style(ax, labelsize=_BAR_LABEL_FS, ticksize=_BAR_TICK_FS)
    clean_axis(ax)

    span = spec.ylim[1] - spec.ylim[0]
    for bar, value in zip(bars, spec.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + span * 0.016,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=_BAR_ANNOT_FS,
            color="#1F2933",
        )

    fig.subplots_adjust(left=0.245, right=0.985, bottom=0.10, top=0.93)
    save(fig, name)


# ---------------------------------------------------------------------------
# Dual-axis bar+line plots
# ---------------------------------------------------------------------------
# Scale ≈ 0.204 (included at 0.485 col, figure PDF ≈ 571 pt).
# Target labels ~7 pt → 34; ticks ~6.5 pt → 32.
_DUAL_LABEL_FS = 34
_DUAL_TICK_FS  = 30


def draw_dual_axis(name: str, spec: D.DualAxisSpec) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.55))
    xs = np.arange(len(spec.labels))
    ax2 = ax.twinx()

    legend_key = (
        name.replace("_kuairec", "_legend")
            .replace("_foursquare", "_legend")
            .replace(".pdf", "_legend.pdf")
    )
    bar_colors = [c for _, c in D.LEGENDS.get(legend_key, [])]
    if not bar_colors:
        if "temporal" in name:
            bar_colors = [D.COLORS["teal"], D.COLORS["orange"], D.COLORS["slate"]]
        else:
            bar_colors = [D.COLORS["teal"], D.COLORS["orange"], D.COLORS["red"],
                          D.COLORS["purple"], D.COLORS["slate"]]

    ax.bar(
        xs, spec.bars, width=0.56,
        color=bar_colors[: len(xs)], edgecolor="white", linewidth=0.7, zorder=3,
    )
    ax2.plot(
        xs, spec.line,
        color=D.COLORS["line_red"], marker="o", markersize=6.5,
        linewidth=2.2, zorder=4,
    )

    ax.set_ylabel(spec.bar_ylabel)
    ax2.set_ylabel(spec.line_ylabel)
    ax.set_ylim(*spec.bar_ylim)
    ax2.set_ylim(*spec.line_ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels([])

    set_panel_style(ax, labelsize=_DUAL_LABEL_FS, ticksize=_DUAL_TICK_FS)
    ax2.yaxis.label.set_size(_DUAL_LABEL_FS)
    ax2.tick_params(axis="y", labelsize=_DUAL_TICK_FS)

    clean_axis(ax)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#9AA0A6")
    ax2.tick_params(axis="y", length=2.5, color="#9AA0A6", labelcolor="#1F2933")

    fig.subplots_adjust(left=0.255, right=0.755, bottom=0.10, top=0.93)
    save(fig, name)


# ---------------------------------------------------------------------------
# Profile bar charts  (small, 0.48 col; scale ≈ 0.329)
# ---------------------------------------------------------------------------
_PROF_LABEL_FS = 23
_PROF_TICK_FS  = 19
_PROF_ANNOT_FS = 19


def draw_profile_bar(name: str, values: tuple[float, ...], highlight: str) -> None:
    fig, ax = plt.subplots(figsize=figure_inches_from_pts(350, 230))
    xs = np.arange(len(D.FAMILIES))
    colors = [
        D.COLORS["memory"]   if fam == "Memory"   else
        D.COLORS["focus"]    if fam == "Focus"     else
        D.COLORS["tempo"]    if fam == "Tempo"     else
        D.COLORS["exposure"]
        for fam in D.FAMILIES
    ]
    alphas = [1.0 if fam == highlight else 0.48 for fam in D.FAMILIES]

    bars = ax.bar(xs, values, color=colors, width=0.60, edgecolor="white", linewidth=0.7, zorder=3)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax.axhline(25, color="#5E6872", ls="--", lw=0.9, alpha=0.85, zorder=4)
    ax.set_ylim(18, 38)
    ax.set_yticks((20, 25, 30, 35))
    ax.set_ylabel("Route share (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels(D.FAMILIES, rotation=25, ha="right")

    set_panel_style(ax, labelsize=_PROF_LABEL_FS, ticksize=_PROF_TICK_FS)
    clean_axis(ax)

    for bar, value in zip(bars, values):
        fam_idx = int(bar.get_x() + bar.get_width() / 2 + 0.01)
        is_hl = D.FAMILIES[fam_idx] == highlight
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.55,
            f"{value:.1f}%",
            ha="center",
            fontsize=_PROF_ANNOT_FS,
            fontweight="bold" if is_hl else "normal",
            color="#1F2933",
        )

    fig.subplots_adjust(left=0.20, right=0.99, bottom=0.26, top=0.96)
    save(fig, name)


def draw_profile_pie(name: str, values: tuple[float, ...]) -> None:
    fig, ax = plt.subplots(figsize=figure_inches_from_pts(325, 263))
    colors = [D.COLORS["memory"], D.COLORS["focus"], D.COLORS["tempo"], D.COLORS["exposure"]]
    ax.pie(
        values,
        labels=D.FAMILIES,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%",
        startangle=94,
        pctdistance=0.65,
        labeldistance=1.12,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"fontsize": 8.5, "color": "#25282B"},
    )
    ax.set_aspect("equal")
    save(fig, name)


# ---------------------------------------------------------------------------
# Intro scatter plots (Figure 2) — drawn from real session-level CSV data
# ---------------------------------------------------------------------------
# Scale ≈ 0.366 (0.48 col ≈ 115 pt, figure PDF = 314 pt).
# Labels ~7.5 pt → fontsize 20; ticks ~6.5 pt → 16; in-plot labels ~6 pt → 15.

# (dx, dy, ha) relative to cluster median; ha used for proper left/right placement.
_SCATTER_LABEL_OFFSETS = {
    "tempo": {
        # Foursquare isolated upper-right; others clustered lower-left
        # medians: Foursquare(1.92,1.98), KuaiRec(0.77,0.92), LastFM(0.72,0.43), RR(0.37,0.31)
        "KuaiRec":       ( 0.05,  0.08, "left"),   # up-right of cluster
        "Foursquare":    ( 0.06,  0.06, "left"),   # clear space upper-right
        "LastFM":        (-0.04,  0.06, "right"),  # left of cluster, above
        "Retail Rocket": ( 0.04, -0.19, "left"),   # below cluster
    },
    "carryover": {
        # medians: KuaiRec(1.90,0.90), Foursquare(1.95,0.89) — nearly identical!
        # LastFM(3.17,0.20), Retail Rocket(1.93,0.00)
        # Separate KuaiRec up-left and Foursquare down-right so labels don't overlap.
        "KuaiRec":       (-0.25,  0.06, "right"),  # pull well left, above
        "Foursquare":    ( 0.10, -0.14, "left"),   # pull right, well below
        "LastFM":        (-0.08,  0.05, "right"),  # left of cluster, above
        "Retail Rocket": ( 0.06,  0.04, "left"),   # right of cluster
    },
}

_SCATTER_COLORS = {
    "KuaiRec":       "#4C78A8",
    "Foursquare":    "#F58518",
    "LastFM":        "#54A24B",
    "Retail Rocket": "#B279A2",
}


def draw_intro_scatter(
    name: str,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    import csv as _csv

    pts: dict[str, tuple[list, list]] = {}
    with open(DATA_DIR / "fig2_scatter_plot_points.csv") as f:
        for row in _csv.DictReader(f):
            ds = row["dataset_label"]
            try:
                x = float(row[x_col])
                y = float(row[y_col])
            except (ValueError, TypeError):
                continue  # skip NaN (carryover: some sessions lack prev_gap)
            if ds not in pts:
                pts[ds] = ([], [])
            pts[ds][0].append(x)
            pts[ds][1].append(y)

    is_carryover = "carryover" in name
    plot_key = "carryover" if is_carryover else "tempo"

    fig, ax = plt.subplots(figsize=figure_inches_from_pts(314.4, 264))

    rng_j = np.random.default_rng(77)

    for ds, (xs_list, ys_list) in pts.items():
        xs_a = np.array(xs_list)
        ys_a = np.array(ys_list).copy()
        color = _SCATTER_COLORS.get(ds, "#888888")
        n = len(xs_a)

        if is_carryover:
            # Switch rate is discrete (0, 1/k, 2/k, …). Add tiny jitter so density
            # is perceptible as a continuous distribution rather than strict bands.
            ys_a += rng_j.uniform(-0.012, 0.012, n)
            ys_a = np.clip(ys_a, 0.0, 1.0)

        cx = float(np.median(xs_a))
        cy = float(np.median(ys_a))

        # Scale alpha inversely with sqrt(n) so sparse datasets are equally legible.
        # Reference: 700 pts → alpha 0.22.
        alpha_val = float(np.clip(0.22 * np.sqrt(700 / max(n, 30)), 0.16, 0.75))

        ax.scatter(xs_a, ys_a, s=6, color=color, alpha=alpha_val,
                   linewidth=0, zorder=2, rasterized=True)
        ax.scatter([cx], [cy], marker="D", s=46, color=color,
                   edgecolor="white", linewidth=0.9, zorder=4)

        dx, dy, ha = _SCATTER_LABEL_OFFSETS[plot_key].get(ds, (0.05, 0.06, "left"))
        ax.text(cx + dx, cy + dy, ds,
                ha=ha, fontsize=15, fontweight="bold", color=color, zorder=5)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    set_panel_style(ax, labelsize=20, ticksize=16)
    clean_axis(ax)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.16, top=0.97)
    save(fig, name)


# ---------------------------------------------------------------------------
# Routing-profile alignment charts
# ---------------------------------------------------------------------------

def draw_alignment_kuairec() -> None:
    # Scale ≈ 0.285 (full col ≈ 240 pt, figure ≈ 843 pt).
    # Target labels ~7 pt → 25; ticks ~6 pt → 21.
    fig, axes = plt.subplots(2, 2, figsize=figure_inches_from_pts(843, 572), sharey=False)
    for ax, (title, vals) in zip(axes.ravel(), D.ALIGNMENT_KUAIREC.items()):
        highlight = title.split()[0]
        colors = [D.COLORS[f.lower()] for f in D.FAMILIES]
        bars = ax.bar(np.arange(4), vals, color=colors, width=0.60,
                      edgecolor="white", linewidth=0.7, zorder=3)
        for bar, fam in zip(bars, D.FAMILIES):
            bar.set_alpha(1.0 if fam == highlight else 0.45)

        ax.axhline(25, color="#6C757D", ls="--", lw=0.9, alpha=0.75, zorder=4)
        ax.set_title(title, fontsize=26, fontweight="bold", pad=4)
        ax.set_ylim(18, 41)
        ax.set_ylabel("Route share (%)")
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(D.FAMILIES)
        set_panel_style(ax, labelsize=25, ticksize=21)
        clean_axis(ax)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.6,
                    f"{value:.1f}", ha="center", fontsize=22, color="#1F2933")

    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    save(fig, "fig_main_profile_alignment_kuairec.pdf")


def draw_alignment_foursquare() -> None:
    # Scale ≈ 0.517 (full col ≈ 240 pt, figure ≈ 464 pt).
    # Target labels ~7 pt → 14; annotations ~6 pt → 12.
    fig, ax = plt.subplots(figsize=figure_inches_from_pts(464, 333))
    labels = list(D.ALIGNMENT_FOURSQUARE_LIFT)
    vals = list(D.ALIGNMENT_FOURSQUARE_LIFT.values())
    colors = [D.COLORS[x.lower()] for x in labels]
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, alpha=0.88, height=0.55, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Matched family lift (p.p.)")
    ax.set_xlim(0, 8.5)
    set_panel_style(ax, labelsize=14, ticksize=13)
    clean_axis(ax, grid=False)
    ax.grid(axis="x", color="#D5DAE0", linewidth=0.5, alpha=0.5, zorder=0)
    for yy, value in zip(y, vals):
        ax.text(value + 0.18, yy, f"+{value:.1f}", va="center", fontsize=13,
                color="#1F2933")
    save(fig, "fig_main_profile_alignment_foursquare.pdf")


def draw_empty_alignment_legend() -> None:
    fig, ax = plt.subplots(figsize=figure_inches_from_pts(70, 20))
    ax.axis("off")
    save(fig, "fig_main_profile_alignment_legend.pdf")


# ---------------------------------------------------------------------------
# Cue-family ablation (Figure: metadata robustness)
# ---------------------------------------------------------------------------
# Shown at 0.485 col ≈ 116 pt; figure PDF ≈ 571 pt → scale ≈ 0.204.
# Labels ~7 pt → 34; ticks ~6.5 pt → 30.

def draw_cue_family(name: str, spec: D.DualAxisSpec) -> None:
    """Dual-axis bar+line for the cue-family ablation figure."""
    fig, ax = plt.subplots(figsize=(7.8, 4.55))
    xs = np.arange(len(spec.labels))
    ax2 = ax.twinx()

    bar_colors = [c for _, c in D.LEGENDS["fig_main_cue_family_legend.pdf"]]

    ax.bar(
        xs, spec.bars, width=0.56,
        color=bar_colors[: len(xs)], edgecolor="white", linewidth=0.7, zorder=3,
    )
    ax2.plot(
        xs, spec.line,
        color=D.COLORS["line_red"], marker="o", markersize=6.5,
        linewidth=2.2, zorder=4,
    )

    ax.set_ylabel(spec.bar_ylabel)
    ax2.set_ylabel(spec.line_ylabel)
    ax.set_ylim(*spec.bar_ylim)
    ax2.set_ylim(*spec.line_ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels([])

    set_panel_style(ax, labelsize=_DUAL_LABEL_FS, ticksize=_DUAL_TICK_FS)
    ax2.yaxis.label.set_size(_DUAL_LABEL_FS)
    ax2.tick_params(axis="y", labelsize=_DUAL_TICK_FS)

    clean_axis(ax)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#9AA0A6")
    ax2.tick_params(axis="y", length=2.5, color="#9AA0A6", labelcolor="#1F2933")

    fig.subplots_adjust(left=0.255, right=0.755, bottom=0.10, top=0.93)
    save(fig, name)


# ---------------------------------------------------------------------------
# PCA scatter  (Appendix) — drawn from real session-level CSV data
# ---------------------------------------------------------------------------

def add_spread_ellipse(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, color: str) -> None:
    """Show the central cloud shape without changing the underlying PCA points."""
    if len(xs) < 8:
        return

    x_q25, x_q50, x_q75 = np.percentile(xs, [25, 50, 75])
    y_q25, y_q50, y_q75 = np.percentile(ys, [25, 50, 75])
    width = max(2.2 * (x_q75 - x_q25), 0.10)
    height = max(2.2 * (y_q75 - y_q25), 0.10)
    if not np.isfinite(width + height):
        return
    if width > 2.4 or height > 1.6:
        return

    # IQR ellipses avoid outlier-driven halos while making dense clouds legible.
    ax.add_patch(
        Ellipse(
            xy=(x_q50, y_q50),
            width=width,
            height=height,
            angle=0,
            facecolor=color,
            edgecolor=color,
            linewidth=0.9,
            alpha=0.055,
            zorder=1,
        )
    )
    ax.add_patch(
        Ellipse(
            xy=(x_q50, y_q50),
            width=width,
            height=height,
            angle=0,
            facecolor="none",
            edgecolor=color,
            linewidth=0.9,
            alpha=0.26,
            zorder=3,
        )
    )


def draw_pca() -> None:
    import csv as _csv

    def normalize_family_name(family: str) -> str:
        return "Popularity" if family == "Exposure" else family

    # ── load real PCA coordinates ──────────────────────────────────────────
    pts: dict[tuple, tuple[list, list]] = {}
    with open(DATA_DIR / "appendix_dataset_family_pca_points.csv") as f:
        for row in _csv.DictReader(f):
            key = (normalize_family_name(row["family"]), row["dataset_display"])
            if key not in pts:
                pts[key] = ([], [])
            pts[key][0].append(float(row["pc1"]))
            pts[key][1].append(float(row["pc2"]))

    # ── load median markers ────────────────────────────────────────────────
    medians: dict[tuple, tuple[float, float]] = {}
    with open(DATA_DIR / "appendix_dataset_family_pca_medians.csv") as f:
        for row in _csv.DictReader(f):
            medians[(normalize_family_name(row["family"]), row["dataset_display"])] = (
                float(row["pc1"]), float(row["pc2"])
            )

    # ── load variance explained ────────────────────────────────────────────
    meta: dict[str, tuple[int, int]] = {}
    with open(DATA_DIR / "appendix_dataset_family_pca_meta.csv") as f:
        for row in _csv.DictReader(f):
            meta[normalize_family_name(row["family"])] = (
                round(float(row["pc1_explained"]) * 100),
                round(float(row["pc2_explained"]) * 100),
            )

    dataset_colors = dict(D.LEGENDS["fig_app_dataset_family_pca_legend.pdf"])
    # Render in this order so smaller datasets paint on top of larger ones
    datasets_order = ("ML-1M", "Beauty", "LastFM", "KuaiRec", "Foursquare", "Retail Rocket")
    families = ("Memory", "Focus", "Tempo", "Popularity")

    # Scale ≈ 0.257 (full col 240 pt, figure 933 pt).
    # fontsize 27 → ~6.9 pt; ticksize 22 → ~5.7 pt.
    fig, axes = plt.subplots(2, 2, figsize=figure_inches_from_pts(933, 708))

    for ax, family in zip(axes.ravel(), families):
        pc1_pct, pc2_pct = meta.get(family, (0, 0))
        all_raw_pc1, all_raw_pc2 = [], []
        for ds in datasets_order:
            key = (family, ds)
            if key in pts:
                all_raw_pc1.extend(pts[key][0])
                all_raw_pc2.extend(pts[key][1])
        family_x_iqr = float(np.subtract(*np.percentile(all_raw_pc1, [75, 25]))) if all_raw_pc1 else 1.0
        family_y_iqr = float(np.subtract(*np.percentile(all_raw_pc2, [75, 25]))) if all_raw_pc2 else 1.0
        family_x_iqr = max(family_x_iqr, 0.25)
        family_y_iqr = max(family_y_iqr, 0.25)

        for ds in datasets_order:
            key = (family, ds)
            if key not in pts:
                continue
            raw_pc1s = np.array(pts[key][0])
            raw_pc2s = np.array(pts[key][1])
            pc1s = raw_pc1s.copy()
            pc2s = raw_pc2s.copy()
            color = dataset_colors.get(ds, "#888888")

            # PCA coordinates are real, but some cue families are discrete enough
            # that many sessions land on the same pixel. Tiny deterministic jitter
            # reduces overplotting; median diamonds remain at exact values.
            rng_j = np.random.default_rng(stable_seed("pca", family, ds))
            x_sigma = max(0.018 * family_x_iqr, 0.018)
            y_sigma = max(0.018 * family_y_iqr, 0.018)
            if raw_pc1s.std() < 0.02:
                x_sigma *= 2.4
            if raw_pc2s.std() < 0.02:
                y_sigma *= 2.4
            pc1s = pc1s + rng_j.normal(0.0, x_sigma, len(pc1s))
            pc2s = pc2s + rng_j.normal(0.0, y_sigma, len(pc2s))

            add_spread_ellipse(ax, pc1s, pc2s, color)
            ax.scatter(pc1s, pc2s, s=10, alpha=0.30, color=color,
                       linewidth=0, zorder=2, rasterized=True)

            if key in medians:
                mc1, mc2 = medians[key]
                ax.scatter([mc1], [mc2], s=76, marker="D",
                           color=color, edgecolor="white", linewidth=1.2, zorder=4)

        # Collect full PC1/PC2 ranges to set sensible axis limits.
        # Use tighter percentile clip so extreme outliers don't create empty whitespace.
        all_pc1, all_pc2 = [], []
        for ds in datasets_order:
            key2 = (family, ds)
            if key2 in pts:
                all_pc1.extend(pts[key2][0])
                all_pc2.extend(pts[key2][1])
        if all_pc1:
            # Memory/Tempo: extreme outliers create large empty bands; use 10–90th.
            # Focus: mild tails; 5–95th. Popularity: gentle; 2–98th.
            plo, phi = (10, 90) if family in ("Memory", "Tempo") else (5, 95) if family == "Focus" else (2, 98)
            pad_x = (np.percentile(all_pc1, phi) - np.percentile(all_pc1, plo)) * 0.07
            pad_y = (np.percentile(all_pc2, phi) - np.percentile(all_pc2, plo)) * 0.07
            ax.set_xlim(float(np.percentile(all_pc1, plo)) - pad_x,
                        float(np.percentile(all_pc1, phi)) + pad_x)
            ax.set_ylim(float(np.percentile(all_pc2, plo)) - pad_y,
                        float(np.percentile(all_pc2, phi)) + pad_y)
        # Ensure all median diamonds are visible within the axis range
        for ds in datasets_order:
            key2 = (family, ds)
            if key2 in medians:
                mc1, mc2 = medians[key2]
                xl, yl = ax.get_xlim(), ax.get_ylim()
                ax.set_xlim(min(xl[0], mc1 - 0.25), max(xl[1], mc1 + 0.25))
                ax.set_ylim(min(yl[0], mc2 - 0.15), max(yl[1], mc2 + 0.15))

        ax.set_title(family, fontsize=27, fontweight="bold", color="#243642", pad=4)
        ax.set_xlabel(f"PC1 ({pc1_pct}%)", labelpad=2)
        ax.set_ylabel(f"PC2 ({pc2_pct}%)", labelpad=2)
        set_panel_style(ax, labelsize=27, ticksize=22)
        clean_axis(ax)

    fig.tight_layout(w_pad=2.2, h_pad=2.2)
    save(fig, "fig_app_dataset_family_pca.pdf")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in D.LEGENDS:
        draw_legend(name)
    for name, spec in D.BAR_FIGURES.items():
        draw_bar(name, spec)
    for name, spec in D.DUAL_AXIS_FIGURES.items():
        draw_dual_axis(name, spec)
    for name, spec in D.PROFILE_BARS.items():
        draw_profile_bar(name, spec["values"], spec["highlight"])
        pie_name = name.replace("_bar_", "_pie_")
        draw_profile_pie(pie_name, spec["values"])
    draw_intro_scatter(
        "fig2_intro_dataset_scatter_tempo_selected4.pdf",
        "gap_median_min_log", "gap_iqr_min_log",
        "Median gap (min, log)",
        "Gap variability (min, log)",
        (0.0, 3.0), (0.0, 3.0),
    )
    draw_intro_scatter(
        "fig2_intro_dataset_scatter_carryover_selected4.pdf",
        "prev_gap_hr_log", "focus_switch_rate",
        "Prev-session gap (log hr)",
        "Category switch rate",
        (0.0, 4.5), (0.0, 1.0),
    )
    draw_alignment_kuairec()
    draw_alignment_foursquare()
    draw_empty_alignment_legend()
    draw_pca()
    for cue_name in ("fig_main_cue_family_kuairec.pdf", "fig_main_cue_family_foursquare.pdf"):
        draw_cue_family(cue_name, D.DUAL_AXIS_FIGURES[cue_name])


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = args.out_dir
    generate_all()
    print(f"Wrote figure PDFs to {OUT_DIR}")


if __name__ == "__main__":
    main()
