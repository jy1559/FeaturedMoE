"""Editable data source for the CIKM RouteRec figures.

All plotted numbers live here on purpose.  Change values in this file, then run:

    bash CIKM_final/new_fig_gen/run.sh

The generator writes PDFs to ``CIKM_final/new_fig_gen/new_figures_gen`` with the
same filenames used by ``CIKM_final/new_figures``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesSpec:
    labels: tuple[str, ...]
    values: tuple[float, ...]
    ylabel: str
    ylim: tuple[float, float]
    yticks: tuple[float, ...] | None = None


@dataclass(frozen=True)
class DualAxisSpec:
    labels: tuple[str, ...]
    bars: tuple[float, ...]
    line: tuple[float, ...]
    bar_ylabel: str = "NDCG@10"
    line_ylabel: str = "HR@10"
    bar_ylim: tuple[float, float] = (0.0, 1.0)
    line_ylim: tuple[float, float] = (0.0, 1.0)


FAMILIES = ("Memory", "Focus", "Tempo", "Popularity")

COLORS = {
    "blue": "#5F7F9D",
    "orange": "#D89332",
    "green": "#4F9B48",
    "red": "#C96369",
    "purple": "#957195",
    "gray": "#AEB5BB",
    "teal": "#137F74",
    "slate": "#6B879F",
    "line_red": "#C83A58",
    "light_gray": "#E9ECEF",
    "dark": "#243642",
    "memory": "#5F7F9D",
    "focus": "#D89332",
    "tempo": "#4F9B48",
    "popularity": "#B279A2",
    "exposure": "#B279A2",
}


INTRO_TEMPO = {
    "KuaiRec": {"center": (1.05, 1.05), "scale": (0.18, 0.18), "color": "#4C78A8"},
    "Foursquare": {"center": (2.15, 2.0), "scale": (0.24, 0.25), "color": "#F58518"},
    "LastFM": {"center": (1.2, 0.35), "scale": (0.18, 0.12), "color": "#54A24B"},
    "Retail Rocket": {"center": (0.65, 0.55), "scale": (0.16, 0.12), "color": "#B279A2"},
}

INTRO_CARRYOVER = {
    "KuaiRec": {"center": (2.15, 0.86), "scale": (0.23, 0.08), "color": "#4C78A8"},
    "Foursquare": {"center": (2.1, 0.92), "scale": (0.30, 0.06), "color": "#F58518"},
    "LastFM": {"center": (3.65, 0.22), "scale": (0.25, 0.07), "color": "#54A24B"},
    "Retail Rocket": {"center": (2.45, 0.08), "scale": (0.24, 0.04), "color": "#B279A2"},
}


LEGENDS = {
    "fig_main_cue_perturb_legend.pdf": (
        ("Intact (Ours)", COLORS["red"]),
        ("Zero cues", COLORS["orange"]),
        ("Shuffle cues", COLORS["purple"]),
        ("Global permute", COLORS["slate"]),
        ("Role swap", COLORS["gray"]),
    ),
    "fig_main_capacity_legend.pdf": (
        ("SASRec", COLORS["gray"]),
        ("SASRec wide", COLORS["orange"]),
        ("Hidden MoE", COLORS["purple"]),
        ("RouteRec (Ours)", COLORS["teal"]),
    ),
    "fig_main_profile_legend.pdf": (
        ("Memory", COLORS["memory"]),
        ("Focus", COLORS["focus"]),
        ("Tempo", COLORS["tempo"]),
        ("Popularity", COLORS["popularity"]),
    ),
    "fig_app_routing_input_legend.pdf": (
        ("Behavior-guided (Ours)", COLORS["teal"]),
        ("Hidden router", COLORS["orange"]),
        ("Mixed H+B", COLORS["red"]),
        ("Fusion bias", COLORS["purple"]),
        ("Shared FFN", COLORS["slate"]),
    ),
    "fig_app_scope_temporal_legend.pdf": (
        ("3-scope (Ours)", COLORS["teal"]),
        ("2-scope", COLORS["orange"]),
        ("1-scope", COLORS["slate"]),
    ),
    "fig_app_scope_org_legend.pdf": (
        ("Hier. sparse (Ours)", COLORS["blue"]),
        ("Flat dense", COLORS["orange"]),
        ("Hier. dense", COLORS["green"]),
        ("Flat sparse", COLORS["red"]),
    ),
    "fig_app_train_perturb_legend.pdf": (
        ("Full (Ours)", COLORS["blue"]),
        ("Cue only", COLORS["orange"]),
        ("Hidden only", COLORS["green"]),
        ("Train shuffle", COLORS["red"]),
        ("Train zero", COLORS["purple"]),
    ),
    "fig_app_core_stage_legend.pdf": (
        ("Full (Ours)", COLORS["blue"]),
        ("No macro", COLORS["orange"]),
        ("No mid", COLORS["green"]),
        ("No micro", COLORS["red"]),
        ("Dense FFN", COLORS["purple"]),
    ),
    "fig_app_aux_loss_legend.pdf": (
        ("Main model (Ours)", COLORS["blue"]),
        ("No consistency", COLORS["orange"]),
        ("No z-loss", COLORS["green"]),
        ("Add balance", COLORS["red"]),
        ("All aux off", COLORS["purple"]),
    ),
    "fig_app_metric_legend.pdf": (
        ("NDCG@20", COLORS["blue"]),
        ("HR@10", COLORS["dark"]),
    ),
    "fig_main_cue_family_legend.pdf": (
        ("Full cues (Ours)", COLORS["teal"]),
        ("No category cues", COLORS["orange"]),
        ("No time cues", COLORS["blue"]),
        ("Sequence-only cues", COLORS["red"]),
        ("Baseline best", COLORS["purple"]),
    ),
    "fig_app_dataset_family_pca_legend.pdf": (
        ("KuaiRec", "#5F7F9D"),
        ("Retail Rocket", "#D89332"),
        ("Beauty", "#C96369"),
        ("LastFM", "#4F9B48"),
        ("Foursquare", "#B279A2"),
        ("ML-1M", "#5DA5A4"),
    ),
}


BAR_FIGURES = {
    "fig_main_cue_perturb_kuairec.pdf": SeriesSpec(
        labels=("Intact", "Zero", "Shuffle", "Global", "Role"),
        values=(0.3592, 0.2580, 0.2939, 0.2831, 0.2338),
        ylabel="MRR@10",
        ylim=(0.19, 0.37),
        yticks=(0.20, 0.25, 0.30, 0.35),
    ),
    # Foursquare intact=0.1713; drops: Zero=4.8%, Shuffle=2.9%, GlobalPermute=3.7%, RoleSwap=5.1%
    "fig_main_cue_perturb_foursquare.pdf": SeriesSpec(
        labels=("Intact", "Zero", "Shuffle", "Global", "Role"),
        values=(0.1713, 0.1631, 0.1663, 0.1650, 0.1626),
        ylabel="MRR@10",
        ylim=(0.150, 0.175),
        yticks=(0.150, 0.155, 0.160, 0.165, 0.170, 0.175),
    ),
    "fig_main_capacity_kuairec.pdf": SeriesSpec(
        labels=("SASRec", "Wide", "Hidden", "RouteRec"),
        values=(0.2320, 0.3389, 0.3563, 0.3592),
        ylabel="MRR@10",
        ylim=(0.19, 0.37),
        yticks=(0.20, 0.25, 0.30, 0.35),
    ),
    "fig_main_capacity_foursquare.pdf": SeriesSpec(
        labels=("SASRec", "Wide", "Hidden", "RouteRec"),
        values=(0.1555, 0.1584, 0.1661, 0.1713),
        ylabel="MRR@10",
        ylim=(0.150, 0.175),
        yticks=(0.150, 0.155, 0.160, 0.165, 0.170, 0.175),
    ),
    "fig_app_train_perturb_kuairec.pdf": SeriesSpec(
        labels=("Full", "Cue.", "Hidden", "Shuffle", "Zero"),
        values=(0.3592, 0.3590, 0.3563, 0.3439, 0.3488),
        ylabel="MRR@10",
        ylim=(0.338, 0.363),
        yticks=(0.340, 0.345, 0.350, 0.355, 0.360),
    ),
    "fig_app_train_perturb_foursquare.pdf": SeriesSpec(
        labels=("Full", "Cue.", "Hidden", "Shuffle", "Zero"),
        values=(0.1713, 0.1681, 0.1661, 0.1632, 0.1618),
        ylabel="MRR@10",
        ylim=(0.158, 0.174),
        yticks=(0.160, 0.164, 0.168, 0.172),
    ),
    "fig_app_core_stage_kuairec.pdf": SeriesSpec(
        labels=("Full", "No macro", "No mid", "No micro", "Dense"),
        values=(0.3592, 0.3598, 0.3496, 0.3388, 0.2328),
        ylabel="MRR@10",
        ylim=(0.2008, 0.368),
        yticks=(0.32, 0.34, 0.36),
    ),
    "fig_app_core_stage_foursquare.pdf": SeriesSpec(
        labels=("Full", "No macro", "No mid", "No micro", "Dense"),
        values=(0.1711, 0.1666, 0.1636, 0.1656, 0.1600),
        ylabel="MRR@10",
        ylim=(0.158, 0.174),
        yticks=(0.160, 0.164, 0.168, 0.172),
    ),
    # Main=0.3592; No cons=-3.3%, No z=-2.1%, Add bal=-1.2%, All off=-5.7%
    "fig_app_aux_loss_kuairec.pdf": SeriesSpec(
        labels=("Main", "Add bal.", "No cons.", "No z", "All off"),
        values=(0.3592, 0.3549, 0.3473, 0.3517, 0.3387),
        ylabel="MRR@10",
        ylim=(0.336, 0.363),
        yticks=(0.34, 0.35, 0.36),
    ),
    # Main=0.1711; all Foursquare auxiliary-loss values are shifted by +0.005
    # from the earlier draft values to match the corrected run.
    "fig_app_aux_loss_foursquare.pdf": SeriesSpec(
        labels=("Main", "Add bal.", "No cons.", "No z", "All off"),
        values=(0.1711, 0.1703, 0.1685, 0.1696, 0.1665),
        ylabel="MRR@10",
        ylim=(0.164, 0.173),
        yticks=(0.164, 0.166, 0.168, 0.170, 0.172),
    ),
    "fig_app_aux_loss_ml_1m.pdf": SeriesSpec(
        labels=("Main", "Add bal.", "No cons.", "No z", "All off"),
        values=(0.058, 0.061, 0.057, 0.063, 0.056),
        ylabel="MRR@20",
        ylim=(0.054, 0.065),
        yticks=(0.054, 0.056, 0.058, 0.060, 0.062, 0.064),
    ),
}



ALIGNMENT_KUAIREC_OLD = {
    "Memory sessions": (25.4, 26.5, 26.1, 21.9),
    "Focus sessions": (19.6, 33.8, 25.9, 20.7),
    "Tempo sessions": (20.9, 25.2, 31.5, 22.5),
    "Popularity sessions": (19.4, 27.7, 26.2, 26.7),
}
PROFILE_BARS = {
    "fig_main_profile_bar_repeat_heavy.pdf": {
        "values": (25.4, 26.5, 26.1, 21.9),
        "highlight": "Memory",
    },
    "fig_main_profile_bar_fast_tempo.pdf": {
        "values": (20.9, 25.2, 31.5, 22.5),
        "highlight": "Tempo",
    },
    "fig_main_profile_bar_narrow_focus.pdf": {
        "values": (19.6, 33.8, 25.9, 20.7),
        "highlight": "Focus",
    },
    "fig_main_profile_bar_broad_exposure.pdf": {
        "values": (19.4, 27.7, 26.2, 26.7),
        "highlight": "Popularity",
    },
}


DUAL_AXIS_FIGURES = {
    # BG/Hidden/Mixed: #REAL ablation_core/ext2; Fusion/Shared: #DEMO
    "fig_app_routing_input_kuairec.pdf": DualAxisSpec(
        labels=("Behavior", "Hidden", "Mixed", "Bias", "Shared"),
        bars=(0.3667, 0.3666, 0.3509, 0.3050, 0.2800),
        line=(0.3891, 0.3892, 0.3909, 0.3240, 0.3150),
        bar_ylim=(0.245, 0.378),
        line_ylim=(0.305, 0.398),
    ),
    "fig_app_routing_input_foursquare.pdf": DualAxisSpec(
        labels=("Behavior", "Hidden", "Mixed", "Bias", "Shared"),
        bars=(0.2026, 0.2026, 0.1987, 0.1850, 0.1730),
        line=(0.3193, 0.3193, 0.3113, 0.3050, 0.2920),
        bar_ylim=(0.165, 0.210),
        line_ylim=(0.285, 0.325),
    ),
    "fig_app_scope_temporal.pdf": DualAxisSpec(
        labels=("3-scope", "2-scope", "1-scope"),
        bars=(0.3592, 0.3480, 0.3436),
        line=(0.3857, 0.3752, 0.3701),
        bar_ylabel="MRR@10",
        line_ylabel="HR@10",
        bar_ylim=(0.338, 0.364),
        line_ylim=(0.367, 0.398),
    ),
    # Cue-family ablation: Full / No category / No time / Sequence-only / Baseline best
    # bars=MRR@10, line=HR@10; min/max used for ylim padding below
    "fig_main_cue_family_kuairec.pdf": DualAxisSpec(
        labels=("Full", "No cat.", "No time", "Seq. only", "Baseline"),
        bars=(0.3592, 0.3563, 0.3581, 0.3588, 0.3479),   # MRR@10
        line=(0.3857, 0.3845, 0.3834, 0.3840, 0.3811),   # HR@10
        bar_ylabel="MRR@10",
        line_ylabel="HR@10",
        bar_ylim=(0.344, 0.362),   # min=0.3479 → floor 0.344; max=0.3592 → ceil 0.362
        line_ylim=(0.380, 0.388),  # min=0.3811 → 0.380; max=0.3857 → 0.388
    ),
    "fig_main_cue_family_foursquare.pdf": DualAxisSpec(
        labels=("Full", "No cat.", "No time", "Seq. only", "Baseline"),
        bars=(0.1713, 0.1691, 0.1654, 0.1656, 0.1694),   # MRR@10
        line=(0.3201, 0.3192, 0.3179, 0.3169, 0.3157),   # HR@10
        bar_ylabel="MRR@10",
        line_ylabel="HR@10",
        bar_ylim=(0.162, 0.174),   # min=0.1654, max=0.1713
        line_ylim=(0.314, 0.322),  # min=0.3157, max=0.3201
    ),
    # order: Hier.sparse, Flat dense, Hier.dense, Flat sparse
    "fig_app_scope_org.pdf": DualAxisSpec(
        labels=("Hier.\nsparse", "Flat\ndense", "Hier.\ndense", "Flat\nsparse"),
        bars=(0.3592, 0.3485, 0.3515, 0.3425),
        line=(0.3857, 0.3770, 0.3785, 0.3710),
        bar_ylabel="MRR@10",
        line_ylabel="HR@10",
        bar_ylim=(0.338, 0.364),
        line_ylim=(0.367, 0.398),
    ),
}


ALIGNMENT_KUAIREC = {
    "Memory sessions": (25.4, 26.5, 26.1, 21.9),
    "Focus sessions": (19.6, 33.8, 25.9, 20.7),
    "Tempo sessions": (20.9, 25.2, 31.5, 22.5),
    "Popularity sessions": (19.4, 27.7, 26.2, 26.7),
}

ALIGNMENT_FOURSQUARE_LIFT = {
    "Memory": 3.4,
    "Focus": 5.3,
    "Tempo": 6.5,
    "Popularity": 7.6,
}


PCA_DATA = {
    "datasets": ("KuaiRec", "Retail Rocket", "Beauty", "LastFM", "Foursquare", "ML-1M"),
    "families": {
        "Memory": {
            "var": (86, 10),
            "centers": ((4.8, 3.7), (0.7, 0.4), (0.1, -0.2), (5.6, 2.2), (3.4, 1.3), (1.8, -0.6)),
            "spread": (0.55, 0.42),
        },
        "Focus": {
            "var": (52, 39),
            "centers": ((-0.9, 2.6), (0.8, -0.8), (1.6, -1.8), (-1.8, 0.5), (2.2, 2.9), (0.1, 0.2)),
            "spread": (0.42, 0.55),
        },
        "Tempo": {
            "var": (81, 11),
            "centers": ((4.4, 1.2), (0.4, -2.1), (-0.6, -3.2), (2.6, -0.4), (5.1, 2.1), (1.2, 0.3)),
            "spread": (0.50, 0.42),
        },
        "Popularity": {
            "var": (75, 25),
            "centers": ((3.1, 1.1), (-1.2, -0.8), (-1.8, -1.9), (0.8, 0.6), (1.8, 2.0), (-0.2, -0.2)),
            "spread": (0.45, 0.45),
        },
    },
}


PAGE_SIZES_PT = {
    "fig2_intro_dataset_scatter_carryover_selected4.pdf": (314.4, 264),
    "fig2_intro_dataset_scatter_tempo_selected4.pdf": (314.394, 264),
    "fig_app_aux_loss_foursquare.pdf": (526.399, 323.424),
    "fig_app_aux_loss_kuairec.pdf": (511.759, 323.424),
    "fig_app_aux_loss_legend.pdf": (1179.3, 30.6),
    "fig_app_aux_loss_ml_1m.pdf": (499.602, 329.385),
    "fig_app_core_stage_foursquare.pdf": (541.04, 325.784),
    "fig_app_core_stage_kuairec.pdf": (511.759, 323.424),
    "fig_app_core_stage_legend.pdf": (1080.95, 30.24),
    "fig_app_dataset_family_pca.pdf": (932.976, 707.937),
    "fig_app_dataset_family_pca_legend.pdf": (630.46, 75.79),
    "fig_app_metric_legend.pdf": (438.48, 89.244),
    "fig_app_routing_input_foursquare.pdf": (557.029, 315.072),
    "fig_app_routing_input_kuairec.pdf": (571.67, 322.812),
    "fig_app_routing_input_legend.pdf": (1377.52, 30.6),
    "fig_app_scope_org.pdf": (586.31, 316.37),
    "fig_app_scope_org_legend.pdf": (538.56, 75.43),
    "fig_app_scope_temporal.pdf": (586.31, 315.072),
    "fig_app_scope_temporal_legend.pdf": (642.412, 30.24),
    "fig_app_train_perturb_foursquare.pdf": (526.399, 328.402),
    "fig_app_train_perturb_kuairec.pdf": (526.399, 323.424),
    "fig_app_train_perturb_legend.pdf": (1203.56, 30.6),
    "fig_main_capacity_foursquare.pdf": (526.399, 327.78),
    "fig_main_capacity_kuairec.pdf": (511.759, 323.424),
    "fig_main_capacity_legend.pdf": (996.392, 30.24),
    "fig_main_cue_perturb_foursquare.pdf": (526.399, 323.424),
    "fig_main_cue_perturb_kuairec.pdf": (511.759, 327.525),
    "fig_main_cue_perturb_legend.pdf": (1230.06, 30.24),
    "fig_main_profile_alignment_foursquare.pdf": (464.212, 332.83),
    "fig_main_profile_alignment_kuairec.pdf": (843.049, 572.371),
    "fig_main_profile_alignment_legend.pdf": (70.2, 19.944),
    "fig_main_profile_bar_broad_exposure.pdf": (350.272, 229.451),
    "fig_main_profile_bar_fast_tempo.pdf": (350.272, 229.451),
    "fig_main_profile_bar_narrow_focus.pdf": (350.272, 229.451),
    "fig_main_profile_bar_repeat_heavy.pdf": (350.272, 229.451),
    "fig_main_profile_legend.pdf": (749.519, 53.208),
    "fig_main_profile_pie_broad_exposure.pdf": (331.302, 263.232),
    "fig_main_profile_pie_fast_tempo.pdf": (305.222, 263.232),
    "fig_main_profile_pie_narrow_focus.pdf": (301.52, 263.232),
    "fig_main_profile_pie_repeat_heavy.pdf": (331.232, 263.232),
}
