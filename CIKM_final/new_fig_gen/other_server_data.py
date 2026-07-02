"""
figure_data.py — 모든 figure 데이터를 한 곳에서 편집

#REAL   실제 실험 결과 (ablation_core / ablation_ext2_real_summary.csv / special_summary)
#DEMO   실험 미실시 — 가설 기반 placeholder. 직접 채워 넣을 것.

metric은 main table 기준인 @10 으로 통일.

build_new_routerec_figures.py 를 실행하면 이 파일의 값이 CSV로 반영됩니다.
절대 CSV 파일을 직접 수정하지 마세요 — 빌드 시 덮어씁니다.
"""

# ==============================================================
# § CAP — Capacity Control (§4.4)
#   main_capacity_selected.csv  →  fig_main_capacity_*.pdf
#
#   columns: dataset_display, setting, test_mrr10, test_ndcg10, test_hr10
#
#   SASRec / RouteRec : special_summary paper_* 값 (main table 기준)
#   SASRec wide       : ext2 cap_sasrec_dim_large best run (base_rank=3, KuaiRec)
#                       ext2 cap_sasrec_dim_med mean(10), Foursquare
#   Hidden MoE        : ablation_core router_hidden_only (rank=103)
# ==============================================================
CAPACITY = [
    # KuaiRec                mrr10   ndcg10  hr10
    ("KuaiRec", "SASRec",      0.2320, 0.2620, 0.3072),  # #REAL special_summary paper values
    ("KuaiRec", "SASRec wide", 0.3302, 0.3400, 0.3709),  # #REAL ext2 dim_large seed3
    ("KuaiRec", "Hidden MoE",  0.3593, 0.3666, 0.3892),  # #REAL ablation_core rank=103
    ("KuaiRec", "RouteRec",    0.3525, 0.3605, 0.3857),  # #REAL special_summary paper values

    # Foursquare              mrr10   ndcg10  hr10
    ("Foursquare", "SASRec",      0.1555, 0.1895, 0.3003),  # #REAL special_summary paper values
    ("Foursquare", "SASRec wide", 0.1634, 0.2002, 0.3191),  # #REAL ext2 dim_med mean(10)
    ("Foursquare", "Hidden MoE",  0.1661, 0.2026, 0.3193),  # #REAL ablation_core rank=103
    ("Foursquare", "RouteRec",    0.1713, 0.2048, 0.3201),  # #REAL special_summary paper values
]

# ==============================================================
# § EVAL_PERTURB — Evaluation-time Cue Perturbation (main fig)
#   main_eval_perturb_selected.csv  →  fig_main_cue_perturb_*.pdf
#
#   columns: dataset_display, setting, intact_mrr10, drop_pct, std_drop_pct
#
#   drop_pct = % drop relative to intact RouteRec MRR@10
#   실험 미실시 — 아래는 가설 기반 수치. 채워 넣을 것.
# ==============================================================
EVAL_PERTURB_INTACT = {
    "KuaiRec":    0.3525,  # #REAL special_summary paper MRR@10
    "Foursquare": 0.1713,  # #REAL special_summary paper MRR@10
}

EVAL_PERTURB = [
    # KuaiRec — 가설: behavioral signal 풍부 → drop 큼
    ("KuaiRec", "Zero cues",      28.5, 3.2),  # #DEMO
    ("KuaiRec", "Shuffle cues",   18.3, 2.8),  # #DEMO
    ("KuaiRec", "Global permute", 21.4, 2.5),  # #DEMO
    ("KuaiRec", "Role swap",      35.7, 2.1),  # #DEMO

    # Foursquare — 가설: signal 약해 → drop 작음
    ("Foursquare", "Zero cues",       4.8, 1.1),  # #DEMO
    ("Foursquare", "Shuffle cues",    2.9, 1.4),  # #DEMO
    ("Foursquare", "Global permute",  3.7, 0.9),  # #DEMO
    ("Foursquare", "Role swap",       5.1, 0.7),  # #DEMO
]

# ==============================================================
# § PROFILE — Routing Profile (KuaiRec, 3 behavioral slices)
#   main_profile_alignment.csv  →  fig_main_profile_*_*.pdf
#
#   columns: slice, stage, routed_family, usage_share_pct
#
#   실험 미실시 — 학습된 모델에서 실제 routing logit 추출 필요.
#   slice: Repeat-heavy / Fast-tempo / Narrow-focus (행동 극단 subset)
#     Repeat-heavy → Memory expert dominant
#     Fast-tempo   → Tempo expert dominant
#     Narrow-focus → Focus expert dominant
#   stage: macro / mid / micro
#   usage_share_pct: % (0–100)
#
#   값은 첨부 이미지 기반 추정치. 실제 logit 추출 후 교체 필요.
# ==============================================================
PROFILE = {
    # {slice: {family: [macro_%, mid_%, micro_%]}}
    # Repeat-heavy: Memory-dominant (~33%), others ~22%
    "Repeat-heavy": {
        "Memory":   [33.5, 32.8, 34.1],  # #DEMO dominant family
        "Focus":    [22.1, 22.4, 21.7],  # #DEMO
        "Tempo":    [22.8, 22.3, 22.5],  # #DEMO
        "Exposure": [21.6, 22.5, 21.7],  # #DEMO
    },
    # Fast-tempo: Tempo-dominant (~32%), others ~22-23%
    "Fast-tempo": {
        "Memory":   [22.3, 21.8, 22.0],  # #DEMO
        "Focus":    [22.1, 22.5, 21.9],  # #DEMO
        "Tempo":    [32.4, 33.1, 33.8],  # #DEMO dominant family
        "Exposure": [23.2, 22.6, 22.3],  # #DEMO
    },
    # Narrow-focus: Focus-dominant (~34%), others ~21-22%
    "Narrow-focus": {
        "Memory":   [21.5, 21.9, 20.8],  # #DEMO
        "Focus":    [34.8, 35.4, 35.1],  # #DEMO dominant family
        "Tempo":    [22.2, 21.5, 22.4],  # #DEMO
        "Exposure": [21.5, 21.2, 21.7],  # #DEMO
    },
    # Broad-exposure: Exposure-dominant (~32%), others ~21-24%
    # 낮은 popularity 아이템 탐색, 높은 diversity → Exposure expert 집중
    "Broad-exposure": {
        "Memory":   [21.2, 20.8, 21.5],  # #DEMO
        "Focus":    [23.4, 24.1, 23.8],  # #DEMO
        "Tempo":    [23.1, 22.7, 23.4],  # #DEMO
        "Exposure": [32.3, 32.4, 31.3],  # #DEMO dominant family
    },
}

# ==============================================================
# § B1 — Routing Input Comparison (Appendix B.1)
#   appendix_routing_input.csv  →  fig_app_routing_input_*.pdf
#
#   columns: dataset_display, setting, test_ndcg10, test_hit10
#
#   Behavior-guided : ablation_core router_feature_only (rank=102)
#   Hidden router   : ablation_core router_hidden_only  (rank=103)
#   Mixed H+B       : ext2 router_w4bxd_both, mean over seeds
#   Fusion bias     : 실험 미실시 → #DEMO (scaled from ndcg10 neighbours)
#   Shared FFN      : 실험 미실시 → #DEMO
# ==============================================================
ROUTING_INPUT = [
    # KuaiRec                      ndcg10  hit10
    ("KuaiRec", "Behavior-guided", 0.3664, 0.3891),  # #REAL ablation_core rank=102
    ("KuaiRec", "Hidden router",   0.3666, 0.3892),  # #REAL ablation_core rank=103
    ("KuaiRec", "Mixed H+B",       0.3709, 0.3909),  # #REAL ext2 b1 mean(4 seeds)
    ("KuaiRec", "Fusion bias",     0.3050, 0.3240),  # #DEMO
    ("KuaiRec", "Shared FFN",      0.2800, 0.3150),  # #DEMO

    # Foursquare                   ndcg10  hit10
    ("Foursquare", "Behavior-guided", 0.2026, 0.3193),  # #REAL ablation_core rank=102
    ("Foursquare", "Hidden router",   0.2026, 0.3193),  # #REAL ablation_core rank=103
    ("Foursquare", "Mixed H+B",       0.1987, 0.3113),  # #REAL ext2 b1 mean(10 seeds)
    ("Foursquare", "Fusion bias",     0.1850, 0.3050),  # #DEMO
    ("Foursquare", "Shared FFN",      0.1730, 0.2920),  # #DEMO
]

# ==============================================================
# § B2a — Temporal Scope (Appendix B.2)
#   appendix_scope_temporal.csv  →  fig_app_scope_temporal.pdf
#
#   columns: setting, test_ndcg10, test_hit10
#   실험 미실시 → 모두 #DEMO
# ==============================================================
SCOPE_TEMPORAL = [
    # setting          ndcg10  hit10
    ("3-scope", 0.3503, 0.3699),  # #DEMO
    ("2-scope", 0.3430, 0.3612),  # #DEMO
    ("1-scope", 0.3376, 0.3561),  # #DEMO
]

# ==============================================================
# § B2b — Routing Organisation (Appendix B.2)
#   appendix_scope_routing_org.csv  →  fig_app_scope_org.pdf
#
#   columns: setting, test_ndcg10, test_hit10
#   실험 미실시 → 모두 #DEMO
# ==============================================================
SCOPE_ORG = [
    # setting              ndcg10  hit10
    ("Hier. sparse", 0.3503, 0.3699),  # #DEMO
    ("Hier. dense",  0.3455, 0.3645),  # #DEMO
    ("Flat dense",   0.3425, 0.3620),  # #DEMO
    ("Flat sparse",  0.3385, 0.3580),  # #DEMO
]

# ==============================================================
# § B3 — Train-Time Routing Sources & Cue Corruption (Appendix B.3)
#   appendix_train_perturb.csv  →  fig_app_train_perturb_*.pdf
#
#   columns: dataset_display, setting, mean_mrr10
#
#   Full / Feature only / Hidden only : ablation_core (ranks 201 / 102 / 103)
#   Train shuffle / Train zero        : ext2 b3, mean over seeds
#     KuaiRec: 4 seeds each
#     Foursquare: shuffle=6 seeds, zero=10 seeds
# ==============================================================
TRAIN_PERTURB = [
    # KuaiRec               mrr10
    ("KuaiRec", "Full",          0.3592),  # #REAL ablation_core rank=201
    ("KuaiRec", "Feature only",  0.3592),  # #REAL ablation_core rank=102
    ("KuaiRec", "Hidden only",   0.3593),  # #REAL ablation_core rank=103
    ("KuaiRec", "Train shuffle", 0.3439),  # #REAL ext2 b3 mean(4)
    ("KuaiRec", "Train zero",    0.3488),  # #REAL ext2 b3 mean(4)

    # Foursquare             mrr10
    ("Foursquare", "Full",          0.1661),  # #REAL ablation_core rank=201
    ("Foursquare", "Feature only",  0.1661),  # #REAL ablation_core rank=102
    ("Foursquare", "Hidden only",   0.1661),  # #REAL ablation_core rank=103
    ("Foursquare", "Train shuffle", 0.1652),  # #REAL ext2 b3 mean(6)
    ("Foursquare", "Train zero",    0.1668),  # #REAL ext2 b3 mean(10)
]

# ==============================================================
# § CORE_STAGE — Core Stage Ablation (Appendix)
#   appendix_core_stage.csv  →  fig_app_core_stage_*.pdf
#
#   columns: dataset_display, setting, mean_test_mrr10
#
#   모두 ablation_core 실측값
#   ⚠ KuaiRec: No macro (0.3638) > Full (0.3592)
#     — macro stage가 KuaiRec에서 약간 역효과. 논문 narrative 조정 필요.
# ==============================================================
CORE_STAGE = [
    # KuaiRec               mrr10
    ("KuaiRec", "Full",      0.3592),  # #REAL ablation_core rank=201
    ("KuaiRec", "No macro",  0.3638),  # #REAL ablation_core rank=202  ← Full보다 높음
    ("KuaiRec", "No mid",    0.3496),  # #REAL ablation_core rank=203
    ("KuaiRec", "No micro",  0.3388),  # #REAL ablation_core rank=204
    ("KuaiRec", "Dense FFN", 0.3258),  # #REAL ablation_core rank=205

    # Foursquare             mrr10
    ("Foursquare", "Full",      0.1661),  # #REAL ablation_core rank=201
    ("Foursquare", "No macro",  0.1616),  # #REAL ablation_core rank=202
    ("Foursquare", "No mid",    0.1586),  # #REAL ablation_core rank=203
    ("Foursquare", "No micro",  0.1606),  # #REAL ablation_core rank=204
    ("Foursquare", "Dense FFN", 0.1620),  # #REAL ablation_core rank=205
]

# ==============================================================
# § AUX_LOSS — Auxiliary Loss Sensitivity (Appendix)
#   appendix_aux_loss.csv  →  fig_app_aux_loss_*.pdf
#
#   columns: dataset_display, setting, mean_test_mrr10, delta_pct
#
#   실험 미실시 → 모두 #DEMO
#   delta_pct = (variant - full) / full * 100
# ==============================================================
AUX_LOSS_FULL = {
    "KuaiRec":    0.3592,  # #REAL ablation_core rank=201 MRR@10 (aux 실험 baseline)
    "Foursquare": 0.1661,  # #REAL ablation_core rank=201 MRR@10
}

AUX_LOSS_DELTA = [
    # dataset        setting            delta_pct
    ("KuaiRec",    "No consistency",  -3.3),  # #DEMO
    ("KuaiRec",    "No z-loss",       -2.1),  # #DEMO
    ("KuaiRec",    "Add balance",     -1.2),  # #DEMO
    ("KuaiRec",    "All aux off",     -5.7),  # #DEMO
    ("Foursquare", "No consistency",  -1.6),  # #DEMO
    ("Foursquare", "No z-loss",       -0.9),  # #DEMO
    ("Foursquare", "Add balance",     -0.5),  # #DEMO
    ("Foursquare", "All aux off",     -2.8),  # #DEMO
]
