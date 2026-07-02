# Rebuttal 대비 상세 실험 계획서

작성일: 2026-05-26  
범위: FamouSRec 구현/실험은 이미 진행 중이라고 보고, 그 외 rebuttal 대비 실험과 분석을 정리한다.

## 0. 현실적인 우선순위

AI 리뷰는 자주 `latency/FLOPs`, `significance`, `sensitivity`, `more baselines`를 모두 같은 무게로 나열한다. 실제 사람 리뷰어는 보통 그렇지 않다. 한두 가지에 꽂힌다. 이 논문에서 사람이 꽂힐 가능성이 큰 지점은 다음 순서다.

| 우선순위 | 리뷰어가 꽂힐 만한 의심 | 지금 미리 해야 하나 | 이유 |
|---:|---|---|---|
| 1 | FamouSRec/가장 가까운 routing baseline이 없다 | 예 | 논문 핵심 claim과 직접 충돌한다. 리뷰 보고 시작하면 늦다. |
| 2 | Table 2가 평균 rank로 좋아 보이지만 일부 셀은 약하다 | 예 | std/CI, per-seed, significance는 rebuttal에서 바로 방어해야 한다. |
| 3 | hand-crafted cue/window/top-k가 임의적이다 | 예 | RouteRec 설계 전체의 신뢰성 문제다. 짧은 sensitivity가 필요하다. |
| 4 | evaluation protocol/sessionization/filtering이 결과를 만든 것 아닌가 | 예 | CIKM 추천시스템 reviewer가 실제로 집요하게 볼 수 있다. |
| 5 | Popularity cue가 head bias를 키운 것 아닌가 | 예 | 추천시스템 논문에서 꽤 자연스러운 질문이다. |
| 6 | session-KNN/STAN 같은 단순 강한 baseline이 없다 | 가능하면 예 | 리뷰어가 session-rec 쪽이면 크게 볼 수 있다. |
| 7 | learned cue router와 비교가 없다 | 가능하면 예 | hand-crafted cue 공격에 대한 좋은 보조 방어다. |
| 8 | wall-clock latency가 없다 | 낮음 | 없으니까 적는 리뷰어가 많다. 논문 채택을 좌우할 1순위는 아닐 가능성이 높다. |

따라서 wall time은 **P0에서 내린다**. 대신 다음 정도는 가볍게 준비한다.

- active non-item parameter count는 이미 있으니 정리
- routed FFN active FLOP의 이론식 또는 상대비
- macro/mid/micro cue 계산 복잡도 설명
- 가능하면 작은 sanity latency 1개, 하지만 이것 때문에 주요 실험을 미루지는 않음

## 1. 실행 패키지 요약

### P0: 리뷰를 보고 시작하면 늦는 것

| 패키지 | 산출물 | 새 학습 필요 | 예상 효과 |
|---|---|---:|---|
| P0-A. 결과 신뢰도 패키지 | per-seed/std/CI/significance, Table 2 check | 없음 또는 낮음 | 평균 rank 의심 방어 |
| P0-B. 평가 protocol 패키지 | unseen target ratio, denominator-including metric, filtering 설명 | 없음 | metric inflation 의심 방어 |
| P0-C. cue/window/top-k sensitivity | H/w/top-k 소규모 grid | 있음 | arbitrary design 의심 방어 |
| P0-D. popularity/head-tail audit | bucket별 HR/NDCG/MRR, coverage, avg pop | 없음 또는 낮음 | popularity bias 의심 방어 |
| P0-E. routing stability diagnostics | expert usage, entropy, matched-family lift std | 없음 또는 낮음 | collapse/specialization 의심 방어 |

### P1: 리뷰어가 해당 분야면 크게 먹히는 것

| 패키지 | 산출물 | 새 학습 필요 | 예상 효과 |
|---|---|---:|---|
| P1-A. session-neighborhood baseline | VSKNN 또는 STAN 결과 | 중간 | session-rec reviewer 방어 |
| P1-B. learned cue-router control | family-structured vs unstructured cue-router | 중간 | hand-crafted cue 비판 방어 |
| P1-C. noisy/missing cue robustness | category noise, timestamp quantization | 중간 | deployability/robustness 방어 |

### P2: 시간이 남으면 좋은 것

| 패키지 | 산출물 | 새 학습 필요 | 예상 효과 |
|---|---|---:|---|
| P2-A. second backbone | BERT4Rec 또는 GRU4Rec routed variant | 높음 | portability 방어 |
| P2-B. sessionization threshold | threshold 0.5x/default/2x | 높음 | preprocessing 의존성 방어 |
| P2-C. wall-clock benchmark | latency/memory table | 낮음~중간 | 있으면 좋지만 주전장은 아님 |

## 2. 공통 실험 원칙

모든 추가 실험은 다음 규칙을 따른다. 이 부분은 그대로 실험 README에 복사해도 된다.

### Dataset

기본 6개 dataset:

- KuaiRec
- Foursquare
- LastFM
- Retail Rocket
- Beauty
- ML-1M

소규모 sensitivity는 2~3개 dataset만 사용한다.

추천 subset:

- KuaiRec: RouteRec이 강하고 cue variation이 잘 보이는 대표
- Foursquare: time/focus cue가 중요한 중간 규모 대표
- Retail Rocket 또는 ML-1M: 약한/경쟁적인 셀 대표

### Metrics

기본 metrics:

- HR@10
- NDCG@10
- MRR@10

보조 metrics:

- HR@5/20, NDCG@5/20, MRR@5/20은 기존 protocol과 맞춰 저장하되 rebuttal에는 필요한 것만 쓴다.
- Avg. Rank는 rebuttal에서는 남용하지 않는다. reviewer가 약한 셀을 가린다고 볼 수 있다.

### Seeds

기본:

- seed 3개가 이미 있으면 그대로 사용
- 새로 돌리는 P0 sensitivity는 최소 seed 3개가 이상적
- 시간이 부족하면 sensitivity는 seed 1개로 먼저 screening 후, 중요한 조합만 seed 3개

추천 seed 표기:

- `seed=2024, 2025, 2026` 또는 기존 논문 seed와 동일한 값

### Model selection

기본 원고와 같은 rule:

- validation 9개 metric 평균으로 best checkpoint 선택

추가 방어용으로 하나 더 계산:

- `select_by=valid_NDCG@10`
- `select_by=valid_MRR@10`

이것은 새 학습 없이 checkpoint/log가 있으면 재집계로 가능할 수 있다. 만약 checkpoint가 없으면 P0-A에서 "selection rule sensitivity는 future check"로 낮춘다.

### 산출물 저장 구조

추천 구조:

```text
CIKM_final/review/rebuttal_exp/
  00_integrity/
    table2_seed_stats.csv
    table2_route_vs_best.csv
    table2_sanity_notes.md
  01_protocol/
    unseen_target_ratio.csv
    denominator_including_metrics.csv
  02_sensitivity/
    window_sensitivity.csv
    topk_sensitivity.csv
    sensitivity_summary.md
  03_bias/
    head_tail_metrics.csv
    recommendation_popularity.csv
    coverage_metrics.csv
  04_routing/
    expert_usage.csv
    route_entropy.csv
    matched_family_lift.csv
  05_baselines/
    session_knn_results.csv
  06_controls/
    learned_router_results.csv
```

모든 csv는 최소한 다음 columns를 갖는다.

```text
dataset, model, variant, seed, split, metric, k, value
```

variant 예:

- `main`
- `H1_w5`
- `H3_w5`
- `H5_w5`
- `H10_w5`
- `H5_w1`
- `H5_w3`
- `H5_w10`
- `gk1_ek2`
- `gk2_ek2`
- `gk3_ek2`
- `gk4_ek2`

## 3. P0-A: 결과 신뢰도 패키지

### 목적

Table 2가 평균만 보고 좋아 보인다는 의심을 줄인다. 특히 ML-1M/Retail Rocket처럼 RouteRec이 모든 metric에서 이기지 않는 dataset을 정직하게 정리한다.

### 비교 대상

모든 Table 2 모델:

- SASRec
- GRU4Rec
- TiSASRec
- FEARec
- DuoRec
- BSARec
- FAME
- DIF-SR
- FDSA
- RouteRec

FamouSRec 결과가 준비되면 별도 column 또는 별도 table에 추가한다.

### 필요한 입력

각 run별 test metric:

```text
dataset, model, seed, HR@10, NDCG@10, MRR@10
```

가능하면 validation metric과 selected checkpoint 정보도 저장:

```text
dataset, model, seed, selected_epoch, valid_HR@10, valid_NDCG@10, valid_MRR@10
```

### 분석 절차

1. Table 2 숫자 재현 확인
2. 각 dataset/metric에서 best non-RouteRec baseline 찾기
3. RouteRec과 best baseline의 차이 계산
4. seed별 paired difference 계산
5. 평균, std, 95% CI 계산
6. paired t-test 또는 Wilcoxon signed-rank test 계산
7. seed가 3개라 p-value가 약하면 bootstrap CI를 같이 보고
8. Table 2 이상치 확인

### Table 2 sanity check

반드시 확인할 항목:

- HR@10 >= NDCG@10 >= MRR@10 관계가 깨지는 셀이 있는지
- NDCG와 MRR 차이가 비정상적으로 큰 셀이 있는지
- 같은 model이 특정 dataset에서만 갑자기 망가지는지
- Avg. Rank 계산이 tie 처리까지 일관적인지

현재 old review에서 지적했던 `TiSASRec KuaiRec MRR` 같은 이상치가 최신 원고에는 없어 보이지만, 실제 숫자 생성 로그와 다시 대조하는 것이 좋다.

### 출력 파일

`table2_seed_stats.csv`

```text
dataset, model, metric, mean, std, ci95_low, ci95_high, n_seed
```

`table2_route_vs_best.csv`

```text
dataset, metric, routerec_mean, best_baseline, best_mean, delta, rel_delta_pct, ci95_low, ci95_high, p_value, significant_flag
```

`table2_sanity_notes.md`

```markdown
# Table 2 Sanity Notes

## Checks
- Metric monotonicity: pass/fail
- Avg. Rank recomputation: pass/fail
- Any corrected values: none/list

## Weak Cells
- Retail Rocket NDCG/MRR: ...
- ML-1M NDCG/MRR: ...
```

### Rebuttal 사용법

좋은 결과:

> We added per-seed standard deviations and paired tests. The main gains remain stable on KuaiRec, Foursquare, LastFM, and Beauty, while we now describe ML-1M and Retail Rocket more conservatively.

애매한 결과:

> The added variance analysis shows that RouteRec is strongest on datasets with clear cue separation and competitive on Retail Rocket/ML-1M. We revised the wording to avoid implying uniform dominance.

## 4. P0-B: 평가 protocol 방어 패키지

### 목적

`held-out target이 train에 없으면 제외`, `candidate를 train-observed items로 제한`하는 protocol이 absolute score를 부풀렸다는 지적에 답한다.

### 필요한 입력

각 dataset의 split 파일 또는 processed interaction:

```text
train.inter
valid.inter
test.inter
```

필수 columns:

```text
user_id, item_id, session_id, timestamp
```

실제 column 이름은 repo format에 맞춘다.

### 분석 절차

각 dataset에 대해:

1. train item set 생성
2. valid/test target item 추출
3. target item이 train item set에 없는 비율 계산
4. excluded count와 remaining count 계산
5. original metric과 denominator-including metric 비교

denominator-including metric:

- 기존 평가에서 제외된 target을 모두 miss로 처리
- 즉 `metric_including = metric_original * retained_count / total_count`
- 이 방식은 새 ranking 없이 계산 가능하다.

### 출력 파일

`unseen_target_ratio.csv`

```text
dataset, split, total_targets, retained_targets, excluded_targets, excluded_ratio
```

`denominator_including_metrics.csv`

```text
dataset, model, seed, metric, original_value, retained_targets, total_targets, denominator_including_value
```

### 해석 기준

좋은 상황:

- excluded ratio가 낮다.
- denominator-including으로 바꿔도 relative ordering이 거의 유지된다.

애매한 상황:

- sparse dataset에서 excluded ratio가 높다.
- 그래도 모든 방법에 동일 적용이고 relative comparison이 유지된다고 말한다.

위험한 상황:

- excluded ratio와 RouteRec gain이 강하게 상관된다.
- 이 경우 main claim을 "absolute score"가 아니라 "under the standard train-observed-item protocol"로 제한한다.

### Rebuttal 사용법

> We now report the fraction of held-out targets excluded because they are unseen in training. The rule is applied identically to all methods and avoids ranking untrained item embeddings. We also computed a denominator-including variant where unseen targets count as misses; the main relative conclusions are unchanged.

## 5. P0-C: Window sensitivity

### 목적

macro `H=5 sessions`, micro `w=5 positions`가 arbitrary하다는 공격을 막는다. 이 실험은 리뷰를 보고 시작하면 늦다. model retraining이 필요할 가능성이 크기 때문이다.

### Dataset

최소:

- KuaiRec
- Foursquare

가능하면 추가:

- ML-1M 또는 Retail Rocket

선정 이유:

- KuaiRec: cue separation 강함
- Foursquare: time/focus cue가 중요
- ML-1M/Retail Rocket: gain이 작거나 session이 특이해서 robustness 확인 가능

### 비교 variant

macro H sensitivity:

| Variant | Macro H | Micro w | 나머지 |
|---|---:|---:|---|
| H1_w5 | 1 | 5 | default |
| H3_w5 | 3 | 5 | default |
| H5_w5 | 5 | 5 | default |
| H10_w5 | 10 | 5 | default |

micro w sensitivity:

| Variant | Macro H | Micro w | 나머지 |
|---|---:|---:|---|
| H5_w1 | 5 | 1 | default |
| H5_w3 | 5 | 3 | default |
| H5_w5 | 5 | 5 | default |
| H5_w10 | 5 | 10 | default |

전체 7 variants다. H5_w5는 중복 default.

### Training setting

가능하면:

- RouteRec final selected config 고정
- learning rate/dropout/expert config는 main experiment와 동일
- 새 hyperparameter tuning 금지
- seed 3개

시간 부족 시:

- seed 1개로 7 variants screening
- best/default/위험한 variant만 seed 3개

### 수집 metrics

```text
dataset, variant, seed, HR@10, NDCG@10, MRR@10
```

추가:

```text
macro_valid_ratio, micro_valid_ratio
```

H/w가 커질 때 실제로 history가 부족한 sample이 얼마나 되는지 봐야 한다.

### 출력 파일

`window_sensitivity.csv`

```text
dataset, variant, H, w, seed, metric, value
```

`window_sensitivity_summary.md`

포함할 내용:

- default 대비 best variant 차이
- worst reasonable variant 차이
- dataset별 해석

### 해석 기준

좋은 결과:

- H=3/5/10, w=3/5/10이 비슷하다.
- H=1 또는 w=1만 낮다.

말할 수 있는 것:

> The default is not a fragile point; nearby windows are stable, while extremely short windows remove useful context.

애매한 결과:

- dataset마다 best H/w가 다르다.

말할 수 있는 것:

> The optimal observation scale is dataset-dependent, but RouteRec remains competitive across reasonable windows.

위험한 결과:

- default만 좋고 나머지는 크게 낮다.

대응:

- "we selected H and w on validation"이라고 말해야 한다.
- main text에서 universal default처럼 보이는 표현을 줄인다.

## 6. P0-C2: Routing top-k sensitivity

### 목적

top-3 groups/top-2 experts가 arbitrary하다는 공격과, Figure 4 route share가 32~35%로 modest하다는 공격을 동시에 막는다.

### Dataset

최소:

- KuaiRec
- Foursquare

가능하면:

- Retail Rocket

### 비교 variant

우선 group top-k만 바꾼다.

| Variant | Group top-k | Expert top-k | 해석 |
|---|---:|---:|---|
| gk1_ek2 | 1 | 2 | hard family assignment |
| gk2_ek2 | 2 | 2 | moderate sparse |
| gk3_ek2 | 3 | 2 | default |
| gk4_ek2 | 4 | 2 | group-dense |

시간이 더 있으면 expert top-k 추가:

| Variant | Group top-k | Expert top-k |
|---|---:|---:|
| gk3_ek1 | 3 | 1 |
| gk3_ek2 | 3 | 2 |
| gk3_ek3 | 3 | 3 |

### Training setting

- RouteRec final config 고정
- seed 3개 권장
- hyperparameter retuning 없이 구조만 변경

### 수집 metrics

Accuracy:

```text
dataset, variant, seed, HR@10, NDCG@10, MRR@10
```

Routing:

```text
dataset, variant, seed, scope, group_entropy, effective_groups, matched_family_lift
```

### 출력 파일

`topk_sensitivity.csv`

```text
dataset, variant, group_topk, expert_topk, seed, metric, value
```

`topk_routing_diagnostics.csv`

```text
dataset, variant, seed, scope, group_entropy, effective_groups, matched_family_lift
```

### 해석 기준

좋은 결과:

- gk3_ek2가 best 또는 near-best
- gk1은 너무 hard해서 낮음
- gk4는 dense해서 낮거나 interpretability 약함

말할 수 있는 것:

> Top-3 group routing is a tradeoff: it allows mixed behavioral profiles while still producing behavior-aligned route shifts.

애매한 결과:

- gk2가 best

말할 수 있는 것:

> Nearby sparse settings are comparable; the design is not brittle to top-k.

위험한 결과:

- gk4 dense가 가장 좋음

대응:

- sparse routing의 claim을 낮추고, family grouping의 중요성을 강조한다.

## 7. P0-D: Popularity/head-tail audit

### 목적

Popularity cue가 head item을 더 추천해서 metric을 올렸다는 의심에 답한다.

### Dataset

최소:

- KuaiRec
- Foursquare
- Beauty
- ML-1M

가능하면 6개 전체.

### 비교 모델

최소:

- SASRec
- best non-RouteRec baseline per dataset
- FAME
- RouteRec

가능하면:

- FamouSRec
- FDSA
- DuoRec

### Bucket 정의

training item frequency 기준.

기본 3 buckets:

- head: top 20% items by frequency
- mid: middle 60%
- tail: bottom 20%

보조 5 buckets:

- Q1 tail
- Q2
- Q3
- Q4
- Q5 head

3 buckets가 rebuttal에는 더 읽기 쉽다.

### Metrics

Target bucket performance:

- HR@10 by target bucket
- NDCG@10 by target bucket
- MRR@10 by target bucket

Recommendation distribution:

- average training popularity of top-10 recommended items
- median training popularity of top-10 recommended items
- tail recommendation ratio@10
- catalog coverage@10
- Gini coefficient of recommended item distribution, 가능하면

### 필요한 prediction output

각 test example에 대해 top-10 recommended item list가 필요하다.

권장 schema:

```text
dataset, model, seed, user_id, session_id, target_item, target_bucket, rank, recommended_item, recommended_item_train_freq
```

rank는 1~10.

만약 top-10 list 저장이 없고 target rank만 있으면 target bucket performance만 먼저 계산한다.

### 출력 파일

`head_tail_metrics.csv`

```text
dataset, model, seed, target_bucket, metric, value, n_examples
```

`recommendation_popularity.csv`

```text
dataset, model, seed, avg_rec_pop, median_rec_pop, tail_rec_ratio, coverage_at10, gini
```

### 해석 기준

좋은 결과:

- RouteRec gain이 head에만 몰리지 않음
- mid/tail에서도 best 또는 competitive
- coverage가 SASRec보다 나쁘지 않음

애매한 결과:

- head gain이 가장 큼, tail은 비슷

말할 수 있는 것:

> Popularity cues help head/tail calibration but do not solely explain the gains; tail performance remains competitive.

위험한 결과:

- tail 성능/coverage가 크게 하락

대응:

- limitation에 넣고, popularity regularization 또는 re-ranking은 future work.
- accept에는 치명적이지 않지만 ethical/practical concern으로 인정.

## 8. P0-E: Routing stability와 expert usage

### 목적

Figure 4가 group-level 평균만 보여주기 때문에, reviewer가 "실제로 expert specialization이 있는가", "collapse 아닌가", "seed마다 안정적인가"를 물을 수 있다.

### Dataset

최소:

- KuaiRec
- Foursquare

가능하면:

- LastFM

### 필요한 로그

각 evaluation example의 routing weight:

```text
dataset, seed, split, scope, user_id, session_id, position, group, expert, route_weight
```

top-k hard selection 후 weight를 저장하는 것이 좋다.

### 분석 1: Group usage

각 scope별 group route mass:

```text
group_mass[g] = mean over examples/positions sum_k route_weight[g,k]
```

출력:

```text
dataset, seed, scope, group, group_mass
```

### 분석 2: Expert usage

각 expert의 activation frequency:

```text
activation_freq[g,k] = mean 1(route_weight[g,k] > 0)
```

각 expert의 average mass:

```text
expert_mass[g,k] = mean route_weight[g,k]
```

출력:

```text
dataset, seed, scope, group, expert, activation_freq, expert_mass
```

### 분석 3: Entropy/effective experts

Group entropy:

```text
H_group = - sum_g p_g log p_g
effective_groups = exp(H_group)
```

Expert entropy:

```text
H_expert = - sum_{g,k} p_{g,k} log p_{g,k}
effective_experts = exp(H_expert)
```

출력:

```text
dataset, seed, scope, group_entropy, effective_groups, expert_entropy, effective_experts
```

### 분석 4: Matched-family lift with error bars

Figure 4와 같은 slice를 seed별로 다시 계산한다.

Slices:

- repeat-heavy: top quartile repeat ratio
- fast-tempo: top quartile pace score
- narrow-focus: bottom quartile category entropy
- broad-popularity: bottom quartile item popularity 또는 원고 정의 유지

출력:

```text
dataset, seed, slice_name, matched_family, matched_share, uniform_baseline, lift_pp
```

### 해석 기준

좋은 결과:

- effective experts가 1에 가깝지 않다.
- matched-family lift가 seed별로 일관됨.
- 일부 concentration은 있지만 dead expert가 많지 않다.

말할 수 있는 것:

> RouteRec is selective but not collapsed.

애매한 결과:

- 일부 scope나 family에서 expert가 적게 쓰임.

말할 수 있는 것:

> Expert usage is intentionally non-uniform because RouteRec does not optimize load balancing; nevertheless, multiple experts receive non-trivial mass and matched-family lifts are stable.

위험한 결과:

- 거의 하나의 group/expert만 사용.

대응:

- z-loss/consistency weight 조정 실험을 소규모로 추가.
- load balance off claim을 완화.

## 9. P1-A: Session-neighborhood baseline

### 목적

session-aware recommendation에서 neural baseline보다 SKNN/STAN이 강한 경우가 있다. 이걸 안 넣으면 사람이 꽂힐 수 있다. 특히 CIKM reviewer가 Jannach/Latifi류 benchmark를 아는 경우 위험하다.

### 후보

우선순위:

1. VSKNN
2. STAN
3. SKNN
4. Sequential Rules 또는 Markov transition

최소 하나만 한다면 VSKNN. 시간이 조금 더 있으면 VSKNN + STAN.

### Dataset

최소:

- Retail Rocket
- Beauty
- Foursquare

가능하면 6개 전체.

이유:

- 짧은 session/e-commerce에서 neighborhood baseline이 강할 수 있다.
- RouteRec이 강한 KuaiRec/LastFM만 돌리면 방어력이 낮다.

### Evaluation protocol

반드시 원고와 동일:

- same processed sessions
- same chronological split
- same train-observed candidate set
- same unseen target filtering
- last item prediction for held-out session

### Hyperparameter grid

VSKNN:

```text
k_neighbors: [100, 500, 1000]
sample_size: [5000, 10000, all]
weighting: [linear, same, div]
idf_weighting: [true, false]
last_n_days: [none]
```

STAN:

```text
k_neighbors: [100, 500, 1000]
sample_size: [5000, 10000, all]
lambda_spw: [1, 2, 5]
lambda_snh: [2, 5, 10]
lambda_inh: [1, 2, 5]
```

SKNN:

```text
k_neighbors: [100, 500, 1000]
sample_size: [5000, 10000, all]
similarity: [cosine, jaccard]
```

### Model selection

- validation MRR@10 기준 best
- validation NDCG@10 기준 best도 보조 저장

neighborhood baseline은 neural model처럼 9 metric 평균 선택이 자연스럽지 않을 수 있으므로, rebuttal에서는 다음처럼 설명한다.

> We tune neighborhood baselines on validation MRR@10/NDCG@10 under the same chronological split.

### 출력 파일

`session_knn_results.csv`

```text
dataset, model, variant, hyperparams_json, select_metric, split, metric, k, value
```

`session_knn_best.csv`

```text
dataset, model, select_metric, HR@10, NDCG@10, MRR@10, best_hyperparams_json
```

### 해석 기준

좋은 결과:

- RouteRec이 대부분 이김.

애매한 결과:

- Retail Rocket/Beauty에서 VSKNN이 강함.

대응:

- "short-session neighborhood methods are competitive" 인정.
- RouteRec의 기여를 "neural/MoE routing criterion"으로 좁힘.

위험한 결과:

- VSKNN/STAN이 여러 dataset에서 RouteRec보다 강함.

대응:

- main paper claim을 많이 낮춰야 한다.
- 그래도 CIKM accept 가능성이 완전히 사라지진 않는다. RouteRec은 MoE routing design contribution으로 남는다.

## 10. P1-B: Learned cue-router control

### 목적

hand-crafted cue family가 과하다는 의심에 답한다. Hidden MoE는 hidden-state routing control이지만, learned behavior encoder control은 아니다.

### Dataset

최소:

- KuaiRec
- Foursquare

가능하면:

- ML-1M

### 비교 variant

#### Variant 1: RouteRec default

- family-structured hierarchical router
- deterministic cue vector
- group top-k=3, expert top-k=2

#### Variant 2: Flat Cue-MLP Router

- input: same full cue vector
- no family-level group router
- MLP outputs logits for all `G*K` experts directly
- top-6 experts selected to match active expert count
- same expert blocks as RouteRec

#### Variant 3: Family-agnostic Group Router

- input: same full cue vector
- group router exists but groups are not tied to Tempo/Focus/Memory/Popularity slices
- random or learned partition of experts
- top-3 groups, top-2 experts

#### Variant 4: Hidden MoE

- existing hidden-state router
- include as reference

### Fixed settings

- same backbone
- same expert count
- same active expert count
- same active non-item params as close as possible
- same training epochs/early stopping
- no broad retuning if time limited

### 출력 파일

`learned_router_results.csv`

```text
dataset, variant, seed, metric, value
```

`learned_router_routing.csv`

```text
dataset, variant, seed, scope, entropy, effective_experts, matched_family_lift
```

### 해석 기준

좋은 결과:

- RouteRec default > Flat Cue-MLP > Hidden MoE

말할 수 있는 것:

> The gain is not merely from adding a learned router over extra features; family structure matters.

애매한 결과:

- Flat Cue-MLP 비슷함.

말할 수 있는 것:

> Learned cue routing is competitive, but RouteRec provides interpretable family-level route profiles and direct cue perturbation.

위험한 결과:

- Flat Cue-MLP가 더 좋음.

대응:

- RouteRec claim을 interpretability/design principle로 조정.
- hierarchical semantic grouping은 accuracy-only optimum이 아니라 interpretable routing constraint라고 설명.

## 11. P1-C: Noisy/missing cue robustness

### 목적

metadata가 완벽하지 않을 때 RouteRec이 깨지는지 확인한다.

### Dataset

최소:

- KuaiRec
- Foursquare

### Variant

Category noise:

| Variant | 설명 |
|---|---|
| cat_noise_10 | item group label 10% random replacement |
| cat_noise_30 | item group label 30% random replacement |
| cat_noise_50 | item group label 50% random replacement |

Timestamp quantization:

| Variant | 설명 |
|---|---|
| time_hour | timestamp를 hour 단위로 quantize |
| time_day | timestamp를 day 단위로 quantize |
| time_shuffle_within_day | 같은 day 안에서 timestamp shuffle |

Popularity coarsening:

| Variant | 설명 |
|---|---|
| pop_bucket_5 | exact frequency 대신 5 quantile bucket |
| pop_bucket_10 | exact frequency 대신 10 quantile bucket |

### Training/eval 방식

두 가지가 있다.

1. Train-time noise: noisy cue로 학습하고 noisy cue로 평가
2. Eval-time noise: clean model을 freeze하고 cue만 corrupt해서 평가

추천:

- 먼저 eval-time noise로 빠르게 확인
- 중요한 noise만 train-time noise로 재학습

### 출력 파일

`cue_noise_eval.csv`

```text
dataset, noise_type, noise_level, train_noise, eval_noise, seed, metric, value
```

### 해석 기준

좋은 결과:

- noise가 증가해도 gradual degradation

애매한 결과:

- category noise에는 약하지만 no-category variant가 여전히 괜찮음

위험한 결과:

- 작은 noise에도 크게 붕괴

대응:

- RouteRec은 reliable metadata가 있는 환경에서 더 적합하다고 limitation.

## 12. P2-C: Wall-clock/efficiency는 어떻게 다룰까

### 현실 판단

사용자 의견에 동의한다. wall time은 실제로 논문 평가를 좌우하는 핵심이라기보다, "sparse routing인데 cost를 안 썼네"라는 리뷰 채우기성 지적일 가능성이 꽤 높다. 특히 이 논문은 systems paper가 아니라 recommendation/modeling paper다.

그래도 완전히 무시하면 안 되는 이유:

- sparse routing이라는 단어가 들어간다.
- capacity control Figure 6이 있으므로 cost 질문이 자연스럽게 이어진다.
- rebuttal에서 "we do not claim deployment speedup"이라고 말할 근거가 필요하다.

### 최소 대응

새 wall-clock benchmark를 크게 돌리지 말고 다음만 준비한다.

1. Active parameter table 정리
2. Active expert count 정리
3. Theoretical active FFN FLOP ratio 계산
4. Cue computation complexity 설명

### 계산할 것

For each routed FFN layer:

```text
d = hidden dimension
d_ff = expert inner dimension
n_active = group_topk * expert_topk
n_total = G * K
L = sequence length

active_ffn_flops_per_position ≈ n_active * 2 * d * d_ff
dense_all_expert_flops_per_position ≈ n_total * 2 * d * d_ff
sparse_ratio = n_active / n_total
```

RouteRec default:

```text
G = 4
K = 3
n_total = 12
group_topk = 3
expert_topk = 2
n_active = 6
sparse_ratio = 6 / 12 = 0.5
```

Router scoring cost는 보조:

```text
router_flops ≈ cue_dim * router_hidden + router_hidden * (G + G*K)
```

이 값은 item scoring softmax나 attention/FFN보다 작을 가능성이 높다.

### 선택적 wall-clock sanity

정말 시간이 있으면 다음만 한다.

Dataset:

- KuaiRec
- Foursquare

Models:

- SASRec
- SASRec-wide
- Hidden MoE
- RouteRec

Measurement:

- fixed batch size
- no data loading 포함/제외 둘 다 가능하면 저장
- 100 warmup batches
- 500 measured batches
- mean, median, p95

출력:

`efficiency_sanity.csv`

```text
dataset, model, batch_size, include_dataloader, mean_ms_per_batch, median_ms_per_batch, p95_ms_per_batch, peak_memory_mb
```

### Rebuttal 문장

> We do not claim wall-clock speedup over SASRec. Our capacity control isolates active model capacity, and we now add active-FLOP/parameter accounting to clarify the cost. RouteRec activates 6 of 12 experts per routed block; macro/mid cues are computed once per session and micro cues use a fixed local window. A full systems optimization is outside the scope of this modeling paper.

이 정도면 충분하다. 다른 중요한 실험을 밀어내면서 wall time에 시간을 쓰는 것은 추천하지 않는다.

## 13. P2-B: Sessionization threshold sensitivity

### 목적

session boundary가 cue를 만든다는 점 때문에, preprocessing artifact라는 의심을 줄인다.

### 현실 판단

이건 중요하지만 비용이 크다. raw preprocessing부터 다시 해야 할 수 있고, baseline도 같이 돌려야 한다. 리뷰가 실제로 이걸 강하게 물으면 그때 "we agree, future work"로 넘길 수도 있다. 다만 시간이 남으면 한 dataset만 해도 방어력이 있다.

### Dataset

추천:

- Foursquare

이유:

- session length가 너무 길지도 짧지도 않음
- temporal behavior가 중요

### Variant

기존 threshold를 `T`라고 할 때:

| Variant | Threshold |
|---|---:|
| sess_0.5T | 0.5 * T |
| sess_T | T |
| sess_2T | 2 * T |

### 비교 모델

최소:

- SASRec
- best baseline from Table 2
- RouteRec

가능하면:

- FamouSRec

### 출력 파일

`sessionization_sensitivity.csv`

```text
dataset, threshold_variant, model, seed, metric, value
```

`sessionization_stats.csv`

```text
dataset, threshold_variant, n_sessions, avg_len, median_len, n_items, n_test_targets, excluded_ratio
```

## 14. 한 달 실행 플랜

### 2026-05-26 ~ 2026-06-02: 데이터/로그 기반 방어 먼저

목표: 새 학습 없이 만들 수 있는 방어 자료를 끝낸다.

- P0-A Table 2 per-seed/std/CI 수집
- P0-A Table 2 sanity check
- P0-B unseen target ratio 계산
- P0-B denominator-including metric 계산
- P0-D head/tail target bucket metric 계산
- P0-E expert usage 로그가 있는지 확인
- FamouSRec 진행 상태 점검

완료 기준:

- `table2_route_vs_best.csv`
- `unseen_target_ratio.csv`
- `head_tail_metrics.csv`
- `expert_usage.csv` 또는 "로그 없음" 판단

### 2026-06-03 ~ 2026-06-12: 리뷰 보고 하면 늦는 학습 실험

목표: H/w/top-k sensitivity를 먼저 돌린다.

- P0-C window sensitivity: KuaiRec/Foursquare seed 1 screening
- P0-C2 top-k sensitivity: KuaiRec/Foursquare seed 1 screening
- 중요한 variant만 seed 3개 확장
- P1-A VSKNN 또는 STAN 구현/실행 시작

완료 기준:

- `window_sensitivity.csv`
- `topk_sensitivity.csv`
- `sensitivity_summary.md`

### 2026-06-13 ~ 2026-06-23: reviewer-dependent 방어 강화

목표: baseline과 learned control을 준비한다.

- P1-A VSKNN/STAN 3개 dataset 이상 완료
- P1-B learned cue-router control KuaiRec/Foursquare 실행
- P1-C noisy cue eval-time corruption 실행
- 필요하면 selected train-time noise만 실행

완료 기준:

- `session_knn_best.csv`
- `learned_router_results.csv`
- `cue_noise_eval.csv`

### 2026-06-24 ~ 2026-06-30: rebuttal-ready 정리

목표: 실제 리뷰가 오면 바로 붙일 수 있는 table과 문장을 준비한다.

- 좋은 결과/애매한 결과/위험한 결과 분류
- 각 지적별 3문장 답변 초안 작성
- main claim 수정 후보 작성
- wall-clock은 하지 않았으면 active-FLOP 설명만 정리

완료 기준:

- `rebuttal_ready_tables.md`
- `rebuttal_ready_claim_adjustments.md`
- `risky_results_notes.md`

### 2026-06-30 ~ 2026-07-10: 실제 rebuttal 기간

목표: 리뷰어가 실제로 물은 것만 넣는다.

- 리뷰어별 concern mapping
- P0/P1 결과 중 필요한 것만 사용
- 결과가 약한 실험은 굳이 넣지 않는다
- "we added"와 "we revised"를 명확히 분리

## 15. 최종 우선순위 한 장 요약

가장 먼저:

1. FamouSRec
2. Table 2 std/CI/significance
3. unseen target ratio + denominator-including metric
4. H/w/top-k sensitivity
5. head-tail audit

그 다음:

6. expert usage/stability
7. VSKNN/STAN
8. learned cue-router
9. noisy cue robustness

낮은 우선순위:

10. wall-clock latency
11. second backbone
12. full sessionization threshold sensitivity

이 계획의 기준은 단순하다. **리뷰를 보고 시작하면 늦는 것, 그리고 reviewer가 accept/reject 판단에 실제로 쓸 가능성이 큰 것부터 한다.**

