# 실제 리뷰어 관점의 Rebuttal 전략

작성일: 2026-05-26

## 1. 솔직한 판세

이 논문은 "엄청난 breakthrough"로 읽히지는 않는다. 하지만 CIKM 기준으로는 충분히 그럴듯한 논문이다. 핵심 아이디어가 한 문장으로 잡히고, figure와 ablation이 많고, recommendation/MoE라는 topical한 조합도 있다. 그래서 reviewer가 우호적이면 weak accept를 주기 쉽다.

문제는 반대로도 쉽다는 것이다. 이 논문은 누군가가 하나에 꽂히면 점수를 깎기 좋은 구조다.

- "FamouSRec랑 비교 안 했네?"
- "hand-crafted cue engineering 아닌가?"
- "Table 2에서 Retail Rocket/ML-1M은 별로 안 강한데 average rank로 포장한 거 아닌가?"
- "sessionization이 cue를 만들었는데 threshold 바꾸면?"
- "Popularity cue면 head bias 아님?"

이 중 하나에 꽂힌 reviewer가 있으면 논문 전체를 그 렌즈로 읽을 수 있다. Rebuttal 준비는 모든 checklist를 채우는 것이 아니라, **사람이 꽂힐 만한 렌즈를 미리 무디게 만드는 것**이 목표다.

## 2. Wall time에 대한 현실적인 판단

사용자 의견에 꽤 동의한다. wall-clock latency는 이 논문의 당락을 가를 가능성이 낮다.

왜냐하면:

- 이 논문은 systems paper가 아니다.
- sparse routing을 "실제 배포 속도 개선"으로 강하게 주장하지 않는다.
- Figure 6의 capacity control은 model capacity confound를 보는 것이지 deployment benchmark가 아니다.
- AI reviewer는 빈칸 채우듯이 "latency/FLOPs missing"을 자주 쓴다.
- 실제 사람도 적을 수는 있지만, 대개 reject의 주된 이유라기보다 보조적인 약점으로 쓴다.

그래도 완전히 무시하면 안 된다. sparse routing이라는 말을 쓴 이상, reviewer가 다음처럼 말할 수 있다.

> The paper motivates sparse routing but does not quantify computational overhead.

여기에 답하려고 며칠씩 wall-clock benchmark를 돌릴 필요는 없어 보인다. 더 좋은 대응은 다음 정도다.

- "우리는 SASRec 대비 wall-clock speedup을 claim하지 않는다"고 명확히 말한다.
- active parameter와 active expert count는 이미 control했다.
- active FLOP ratio와 cue computation complexity를 간단히 추가한다.
- 시간이 남으면 KuaiRec/Foursquare에서 sanity latency만 측정한다.

즉 wall time은 **있으면 좋은 보조자료**이지, P0 실험이 아니다. 이걸 하느라 FamouSRec, significance, sensitivity가 늦어지면 순서가 잘못된 것이다.

## 3. 실제 사람이 더 중요하게 볼 것

### 3.1 Closest baseline 공백

이게 제일 진짜다. FamouSRec가 논문 안에 related work로 들어가 있는데 baseline에 없으면, reviewer는 쉽게 이렇게 생각한다.

> 저자가 제일 가까운 논문을 알고 있는데 비교를 안 했다. 왜?

이 의심은 위험하다. 논문이 좋고 나쁘고를 떠나 신뢰 문제로 간다. FamouSRec가 RouteRec보다 약하게 나오면 좋고, 비슷하게 나와도 괜찮다. 중요한 건 "우리가 숨긴 게 아니다"를 보여주는 것이다.

### 3.2 평균 rank가 너무 예쁘다

`Avg. Rank 1.58 vs 3.89`는 읽기 좋지만, 사람 reviewer는 오히려 경계할 수 있다. 특히 Table 2를 자세히 보면 모든 dataset/metric에서 압도하는 그림은 아니다.

- LastFM은 강하다.
- KuaiRec/Foursquare도 좋다.
- Beauty는 HR gain이 크고 NDCG/MRR은 상대적으로 작다.
- Retail Rocket은 꽤 mixed다.
- ML-1M은 HR은 좋지만 NDCG/MRR은 best가 아니다.

이걸 reviewer가 먼저 지적하면 방어적으로 보인다. 저자가 먼저 인정하면 성숙해 보인다.

좋은 방향:

> RouteRec is strongest when behavioral cue separation is clear; on short or stable-preference datasets, the gains are smaller and sometimes metric-dependent.

이 문장은 논문을 약하게 만드는 게 아니라, 오히려 믿을 만하게 만든다.

### 3.3 Hand-crafted cue 의심

이 논문은 cue family가 장점이자 약점이다. 사람이 읽으면 이런 생각이 든다.

> 이거 feature engineering 잘 한 거 아닌가? learned model이 알아서 못 하나?

여기에 대한 가장 좋은 답은 세 겹이다.

1. deterministic cue는 inference-available, interpretable, perturbable하다는 목적이 있다.
2. Hidden MoE보다 낫다는 control이 있다.
3. window/top-k/learned cue-router sensitivity로 arbitrary하지 않음을 보인다.

특히 3번이 중요하다. 리뷰어가 "hand-crafted"라고 말했을 때 "interpretability"만 반복하면 약하다. 작은 control 결과가 있으면 훨씬 낫다.

### 3.4 Protocol 의심

추천시스템 리뷰어는 evaluation protocol에 민감하다. 특히 train에 없는 target 제외, sessionization, chronological split, pruning은 실제로 논문 운명을 좌우할 때가 있다.

이 논문은 protocol이 이상해 보이지는 않는다. 하지만 RouteRec이 session behavior cue를 쓰기 때문에 sessionization 의존성 질문이 자연스럽다.

가장 현실적인 최소 방어는:

- unseen target excluded ratio 보고
- denominator-including metric 재계산
- sessionization threshold는 시간이 있으면 1 dataset만

sessionization full sensitivity는 비용이 크다. 리뷰가 오기 전에 무리해서 6 datasets 전체를 다시 전처리할 필요는 없어 보인다.

### 3.5 Popularity bias

Popularity cue가 명시적으로 들어간다. 이건 reviewer가 정말 물을 수 있다. 특히 CIKM은 recommendation fairness/bias 감수성이 있다.

이 분석은 cost가 낮고 효과가 좋다.

- head/mid/tail target bucket
- tail coverage
- average recommendation popularity

이건 하는 게 좋다. 결과가 완벽하지 않아도 "we audited it" 자체가 좋다.

## 4. 실제 리뷰어 타입별 시나리오

### 타입 A: MoE/SR 방법론 reviewer

이 reviewer는 FamouSRec, FAME, Hidden MoE, learned routing에 꽂힌다.

예상 코멘트:

- closest MoE baseline missing
- hidden-state MoE only limited
- hand-crafted routing signal not compared to learned cue router
- top-k and family grouping arbitrary

미리 준비할 것:

- FamouSRec
- top-k sensitivity
- learned cue-router control
- expert usage/stability

이 reviewer는 wall time에는 별로 안 꽂힐 가능성이 높다.

### 타입 B: 추천시스템 benchmark reviewer

이 reviewer는 protocol과 baseline에 꽂힌다.

예상 코멘트:

- session-KNN/STAN missing
- target filtering may inflate scores
- sessionization threshold matters
- no significance test

미리 준비할 것:

- VSKNN/STAN
- unseen target ratio
- denominator-including metric
- std/CI/significance
- 가능하면 sessionization 1 dataset

이 reviewer가 가장 무섭다. 논문 아이디어를 좋게 봐도 "benchmark가 부족하다"로 borderline을 줄 수 있다.

### 타입 C: 일반 CIKM reviewer

이 reviewer는 큰 흐름을 본다.

예상 코멘트:

- clear idea, good experiments
- more efficiency analysis would help
- more related work
- clarify limitations

미리 준비할 것:

- concise rebuttal
- claim 조정
- active FLOP/parameter 설명
- limitation paragraph

이 reviewer는 잘 설득하면 점수가 올라간다.

### 타입 D: 비판적인 skeptical reviewer

이 reviewer는 한 가지 약점을 잡고 전체를 낮게 본다.

가능한 공격:

- "This is feature engineering"
- "Not enough novelty over FamouSRec/FAME"
- "Average rank hides mixed results"
- "No evidence of generality beyond SASRec"

이 reviewer를 완전히 돌리기는 어렵다. 목표는 meta-reviewer가 봤을 때 "authors answered reasonably"라고 느끼게 하는 것이다.

## 5. Rebuttal에서 실제로 점수를 올릴 만한 답변

점수를 올릴 가능성이 큰 답변:

1. "We added FamouSRec under the same protocol."
2. "We added per-seed std/CI and revised claims for ML-1M/Retail Rocket."
3. "We added sensitivity over H/w/top-k; default is not brittle."
4. "We report unseen-target filtering ratios and denominator-including metrics."
5. "We added head/mid/tail audit; gains are not solely head-item gains."

점수를 조금만 올릴 답변:

1. "We measured wall-clock latency."
2. "We added more related work."
3. "We will release code."
4. "We clarified notation."

물론 notation이 틀렸으면 고쳐야 한다. 하지만 최신 원고 기준으로는 notation보다 baseline/protocol/robustness가 훨씬 중요해 보인다.

## 6. 실험을 너무 많이 하면 생기는 문제

한 달 동안 이것저것 다 돌리면 오히려 위험하다.

- 결과가 서로 충돌할 수 있다.
- weak한 추가 실험을 rebuttal에 넣고 싶어질 수 있다.
- 핵심 답변이 흐려진다.
- 시간이 부족해서 FamouSRec 같은 핵심이 늦어진다.

따라서 실험은 "리뷰어 질문에 답하는 카드"로 생각하는 게 좋다. 모든 카드를 논문에 넣을 필요는 없다. 실제 리뷰가 왔을 때 필요한 카드만 꺼낸다.

## 7. 결과가 안 좋을 때의 현실적인 방어

### FamouSRec가 강하게 나오면

망한 건 아니다. RouteRec의 claim을 바꾼다.

나쁜 대응:

> RouteRec is still generally better because average rank...

좋은 대응:

> FamouSRec being competitive supports the broader thesis that behavior-derived routing is valuable. RouteRec differs by covering multiple interpretable behavioral axes and by exposing family-level routing diagnostics. The advantage is largest when non-frequency behavior cues are informative.

### VSKNN/STAN이 짧은 session dataset에서 이기면

이것도 망한 건 아니다. 오히려 honest하게 쓰면 된다.

> Neighborhood methods remain strong in short-session regimes. RouteRec is most beneficial in settings with richer cross-session behavioral evidence.

### tail performance가 약하면

인정하고 limitation으로 넣는다.

> Popularity-aware routing should be audited in deployment; our tail analysis shows mixed effects, suggesting that accuracy-oriented routing and exposure objectives may need to be combined.

### window sensitivity가 불안정하면

universal default claim을 낮춘다.

> Observation windows should be selected on validation; the main contribution is the behavior-guided routing framework, not a universal H/w choice.

## 8. 최종 추천

내가 실제로 이 논문 rebuttal을 준비한다면 우선순위는 이렇게 둔다.

1. FamouSRec를 끝낸다.
2. Table 2 per-seed/std/CI와 weak-cell 해석을 정리한다.
3. H/w/top-k sensitivity를 KuaiRec/Foursquare 중심으로 돌린다.
4. unseen target ratio와 denominator-including metric을 계산한다.
5. head-tail/coverage audit을 한다.
6. VSKNN 또는 STAN을 최소 Retail Rocket/Beauty/Foursquare에 돌린다.
7. learned cue-router control을 KuaiRec/Foursquare에 돌린다.
8. wall time은 시간이 남으면 sanity check만 한다.

핵심은 이것이다.

> 사람 리뷰어는 "없는 항목" 자체보다 "저자가 핵심 약점을 알고 공정하게 확인했는가"를 본다.

그래서 rebuttal 자료도 완벽한 추가 논문처럼 만들 필요 없다. 대신 reviewer가 꽂힐 만한 지점마다, 짧고 믿을 만한 확인 결과를 준비하는 것이 가장 현실적이다.

