# Rebuttal 응답 플레이북

이 문서는 실제 리뷰가 왔을 때 바로 꺼내 쓸 수 있는 논리와 문장 초안이다. 최종 rebuttal에서는 리뷰어 문장에 맞춰 더 짧게 다듬어야 한다.

## 1. 예상 주요 지적과 대응 우선순위

| 지적 | 나올 가능성 | 위험도 | 대응 우선순위 |
|---|---:|---:|---:|
| FamouSRec가 빠졌다 | 매우 높음 | 매우 높음 | 최우선 |
| latency/FLOPs가 없다 | 높음 | 높음 | 최우선 |
| significance/std가 없다 | 높음 | 높음 | 최우선 |
| hand-crafted cue가 arbitrary하다 | 높음 | 중간~높음 | 높음 |
| session-KNN/STAN 같은 baseline이 없다 | 중간~높음 | 중간~높음 | 높음 |
| popularity bias/head-tail 분석이 없다 | 중간 | 중간 | 높음 |
| window/top-k sensitivity가 없다 | 중간 | 중간 | 중간 |
| cue formula/final hyperparameter가 부족하다 | 중간 | 중간 | 중간 |
| second backbone이 없다 | 중간 | 중간~높음 | 선택 |
| sessionization threshold 의존성이 있다 | 중간 | 중간 | 선택 |

## 2. 전체 rebuttal 톤

추천 톤:

- "좋은 지적이다"를 먼저 인정한다.
- 결과가 있으면 숫자로 짧게 답한다.
- 결과가 없으면 왜 scope 밖인지 말하되, claim을 낮춘다.
- 과하게 "fully addresses"라고 하지 않는다.

피해야 할 톤:

- "Our method is clearly superior"처럼 강한 표현
- "This baseline is irrelevant" 같은 방어적 표현
- 평균 rank만 반복하는 답변
- "camera-ready에서 하겠다"만 쓰는 답변

## 3. Closest baseline: FamouSRec

### 리뷰어가 말할 법한 형태

> The paper cites FamouSRec but does not compare against it, even though it is the closest prior method using behavior/frequency-derived routing.

### 좋은 결과가 나온 경우

> We agree that FamouSRec is the closest routing-by-signal baseline. We have added it under the same preprocessing, validation, and ranking protocol. RouteRec remains stronger on the main datasets, especially where multiple behavioral axes beyond frequency are useful. This supports our claim that tempo, focus, memory, and popularity cues provide a broader routing criterion than frequency components alone.

### 비슷하거나 일부 지는 경우

> We agree that FamouSRec is an important comparison. Under our shared protocol, FamouSRec is competitive, which confirms that behavior-derived routing is a strong direction. RouteRec improves on datasets where non-frequency cues such as focus, carryover, and tempo are informative, while the gap is smaller where frequency structure dominates. We have revised the claim from broad superiority to the narrower contribution: a general, interpretable multi-family routing criterion for sessionized histories.

### 못 돌린 경우

> We agree that FamouSRec is highly relevant. We discuss it explicitly because it shares the high-level view that routing can be guided by behavior-derived signals. Its available implementation/protocol differs substantially from our sessionized next-item setting, so we could not include a fully controlled comparison within the rebuttal window. To address the concern, we added stronger routing controls under our protocol, including Hidden MoE and learned/cue-router variants, and clarified that our empirical claim is limited to the compared baselines.

못 돌린 경우의 설득력은 낮다. 가능하면 무조건 어떤 형태로든 결과를 만드는 게 낫다.

## 4. 효율성/latency/FLOPs

### 리뷰어가 말할 법한 형태

> Sparse routing may introduce overhead. The paper reports active parameter matching but no latency/FLOPs or memory analysis.

### 대응 논리

- 맞다. active parameter count는 deployment cost 전체가 아니다.
- 그래서 latency/memory/FLOPs를 추가했다.
- RouteRec은 zero-overhead를 주장하지 않는다.
- 핵심은 capacity-matched MoE 대비 더 좋은 accuracy-cost tradeoff다.

### 문장 초안

> We agree that active parameter matching alone does not characterize deployment cost. We therefore added latency, peak memory, and active-FLOP measurements for SASRec, SASRec-wide, Hidden MoE, and RouteRec under the same batch setting. RouteRec adds deterministic cue extraction and router scoring, so we do not claim zero-overhead sparsity. The new results show that the overhead is comparable to the matched MoE control while RouteRec achieves higher accuracy, supporting an accuracy-cost tradeoff rather than a pure efficiency claim.

## 5. Statistical significance

### 리뷰어가 말할 법한 형태

> Results are averaged over three seeds, but no confidence intervals or significance tests are reported.

### 대응 논리

- 동의한다.
- per-seed std/CI를 추가했다.
- 큰 dataset에서는 stable.
- 작은 margin은 claim을 낮췄다.

### 문장 초안

> We agree and added per-seed standard deviations and paired significance tests. The improvements on KuaiRec, Foursquare, LastFM, and Beauty HR are stable across seeds. For ML-1M and Retail Rocket, where the margins are smaller and cue-space separation is weaker, we now describe RouteRec as competitive rather than uniformly dominant. This revision better reflects the statistical evidence.

## 6. Hand-crafted cue vs learned cue

### 리뷰어가 말할 법한 형태

> The cue bank is hand-designed. A learned behavior encoder might perform similarly or better.

### 대응 논리

- deterministic cue는 단순 성능 장치가 아니라 routing criterion을 interpretable하게 분리하기 위한 설계다.
- hidden-state routing과 capacity control은 이미 있다.
- 가능하면 learned cue-router control 결과를 추가한다.
- learned version이 비슷해도 RouteRec의 interpretability와 perturbability가 남는다.

### 문장 초안

> The deterministic cue design is intentional: it keeps the routing signal available before the target, auditable, and separable from the predictive hidden state. To test whether the gain simply comes from adding a learned router, we added a matched learned cue-router control. The family-structured router remains stronger or comparable while providing interpretable routing profiles and direct cue perturbation tests. We have clarified that the contribution is not exhaustive feature engineering, but an explicit behavior-grounded routing criterion.

## 7. Session-KNN/STAN baseline

### 리뷰어가 말할 법한 형태

> Strong session-neighborhood baselines are missing, and such methods can be competitive in session-aware recommendation.

### 대응 논리

- 동의한다. 특히 short sessions에서는 중요하다.
- 하나 이상 추가했다면 결과를 짧게 말한다.
- RouteRec의 claim을 "all prior approaches"가 아니라 "compared neural/MoE baselines under shared protocol"로 낮춘다.

### 문장 초안

> We agree that neighborhood session baselines are important for contextualizing absolute performance. We added a strong session-neighborhood baseline under the same chronological split and ranking protocol. It is competitive on short-session datasets, as expected, while RouteRec remains strongest on datasets with richer behavioral variation. We revised the wording to avoid claiming universal superiority over all session-based methods.

## 8. Popularity bias / long-tail

### 리뷰어가 말할 법한 형태

> Since RouteRec includes popularity cues, it may amplify popularity bias.

### 대응 논리

- 좋은 지적이다.
- head/mid/tail audit을 추가한다.
- recommendation popularity와 coverage도 같이 본다.
- 결과가 mixed면 limitation으로 인정한다.

### 문장 초안

> This is an important concern because Popularity is one of the cue families. We added a head/mid/tail evaluation by training-frequency buckets and report recommendation popularity and coverage. The gains are not explained solely by head-item targets; RouteRec remains competitive on mid/tail buckets on the main datasets. We also added a discussion noting that popularity-aware routing should be audited in deployments where exposure fairness is critical.

## 9. Window/top-k sensitivity

### 리뷰어가 말할 법한 형태

> The macro H=5 and micro w=5 windows, and the top-k routing choices, appear arbitrary.

### 대응 논리

- fixed default는 compact design을 위한 것.
- sensitivity 추가.
- default가 robust plateau 안에 있음을 보이면 충분.
- top-3 group은 one-hot specialization이 아니라 mixed behavior를 허용하기 위한 선택.

### 문장 초안

> We added sensitivity analyses for macro history length, micro window size, and routing top-k. The default H=5, w=5, and top-3/top-2 routing are not a fragile single point: nearby settings produce similar performance. Top-1 group routing is too restrictive, while dense group routing weakens behavior-specific allocation. This also explains why routing profiles show stable route shifts rather than one-hot family assignment.

## 10. Evaluation protocol and unseen targets

### 리뷰어가 말할 법한 형태

> Excluding held-out targets unseen during training and restricting candidates to train-observed items may inflate scores.

### 대응 논리

- 모든 방법에 동일 적용.
- train에 없는 item embedding은 학습되지 않았으므로 ranking 대상에서 제외하는 표준 처리.
- excluded ratio를 보고한다.
- denominator-including variant가 있으면 상대 순위 유지 여부를 말한다.

### 문장 초안

> The filtering is applied identically to all methods and avoids ranking items whose embeddings were never updated during training. To make the absolute scores easier to interpret, we now report the excluded-target ratio for each dataset. We also checked a denominator-including variant where unseen targets count as misses; the main relative conclusions are unchanged.

## 11. Expert collapse / load balancing

### 리뷰어가 말할 법한 형태

> Without load balancing, expert usage may collapse or become unstable.

### 대응 논리

- RouteRec은 uniform expert use가 목표가 아니다.
- behavior-dependent concentration이 목표다.
- collapse 여부는 utilization entropy/histogram으로 확인한다.
- load balancing은 ablation에서 성능을 약간 해친다.

### 문장 초안

> RouteRec intentionally does not enforce uniform load because the goal is behavior-dependent routing, not balanced assignment for its own sake. We added utilization diagnostics and effective-expert counts. The model shows selective but non-collapsed usage, and the matched-family route lifts are stable across seeds. This is consistent with the auxiliary-loss ablation, where adding load balancing slightly hurts accuracy.

## 12. Second backbone / portability

### 리뷰어가 말할 법한 형태

> The method is only evaluated with a SASRec backbone, so the routing principle may not generalize.

### 대응 논리

- 이 지적은 맞다.
- rebuttal 안에 second backbone을 넣기는 비용이 클 수 있다.
- claim을 낮추고, architecture가 FFN replacement라 transferable하다는 구조적 설명을 한다.
- 가능하면 small BERT4Rec/GRU4Rec-routed variant 하나만 추가하면 좋다.

### 문장 초안

> We agree that evaluating additional backbones would further test portability. In this submission, we focus on isolating the routing criterion under a fixed SASRec backbone, which keeps the comparison controlled across cue routing, hidden-state routing, and capacity-matched variants. We have revised the text to present RouteRec as evidence for behavior-guided routing in a SASRec-style sequential backbone, rather than a fully demonstrated universal plug-in for all SR architectures.

## 13. Claim 조정 가이드

리뷰가 세게 오면 다음처럼 claim을 낮추는 것이 좋다.

### 기존에 피해야 할 표현

- "RouteRec comprehensively outperforms prior methods"
- "behavior cues solve expert allocation"
- "sparse routing improves efficiency"
- "experts specialize by behavior"

### 추천 표현

- "RouteRec outperforms the compared baselines under a shared protocol"
- "observed session behavior is an effective routing criterion"
- "RouteRec offers an accuracy-cost tradeoff under matched active budgets"
- "routing profiles show behavior-aligned route shifts"

## 14. 실제 rebuttal 구조

리뷰가 왔을 때 전체 답변은 다음 구조가 좋다.

1. 감사 및 핵심 요약: "We thank the reviewers for recognizing..."
2. 가장 큰 공통 지적 2~3개 먼저 답변: FamouSRec, efficiency, significance
3. 그 다음 secondary concerns: sensitivity, popularity, protocol
4. 마지막으로 revision commitments: wording, tables, appendix

문장 구조는 계속 이렇게 간다.

> We agree with this concern. We added/check X. The result is Y. We revised the claim/text to Z.

## 15. Rebuttal에서 가장 중요한 숫자 후보

미리 만들어두면 좋은 숫자:

- RouteRec vs best baseline delta, std/CI, p-value by dataset/metric
- FamouSRec vs RouteRec by dataset/metric
- latency/session 또는 throughput for SASRec, SASRec-wide, Hidden MoE, RouteRec
- peak memory
- active FLOPs 또는 active non-item params
- head/mid/tail HR/NDCG
- excluded target ratio
- top-k/window sensitivity best/default/neighbor setting
- expert utilization entropy/effective experts

이 숫자들이 준비되어 있으면, 실제 리뷰 문장 대부분에 짧고 자신 있게 답할 수 있다.

