# 리뷰 종합 및 수정 계획

이 문서는 `CIKM_final/review/` 아래의 AI-assisted review 3개를 종합하고, 추가 실험 없이 현재 원고를 어떻게 보강하면 좋을지 정리한 것이다. 목표는 교수님이 abstract/introduction에서 보여준 방향과 맞추는 것이다: 핵심 주장을 더 빨리 보이게 하고, 과한 표현은 낮추고, 리뷰어가 의심할 지점을 미리 설명하는 방식.

## 전체 판단

세 리뷰 모두 논문의 중심 아이디어는 긍정적으로 본다. 공통적으로 이해한 핵심 기여는 다음이다.

> RouteRec은 session-aware sequential recommendation에서 관측 가능한 session behavior를 MoE expert allocation의 routing signal로 사용한다.

리뷰들이 좋게 본 부분은 deterministic cue families, macro/mid/micro scopes, hierarchical sparse routing, routing-profile analysis, cue perturbation, capacity control이다. 즉, 아이디어 자체가 안 먹히는 상황은 아니다. 위험한 부분은 “이 증거가 충분한가?”, “더 단순한 설명은 아닌가?”, “실제로 쓸 때 비용이나 metadata 문제는 없는가?” 쪽이다.

따라서 새 실험이 어렵다면, 가장 효과적인 수정은 notation, evaluation protocol, limitation, related work, mixed result interpretation을 더 방어적으로 다듬는 것이다.

## 리뷰들이 공통으로 지적한 약점

### 1. MoE/SR 관련연구 부족

반복된 지적:

- FAME은 비교하지만, 최근 MoE-based sequential recommendation 논문들이 빠져 있을 수 있다.
- RouteRec이 “MoE를 썼다”가 아니라 “무엇으로 routing하느냐”에서 새롭다는 점을 더 분명히 해야 한다.
- 리뷰가 제안한 최신 논문명 중 일부는 hallucination 가능성이 있으니, 실제 citation 전에 반드시 확인해야 한다.

수정 방향:

- `MoE in Recommendation`, `MoE Routing Design`을 보강한다.
- RouteRec이 최초의 MoE-SR이라고 주장하지 않는다.
- 기존 MoE는 hidden state, modality, facet, task/domain label 등에 의존하고, RouteRec은 inference 전에 관측 가능한 session behavior를 explicit routing criterion으로 사용한다고 대비한다.

추천 문장:

> Recent MoE recommenders show that expert decomposition can improve sequential modeling, but they typically route using learned hidden states, modalities, or model-specific facets. RouteRec studies a complementary routing criterion: observed behavior computed from sessionized logs before the target is observed.

### 2. 계산 비용과 실용성 설명 부족

반복된 지적:

- latency, throughput, memory, FLOPs 분석이 없다.
- multi-scope routing이 비싸 보일 수 있다.
- capacity control은 parameter count를 통제할 뿐 wall-clock cost를 설명하지 않는다.

수정 방향:

- appendix에 `Computational Cost Discussion` 같은 짧은 subsection을 추가한다.
- 새 측정이 없다면 measured latency table을 억지로 만들지 말고 architecture 기반 설명을 넣는다.
- macro/mid cues는 example당 한 번 계산되어 broadcast되고, micro는 fixed window `w=5`만 사용하며, top-k sparse experts만 활성화된다고 설명한다.

추천 문장:

> Capacity matching controls the number of active non-item parameters, but it does not fully characterize wall-clock efficiency. RouteRec adds deterministic cue extraction and router scoring. Macro and mid cues are computed once per example and broadcast across positions, while micro cues use a fixed local window. We leave full deployment-oriented latency optimization to future work.

### 3. 평가 프로토콜과 metric inflation 가능성

반복된 지적:

- training에 없는 held-out target을 evaluation에서 제외한다.
- candidate set을 training-observed items로 제한한다.
- validation metric 9개의 평균으로 model selection을 한다.
- confidence interval/significance test가 없다.

수정 방향:

- unseen target 제외는 모든 방법에 동일하게 적용되며, embedding이 학습되지 않은 item을 ranking하지 않기 위한 표준 처리라고 명확히 쓴다.
- 가능하면 dataset별 excluded target ratio를 계산해 appendix에 추가한다. 이건 새 학습 실험이 아니라 데이터 집계라 시간이 된다면 해볼 만하다.
- mean validation metric 선택은 특정 metric 하나에 과적합하지 않기 위한 선택이라고 설명한다.
- seed별 결과가 이미 있으면 std를 추가하고, 없으면 작은 차이에 대해 과한 표현을 피한다.

추천 문장:

> This filtering affects only evaluation examples whose target item is absent from the training split and is applied identically to every method. We use it because such items have no trained item embeddings under the shared protocol. We report the filtered-target ratio in Appendix X to contextualize absolute scores.

### 4. Routing profile의 concentration이 modest해 보임

반복된 지적:

- matched family route share가 32-35% 정도이고 uniform baseline은 25%다.
- group top-k가 4개 중 3개라서 route mass가 퍼져 보인다.
- “specialized expert usage”라고 하기에는 세기가 부족해 보일 수 있다.

수정 방향:

- “hard specialization”처럼 들리는 표현을 피한다.
- “consistent behavior-aligned route shift”로 표현한다.
- top-3 group selection은 의도적으로 mixed behavior를 허용하므로 one-hot routing을 기대하지 않는다고 설명한다.
- 각 subset은 한 cue 기준으로 만든 것이지, session 전체가 그 family 하나로만 설명되는 것이 아니라고 덧붙인다.

추천 문장:

> Because RouteRec uses top-3 group selection, the expected behavior is not one-hot assignment to a single family. The relevant signal is whether the matched family consistently receives the largest share under behaviorally selected slices. The observed 7.0-10.1 point increase over the uniform baseline indicates a stable route shift rather than exclusive specialization.

### 5. Hand-crafted cue bank와 metadata 의존성

반복된 지적:

- Focus cues는 item-group label에 의존한다.
- cue engineering이 rigid하거나 domain-specific으로 보일 수 있다.
- timestamp/category가 없거나 noisy하면 어떻게 되는지 궁금해한다.

수정 방향:

- cue bank는 exhaustive feature engineering이 아니라 compact하고 portable한 common log evidence라고 설명한다.
- grouping label이 없을 때 Focus cue는 zero-fill하고, router는 Tempo/Memory/Popularity에 의존할 수 있다고 명시한다.
- 단, metadata가 부족하면 routing evidence가 약해질 수 있다는 limitation은 인정한다.

추천 문장:

> RouteRec does not require all cue families to be equally informative in every dataset. When item grouping labels are unavailable, grouping-dependent Focus cues are zero-filled and the router can rely on Tempo, Memory, and Popularity cues. This design favors portability over exhaustive feature engineering, but it also means that domains with sparse metadata may provide less routing evidence.

### 6. Notation과 재현성

반복된 지적:

- group index `g`, within-group expert index `c`, flattened expert index `e`가 헷갈릴 수 있다.
- route consistency와 z-loss 수식을 더 명확히 정의해야 한다.
- cue formula와 normalization이 아직 요약 수준이다.
- per-dataset final hyperparameter가 부족하다.

현재 상태:

- 지금 `CIKM.tex`는 review가 지적한 것보다 이미 많이 정리되어 있다.
- 그래도 notation은 리뷰어 신뢰에 직결되므로 한 번 더 다듬는 가치가 크다.

수정 방향:

- router equation 앞에 작은 symbol paragraph를 추가한다.
- `c`는 group 안의 expert index로만 쓰고, flattened `e`는 수식에서 피한다.
- appendix에 cue formula/normalization table을 추가한다.
- 가능하면 log/config에서 per-dataset final hyperparameters를 뽑아 넣는다.

추천 문장:

> We use `c` to index experts within group `g`; the flattened expert index is not used in the router equations.

### 7. Marginal or mixed results

반복된 지적:

- Retail Rocket과 ML-1M에서는 결과가 경쟁적이다.
- Beauty는 HR gain에 비해 NDCG/MRR gain이 작다.
- Avg. Rank가 약한 cell을 가리는 것처럼 보일 수 있다.

수정 방향:

- 이미 현재 원고가 정직하게 해석하고 있어서 방향은 좋다.
- RouteRec은 behavioral variation이 충분할 때 더 잘 작동한다는 점을 명확히 한다.
- Beauty는 sparse e-commerce setting에서 top-10 안에 target을 넣는 데는 도움이 되지만, top-10 내부의 fine-grained ranking 개선은 더 작다고 해석한다.

추천 문장:

> The Beauty result suggests that behavior-guided routing improves candidate inclusion more than fine-grained within-list ordering in sparse e-commerce sessions. This is consistent with the larger HR gain and smaller NDCG/MRR gains.

### 8. Baseline 폭

반복된 지적:

- session-KNN, graph heuristics, RepeatNet/SR-GNN 같은 baseline이 없다.
- 최신 state-space/MoE baseline이 빠져 있을 수 있다.

수정 방향:

- “comprehensive”나 “all prior approaches” 같은 표현은 피한다.
- “nine representative baselines” 또는 “nine strong baselines spanning...” 정도로 말한다.
- omitted families는 related work나 limitation에서 언급한다.
- 새 baseline을 돌릴 수 없다면, routing criterion 차이를 중심으로 principled positioning을 한다.

피해야 할 표현:

> RouteRec comprehensively outperforms all prior approaches.

추천 표현:

> RouteRec outperforms the compared baselines under a shared protocol.

## 우선순위별 수정 계획

### 최우선

1. `Hierarchical Sparse Expert Allocation`, `Training Objective`의 notation을 더 명확히 한다.
2. practical cost discussion을 짧게 추가한다.
3. unseen target filtering과 validation selection rule을 명확히 방어한다.
4. routing profile 해석을 specialization에서 route shift로 낮춘다.
5. MoE routing criterion 중심으로 related work를 보강한다.

### 중간 우선순위

1. appendix에 cue formula/normalization table을 추가한다.
2. 가능하면 per-dataset final hyperparameter를 추가한다.
3. metadata sparsity와 cue separability limitation을 conclusion/appendix에 넣는다.
4. Beauty/Retail Rocket/ML-1M의 mixed pattern을 더 명확히 해석한다.

### 낮은 우선순위

1. 기존 로그가 있으면 latency/FLOP table을 추가한다.
2. per-seed 결과가 이미 있으면 standard deviation/confidence interval을 추가한다.
3. 데이터 스크립트로 쉽게 가능하면 excluded target ratio를 계산한다.

## 섹션별 추천 수정

### Related Work

- `Sequential Recommendation`: fixed computation path 한계로 마무리한다.
- `MoE in Recommendation`: expert decomposition과 routing criterion을 분리해 설명한다.
- `MoE Routing Design`: hidden-state, task/domain, modality/facet routing과 behavior-guided routing을 대비한다.

### Method

Router formulation 앞에 notation paragraph를 넣는다.

추천 삽입:

> For scope `s`, position `t`, group `g`, and within-group expert `c`, the router produces a group weight and an expert weight inside the selected group. We use `c` only as the within-group expert index; the flattened expert index is omitted for clarity.

### Experiments

실험 서두를 claim-driven으로 유지한다.

추천 흐름:

> The first comparison tests overall recommendation quality. The next two analyses test whether the learned routes are behavior-aligned and whether cue semantics matter after training. Capacity control then separates the routing signal from active parameter budget. The final ablations test the main implementation choices.

### Conclusion 또는 Discussion

limitation paragraph를 짧게 추가한다.

추천 문장:

> RouteRec's gains depend on the behavioral evidence available in the sessionized logs. If sessions are very short, metadata is sparse, or cue distributions are not well separated, the headroom for behavior-dependent routing can be smaller. This limitation is visible in the more competitive Retail Rocket and ML-1M results. RouteRec is therefore best viewed as a routing principle for settings where interaction logs expose meaningful behavioral variation, not as a claim that one cue bank is universally optimal.

## 하지 않는 것이 좋은 것

- abstract에 방어 문장을 많이 넣지 않는다. 지금 abstract는 compact해서 좋아졌다.
- perturbation을 causal proof처럼 말하지 않는다. `suggests`, `supports`를 쓴다.
- routing profile을 hard specialization처럼 말하지 않는다.
- 두 번째 backbone 실험이 없으므로 portability를 과하게 주장하지 않는다.
- 리뷰가 제안한 2025/2026 논문은 실제 존재와 관련성을 확인하기 전까지 citation하지 않는다.

## 가장 좋은 no-new-experiment 수정 패키지

시간이 제한적이면 다음 4개를 먼저 하는 것이 좋다.

1. Related work에 hidden-state/token-level/facet MoE routing과 RouteRec의 차이를 추가한다.
2. Method에 symbol definition과 cue reproducibility를 보강한다.
3. Experiments에 evaluation protocol clarification과 route-profile 해석 완화를 넣는다.
4. Appendix/conclusion에 cost discussion과 metadata/cue separability limitation을 넣는다.

이 조합이 리뷰들이 반복해서 찌른 부분을 가장 효율적으로 막으면서, 교수님이 고친 abstract/introduction의 결, 즉 간결하고 조심스럽고 claim-focused한 스타일과도 잘 맞는다.
