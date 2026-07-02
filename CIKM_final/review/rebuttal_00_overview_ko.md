# CIKM 2026 Rebuttal 대비 총평

작성일: 2026-05-26  
대상 원고: `CIKM_final/CIKM.pdf`  
참고 리뷰: CSPaper KDD 2025 기준 리뷰, CSPaper rank 이미지, Stanford Agentic Reviewer CIKM/ICLR 기준 리뷰, old 리뷰 일부

## 1. 한 줄 판단

현재 원고는 아이디어와 실험 스토리는 꽤 강하지만, 실제 CIKM 리뷰에서는 **"가장 가까운 baseline이 충분한가", "효율/통계/민감도까지 검증했는가", "hand-crafted cue가 과한 feature engineering 아닌가"** 쪽으로 borderline 질문이 나올 가능성이 높다.

내 판단으로는 paperreview류 AI 점수는 다소 높게 나온 편이다. 다만 세 리뷰가 공통적으로 weak accept 이상으로 본 이유도 분명하다. 논문이 주장하는 핵심 질문, 즉 **session-aware sequential recommendation에서 MoE routing을 무엇으로 guide할 것인가**가 명확하고, RouteRec이 그 질문에 대해 관측 가능한 behavioral cue라는 답을 일관된 실험으로 밀고 있기 때문이다.

## 2. 일정 기준 작업 가능 시간

첨부된 일정 기준으로 보면:

- Paper Assignment & Bidding: 2026-05-26 ~ 2026-06-02
- Primary Review Period: 2026-06-02 ~ 2026-06-30
- Reviewer Discussion Phase: 2026-06-30 ~ 2026-07-10
- SPC Meta-Review Period: 2026-07-10 ~ 2026-07-20
- Notification: 2026-08-07

즉 지금부터 2026-06-30 전후까지 약 5주가 있고, rebuttal/discussion으로 보이는 기간은 2026-06-30 ~ 2026-07-10 약 10일이다. 새 모델을 많이 붙이는 것보다, **짧은 시간 안에 리뷰어가 납득할 만한 방어 증거를 미리 만들어두는 것**이 더 중요하다.

## 3. 현재 원고의 강점 점수

점수는 5점 만점의 주관적 평가다.

| 항목 | 점수 | 코멘트 |
|---|---:|---|
| 문제 설정의 명확성 | 4.3 | "behavior differs, computation path is fixed"라는 문제 제기가 좋다. CIKM 독자가 이해하기 쉽다. |
| 아이디어 novelty | 3.7 | MoE-SR 자체는 새롭지 않지만, observed session behavior를 routing criterion으로 세운 점은 충분히 주장 가능하다. |
| 방법 설계 완성도 | 4.0 | cue family, macro/mid/micro, hierarchical sparse routing이 한 이야기로 묶인다. |
| 실험 폭 | 3.8 | 6 datasets, 9 baselines, ablation은 풍부하다. 다만 closest baseline과 efficiency가 약하다. |
| 메커니즘 분석 | 4.1 | routing profile, cue perturbation, capacity control은 설득력이 있다. |
| 재현성 | 3.3 | appendix는 있으나 cue formula, final hyperparameter, per-seed/std가 더 필요하다. |
| 실용성/효율성 | 2.7 | sparse routing을 말하지만 latency/FLOPs/memory가 없다. 실제 리뷰에서 찔릴 수 있다. |
| 주장 강도 조절 | 3.5 | 현재 원고는 이전보다 조심스러워졌지만 "best overall Avg. Rank"가 약한 셀을 가릴 수 있다. |

종합: **3.7/5 정도의 weak-accept권 논문**으로 보인다. 단, 리뷰어 매칭이 MoE/SR benchmark 쪽으로 세게 걸리면 baseline과 protocol 질문 때문에 borderline으로 내려갈 수 있다.

## 4. 예상 리뷰 분포

CIKM 실제 리뷰가 3명이라고 가정하면 가장 그럴듯한 분포는 다음 중 하나다.

| 시나리오 | 예상 분포 | 발생 가능성 | 해석 |
|---|---|---:|---|
| 좋은 매칭 | WA / WA / B+ | 30% | 아이디어와 분석을 좋게 보고, FamouSRec/효율성만 질문 |
| 일반 매칭 | WA / B / B 또는 WA / WA / B | 45% | 약점은 있으나 rebuttal로 올릴 수 있는 상태 |
| 빡센 benchmark 매칭 | B / B / WR | 20% | session-KNN, FamouSRec, SIGMA/Mamba, 통계검정 부재를 크게 봄 |
| 나쁜 매칭 | WR / B / B | 5% | "hand-crafted cue engineering + baseline missing"으로 novelty를 낮게 봄 |

여기서 WA는 weak accept, B는 borderline, WR은 weak reject 정도의 감각이다.

## 5. Accept 확률 추정

이 수치는 공식적이거나 calibration된 확률이 아니라, 현재 원고와 AI 리뷰를 읽고 추정한 작업용 posterior다.

| 상태 | Accept 확률 추정 | 이유 |
|---|---:|---|
| 현재 원고 그대로 | 50~60% | 핵심 스토리는 강하지만 closest baseline/효율/통계가 비어 있다. |
| FamouSRec 결과가 적당히 좋게 나오고, 통계/효율만 추가 | 62~72% | 가장 큰 구멍 하나를 막고, 실용성/신뢰성 질문을 방어할 수 있다. |
| FamouSRec가 RouteRec보다 강하거나 비슷함 | 40~52% | novelty는 남지만 "broader cue가 실제로 이득인가"가 약해진다. 반박 전략이 중요해진다. |
| FamouSRec 제외, 대신 session-KNN + latency + CI + tail/sensitivity 보강 | 58~68% | closest baseline 공백은 남지만, "논문이 부실하다"는 인상은 많이 줄어든다. |
| FamouSRec + latency/FLOPs + CI/std + window/top-k sensitivity + tail audit까지 성공 | 68~78% | rebuttal에서 거의 모든 반복 지적에 새 증거로 답할 수 있다. |

내가 보는 최적 목표는 "대박 결과"가 아니라 **borderline reviewer가 accept 쪽으로 이동할 만큼 충분한 방어 자료를 미리 쌓는 것**이다.

## 6. 리뷰들이 공통으로 찌를 지점

### A. FamouSRec 직접 비교

가장 위험하다. 세 최신 리뷰 모두 직접 또는 간접적으로 언급한다. 원고는 FamouSRec를 related work에서 잘 설명하지만 Table 2 baseline에는 없다. 특히 RouteRec의 핵심 주장이 "behavior-derived routing signal"이라서 frequency-derived routing인 FamouSRec는 reviewer가 거의 반드시 묻는다.

현재 사용자가 이미 구현/실험 중이라고 했으므로 이 문서의 추가 실험 계획에서는 제외한다. 다만 rebuttal 우선순위상으로는 여전히 1순위다.

### B. 효율성/latency/FLOPs

논문이 sparse routing을 쓰지만 실제 cost-benefit 표가 없다. CIKM/KDD류 applied reviewer는 이것을 꽤 중요하게 볼 수 있다. capacity-matched parameter control은 좋지만, wall-clock cost와 active FLOPs를 설명하지 못한다.

### C. 통계적 유의성

Table 2는 평균만 있고 std/CI/significance가 없다. LastFM/KuaiRec처럼 차이가 큰 곳은 괜찮지만, ML-1M/Retail Rocket/Foursquare 일부 metric은 차이가 작다. "3 seeds average"만으로는 약하다.

### D. baseline 폭

AI 리뷰가 제안한 방향은 크게 세 종류다.

- closest routing baseline: FamouSRec
- simple/session-aware non-neural baseline: SKNN, VSKNN, STAN 등
- recent backbone: SIGMA/Mamba류, 혹은 BERT4Rec/GRU/SR-GNN 계열

가장 효율적인 것은 session-KNN 계열 하나를 빠르게 추가하는 것이다. Mamba/SIGMA는 구현 비용 대비 rebuttal 효율이 낮을 수 있다.

### E. hand-crafted cue vs learned cue

RouteRec은 deterministic cue라서 interpretable하다는 장점이 있지만, reviewer는 "작은 learned behavior encoder를 붙이면 되지 않나?"라고 물을 수 있다. Hidden MoE는 hidden-state routing control이지만, learned cue encoder control은 아니다.

### F. metadata/noise/portability

Focus cue는 category/artist/genre에 의존하고, Tempo는 timestamp quality에 의존한다. Figure 7 cue-family ablation은 좋지만, noisy metadata나 sessionization threshold에는 답하지 않는다.

### G. popularity bias와 long-tail

Popularity family가 explicit하게 들어간다. 추천 시스템 리뷰어는 "head item만 더 잘 맞히는 것 아닌가"를 물을 수 있다. tail bucket별 HR/NDCG, coverage, average popularity of recommendation 정도가 있으면 방어력이 크게 오른다.

## 7. AI rank 이미지 해석

CSPaper rank 이미지는 KDD 2025 research track 기준으로 top 9.13%, score +0.5047, 7,342개 중 6,671개보다 높다고 나온다. 이건 너무 낙관적으로 보는 게 맞다.

왜 과대평가될 수 있나:

- AI reviewer는 논문 내부 논리와 figure completeness를 크게 보상한다.
- 실제 reviewer는 "내가 아는 baseline이 빠졌다"를 훨씬 크게 본다.
- AI는 result table의 작은 margin, dataset preprocessing sensitivity, reproducibility detail을 실제 사람보다 덜 집요하게 검증한다.
- venue calibration도 KDD/CIKM/ICLR별로 실제 committee 분위기와 다를 수 있다.

그래도 의미 있는 신호는 있다. 적어도 논문이 **desk reject나 명백한 weak reject급으로 보이지는 않는다**. 핵심은 accept 확률을 10~15%p 올릴 수 있는 방어 자료를 지금 만드는 것이다.

## 8. Rebuttal 목표

Rebuttal에서 할 일은 논문 전체를 새로 팔아넣는 게 아니라, 리뷰어의 의심을 다음 세 문장으로 바꾸는 것이다.

1. "Closest baseline을 확인했거나, 적어도 그 차이를 공정하게 설명했다."
2. "Gains are not just parameter/capacity/protocol artifacts."
3. "The cue design is robust enough and practical enough, even if not universally optimal."

따라서 다음 문서의 실험 계획도 이 세 목표에 맞춰 우선순위를 매긴다.

