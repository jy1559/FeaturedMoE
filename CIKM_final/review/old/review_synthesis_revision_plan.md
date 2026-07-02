# Review Synthesis and Revision Plan

This note synthesizes the three AI-assisted reviews in `CIKM_final/review/` and translates them into revision actions that do not require new model training. The goal is to align the rest of the paper with the professor's revised abstract/introduction style: clearer main claim, lower rhetorical temperature, stronger reviewer-facing explanations, and fewer unsupported implications.

## Overall Read

All three reviews are broadly positive. They understand the paper's core contribution as:

> RouteRec uses observed session behavior as the routing signal for MoE expert allocation in session-aware sequential recommendation.

The reviews consistently like the main story: deterministic cue families, macro/mid/micro scopes, hierarchical sparse routing, routing-profile analysis, cue perturbation, and capacity control. The likely acceptance risk is not that the idea is unclear. The risk is that reviewers may question whether the current evidence fully rules out simpler explanations or practical limitations.

Since new experiments are hard, the best revision strategy is to make the paper more reviewer-proof by tightening notation, clarifying evaluation choices, acknowledging limitations, and reframing borderline results.

## Main Weaknesses Across Reviews

### 1. Missing or Under-Discussed MoE/SR Related Work

Repeated concern:

- The paper compares with FAME but may miss recent MoE-based sequential recommendation papers.
- Reviewers may ask whether RouteRec is better than other MoE routing strategies, not only better than standard SR baselines.
- Some names suggested by the reviews may be hallucinated or venue-unstable, so they should be verified before citation.

Revision without new experiments:

- Expand `MoE in Recommendation` and `MoE Routing Design`.
- Do not claim that RouteRec is the first MoE for SR. Claim that RouteRec differs in the routing criterion.
- Add a contrast sentence for each related family:
  - hidden-state or token-level routing: learns routes from representations optimized for next-item prediction;
  - modality/facet/task routing: uses structured labels or side signals;
  - RouteRec: uses deterministic, inference-available session behavior as the explicit routing signal.
- If recent MoE-SR works are verified, cite them as related work and explain why they are not direct baselines if reimplementation is infeasible.

Suggested tone:

> Recent MoE recommenders show that expert decomposition can improve sequential modeling, but they typically route using learned hidden states, modalities, or model-specific facets. RouteRec studies a complementary routing criterion: observed behavior computed from sessionized logs before the target is observed.

### 2. Computational Cost and Practicality

Repeated concern:

- No latency, throughput, memory, or FLOP analysis.
- Multi-scope routing may look expensive.
- Capacity control addresses parameter count, not wall-clock cost.

Revision without new training:

- Add a short appendix subsection, possibly `Computational Cost Discussion`.
- Report what is already known from the architecture:
  - cue computation is deterministic and can be precomputed or computed from prefix statistics;
  - macro/mid cues are sequence-wise, not position-wise;
  - micro is local with fixed window `w=5`;
  - only top-k experts are active;
  - active non-item parameter budget is already matched in capacity control.
- If logs contain runtime, add a small descriptive table. If not, give an analytical cost discussion rather than pretending to have measured latency.

Suggested wording:

> Capacity matching controls the number of active non-item parameters, but it does not fully characterize wall-clock efficiency. RouteRec adds deterministic cue extraction and router scoring. Macro and mid cues are computed once per example and broadcast across positions, while micro cues use a fixed local window. We leave full deployment-oriented latency optimization to future work.

This is not as strong as a measured latency table, but it prevents the reviewer from thinking the paper ignored the issue.

### 3. Evaluation Protocol and Possible Metric Inflation

Repeated concern:

- Held-out targets unseen in training are excluded.
- Candidate set is restricted to train-observed items.
- Model selection uses the mean of nine validation metrics.
- No confidence intervals or significance tests.

Revision without new training:

- Clarify that the unseen-target exclusion is applied equally to all methods and is standard because item embeddings for unseen targets are not trained.
- If possible, compute and report the fraction of excluded targets per dataset. This is data bookkeeping, not a new experiment.
- Add a sentence explaining why mean validation metric was used:
  - avoids tuning to only one metric;
  - primary metrics are still HR@10/NDCG@10/MRR@10;
  - same selection rule for all methods.
- If per-seed results already exist, add standard deviations. If not, avoid overclaiming small differences.

Suggested wording:

> This filtering affects only evaluation examples whose target item is absent from the training split and is applied identically to every method. We use it because such items have no trained item embeddings under the shared protocol. We report the filtered-target ratio in Appendix X to contextualize absolute scores.

For model selection:

> We select by the mean of the nine validation metrics to avoid optimizing the search toward a single reported number. The same rule is used for all methods.

### 4. Routing Profile Concentration Looks Modest

Repeated concern:

- Matched family route share is around 32-35%, compared with a 25% uniform baseline.
- Since group top-k is 3 out of 4, reviewers may think this is not very specialized.
- The claim "specialized expert usage" may sound too strong.

Revision without new experiments:

- Avoid saying the profiles show hard specialization.
- Say they show a consistent directional shift in route mass.
- Explicitly explain why one-hot concentration is not expected:
  - top-3 group selection intentionally allows mixed behavior;
  - each slice is defined by one extreme cue, but sessions still contain other behavioral signals;
  - the claim is behavior-aware allocation, not exclusive family assignment.

Current paper already says some of this. Strengthen it by changing "supports the routing criterion directly" to a slightly more careful version.

Suggested wording:

> Because RouteRec uses top-3 group selection, the expected behavior is not one-hot assignment to a single family. The relevant signal is whether the matched family consistently receives the largest share under behaviorally selected slices. The observed 7.0-10.1 point increase over the uniform baseline indicates a stable route shift rather than exclusive specialization.

This handles the reviewer's top-1 question without running a top-1 ablation.

### 5. Hand-Crafted Cue Bank and Metadata Dependence

Repeated concern:

- Focus cues depend on item-group labels.
- Cue engineering may look rigid or domain-specific.
- What happens when timestamps/categories are missing or noisy?

Revision without new experiments:

- Emphasize that the cue bank is intentionally compact and uses common interaction-log fields.
- Be transparent about missing signals: zero-fill grouping-dependent cues.
- Add a limitation paragraph saying RouteRec needs observable behavioral variation; if logs lack timestamps/groups, corresponding families weaken.
- Mention possible extension via learned item clusters or domain-specific cues, but keep it as future work.

Suggested wording:

> RouteRec does not require all cue families to be equally informative in every dataset. When item grouping labels are unavailable, grouping-dependent Focus cues are zero-filled and the router can rely on Tempo, Memory, and Popularity cues. This design favors portability over exhaustive feature engineering, but it also means that domains with sparse metadata may provide less routing evidence.

### 6. Notation and Reproducibility

Repeated concern:

- Router notation can confuse group index `g`, within-group index `c`, expert index `e`.
- Route consistency and z-loss should be defined once and cleanly.
- Cue formulas and normalization are still too summarized.
- Per-dataset final hyperparameters are not fully listed.

Current status:

- The present `CIKM.tex` already looks cleaner than the review comments imply: `\pi_{t,g,c}^{(s)} = p_{t,g}^{(s)} r_{t,g,c}^{(s)}` is now consistent, route consistency appears once, and z-loss is readable.
- Still, this is high-value to polish because notation complaints can make a good paper feel less trustworthy.

Revision without new experiments:

- Add one compact symbol table or paragraph before the router equations:
  - `s`: routing scope;
  - `t`: position;
  - `g`: cue-family/expert group;
  - `c`: expert index inside group;
  - `e`: optional flattened expert index, avoided in equations.
- Avoid switching between `e` and `c`.
- Add a cue formula table in appendix if space allows. Even a "representative formulas and normalization" table would help.
- Add exact final RouteRec hyperparameters per dataset if available from logs/configs.

Suggested wording:

> We use `c` to index experts within group `g`; the flattened expert index is not used in the router equations.

### 7. Marginal or Mixed Results

Repeated concern:

- Retail Rocket and ML-1M are competitive or not uniformly won.
- Beauty HR improves more than ranking metrics.
- Reviewers may suspect average rank hides weak cells.

Revision without new experiments:

- Keep the current honest interpretation; it is already moving in the right direction.
- Add one more sentence that explicitly says RouteRec is not expected to dominate when behavioral variation is weak.
- For Beauty, interpret HR vs ranking carefully:
  - sparse e-commerce may benefit by getting more targets into top-10;
  - finer ordering within top-10 remains harder.

Suggested wording:

> The Beauty result suggests that behavior-guided routing improves candidate inclusion more than fine-grained within-list ordering in sparse e-commerce sessions. This is consistent with the larger HR gain and smaller NDCG/MRR gains.

This turns a possible weakness into a measured interpretation.

### 8. Baseline Breadth and Simple Heuristics

Repeated concern:

- Missing session-KNN, graph heuristics, RepeatNet/SR-GNN comparisons.
- Missing very recent state-space or MoE baselines.

Revision without new experiments:

- Do not overclaim "strongest possible baseline suite."
- Say "nine representative baselines" or "nine strong baselines spanning conventional, representation-enhanced, side-information, and MoE models."
- Add related work discussion of omitted families.
- In limitations, say future work should compare broader graph/nearest-neighbor probes and additional backbones.

Avoid:

> RouteRec comprehensively outperforms all prior approaches.

Prefer:

> RouteRec outperforms the compared baselines under a shared protocol.

## Recommended Paper-Level Edits

### Highest Priority

1. Tighten notation in `Hierarchical Sparse Expert Allocation` and `Training Objective`.
2. Add a short practical-cost discussion.
3. Add an evaluation-protocol clarification for unseen targets and validation selection.
4. Reframe routing-profile language from "specialization" to "consistent behavior-aligned route shift."
5. Expand related work around MoE routing criteria, after verifying any new citations.

These are likely to improve reviewer confidence without new experiments.

### Medium Priority

1. Add a cue formula/normalization table in the appendix.
2. Add final per-dataset hyperparameter settings if already available.
3. Add a limitations paragraph about metadata sparsity and dataset-dependent headroom.
4. Add a short discussion of Beauty/Retail Rocket/ML-1M mixed patterns.

### Lower Priority

1. Add full latency/FLOP tables only if existing logs make it easy.
2. Add confidence intervals only if per-seed test outputs are already accessible.
3. Add target-filtered ratios if data scripts make it easy. This is not training, so it may still be feasible.

## Suggested Structural Changes

### Related Work

Current subsections are good, but they can be made more defensive:

- `Sequential Recommendation`: end with fixed computation path limitation.
- `MoE in Recommendation`: distinguish expert decomposition from routing criterion.
- `MoE Routing Design`: explicitly compare hidden-state, task/domain, modality/facet, and behavior-guided routing.

### Method

Add a small notation paragraph before router formulation.

Potential insert:

> For scope `s`, position `t`, group `g`, and within-group expert `c`, the router produces a group weight and an expert weight inside the selected group. We use `c` only as the within-group expert index; the flattened expert index is omitted for clarity.

### Experiments

At the start of experiments, make the sequence even more reviewer-facing:

> The first comparison tests overall recommendation quality. The next two analyses test whether the learned routes are behavior-aligned and whether cue semantics matter after training. Capacity control then separates the routing signal from active parameter budget. The final ablations test the main implementation choices.

This follows the professor's style: simple, claim-driven, no RQ clutter.

### Discussion or Conclusion

Add one compact limitation paragraph:

> RouteRec's gains depend on the behavioral evidence available in the sessionized logs. If sessions are very short, metadata is sparse, or cue distributions are not well separated, the headroom for behavior-dependent routing can be smaller. This limitation is visible in the more competitive Retail Rocket and ML-1M results. RouteRec is therefore best viewed as a routing principle for settings where interaction logs expose meaningful behavioral variation, not as a claim that one cue bank is universally optimal.

## What Not to Do

- Do not add defensive over-explanation to the abstract. The revised abstract is already stronger because it is compact.
- Do not claim causal proof from perturbation; use "suggests" or "supports."
- Do not describe route profiles as hard specialization.
- Do not overpromise portability to all backbones unless a second-backbone result exists.
- Do not cite review-suggested 2025/2026 papers without verifying that they exist and are relevant.

## Best No-New-Experiment Revision Package

If time is limited, I would make these edits first:

1. Related work: add 1-2 paragraphs positioning RouteRec against hidden-state/token-level/facet MoE routing.
2. Method: clean symbol definitions and cue formula reproducibility.
3. Experiments: add evaluation-protocol clarification and soften route-profile interpretation.
4. Appendix/conclusion: add cost discussion and limitations on metadata/cue separability.

This package directly addresses the most repeated reviewer concerns while preserving the professor's preferred writing style: concise, claim-focused, and careful about what the current evidence actually shows.
