# RouteRec Writing Core

This document is a writing guardrail for revising `CIKM_final/CIKM.tex`.
Its job is to keep LLM-assisted edits aligned with the paper's actual thesis,
field conventions in recommender systems / sequential recommendation, and clear
academic prose.

Read this document in full before touching any section of the paper.

---

## 1. Core Intent of This Paper

RouteRec is not mainly a paper about adding more parameters, adding generic
features, or improving SASRec with a larger block. The paper's center is a
routing-design question:

> Once MoE-based conditional computation is available in session-aware
> sequential recommendation, what information should determine the computation
> path for an active session?

The answer is behavior-guided routing from sessionized interaction history.
RouteRec constructs lightweight behavioral cues from observed interaction
patterns and uses them through a **dedicated routing control path, separate
from the sequential backbone**, to allocate sparse experts across macro, mid,
and micro routing scopes.

Keep the paper anchored to this chain:

1. Sequential recommendation models learn different hidden states for different
   histories.
2. Those hidden states are still processed by **shared** parameterized blocks.
3. MoE makes different computation paths possible.
4. The missing design question is **what should guide expert allocation**.
5. Sessionized interaction histories contain behavioral evidence beyond item IDs.
6. RouteRec turns that evidence into compact, deterministic **behavioral cues**.
7. Experiments test not only performance, but whether cues, routing structure,
   temporal scopes, and cue-route alignment explain the gain.

Do not rewrite the paper into a generic "we propose a better model" story.
The strongest framing is: **we identify and answer a routing-design question.**

---

## 2. The Four Arguments That Must Not Be Lost

These are the paper's load-bearing claims. LLM edits must preserve their
structure, evidence chain, and scope. Do not weaken, merge, or accidentally
drop any of them.

### Argument 1: The routing-design question is new and necessary

Prior work on session-aware sequential recommendation improved representation
learning. MoE then introduced the possibility of conditional computation. But
no one asked: given that choice, what should drive the routing? RouteRec names
this gap explicitly and builds the paper around answering it.

**What would lose it:** Framing the intro as "we improve sequential
recommendation by adding MoE" without explaining why hidden-state routing is
insufficient and why behavioral cues are the right answer.

### Argument 2: Behavioral cues provide a direct routing signal, not just better representations

RouteRec's routing path is separated from the sequential backbone. Cues are
deterministic summaries—not learned representations—derived from observed
interaction patterns. This is why the capacity control comparison matters:
parameter count is held fixed to isolate the routing signal.

**What would lose it:** Describing cues as "additional features fed into the
backbone" or implying cues are fused into item embeddings rather than routed
through a separate control path.

### Argument 3: Cue perturbation confirms cue dependence at inference

The cue perturbation analysis (zero, shuffle, global permute, role swap) tests
whether behavioral cues actually drive routing at inference. All four corruptions
degrade performance. On KuaiRec, the drops are substantial; on Foursquare, they
are smaller—consistent with the pattern that routing helps most where sessions
differ most in observed behavior.

**What would lose it:** Treating this section as a routine sensitivity test
rather than a direct test of whether cues matter to inference. The four
corruption strategies are specifically designed to disrupt different aspects of
the cue signal while keeping routing alive; this design should not be collapsed
into "ablation study."

### Argument 4: The multi-scope hierarchy and hierarchical sparse router each contribute

The ablations in Appendix B show that each temporal scope (macro/mid/micro)
and the hierarchical sparse organization (vs. flat alternatives) contribute
independently. Removing the macro scope drops cross-session context even when
within-session routing is intact. Replacing hierarchical sparse with dense or
flat alternatives degrades performance—the group-then-expert selection is not
decorative.

**What would lose it:** Treating the multi-scope design or the hierarchical
router as "architecture details" when they are tested components with a
specific rationale in the argument.

---

## 3. Non-Negotiable Terminology

Use these terms consistently unless the author deliberately changes the
paper-wide terminology. Introduce a synonym only if you introduce it with "we
also call this X" and maintain it for the rest of the paper.

| Preferred term | Use for | Avoid |
|---|---|---|
| `RouteRec` | The proposed method | FMoE, FeaturedMoE, router model, our MoE, the proposed model |
| `behavioral cues` | Deterministic summaries used for routing | "features" alone (too generic), "routing inputs" when referring to what the router reads, "behavioral signals" as a casual synonym without definition |
| `sessionized interaction history` | The user's sessions plus active session | "raw logs" (unless discussing data preprocessing), "full history" without session structure |
| `active session` | The current session being predicted within | "current sequence" when session structure matters |
| `past sessions` | Earlier sessions of the same user | "historical sessions" if it conflicts with "historical items" |
| `next-item prediction` | The task | next-session prediction, rating prediction, click prediction, top-N recommendation (unless scoped) |
| `expert allocation` | Which experts are selected and with what weights | "attention" (routing ≠ attention), "selection" alone |
| `computation path` | The chosen sparse expert transformation path | "representation", "preference vector", "expert output" alone |
| `routing control path` / `auxiliary routing path` | Cue-driven route computation separate from backbone | Anything implying cues are fused into item representations |
| `sequential backbone` | SASRec self-attention backbone | "encoder" alone when comparing with the router |
| `macro`, `mid`, `micro` scopes | Cross-session, active-session, recent local | global/session/local (unless a paper-wide change is made) |
| `Tempo`, `Focus`, `Memory`, `Popularity` | Four behavioral cue families | `Exposure` (a figure-label artifact; decide once and be consistent) |
| `head-tail preference` / `popularity tendency` | Popularity-related interaction pattern | "fairness", "debiasing" (unless the paper evaluates them) |
| `behavioral routing demand` | Dataset/session conditions where cues help | Do not treat it as a formal metric unless defined |
| `Avg. Rank` | Overall summary statistic across datasets | lowercase "avg. rank" in body text; keep capitalization consistent |
| `routing scope` | One of the three temporal observation windows | "granularity" (ambiguous), "level" (too vague) |
| `cue vector` | The compact scalar summary per scope | "feature vector" (too generic), "routing embedding" (misleading) |

**Critical distinction that must survive every edit:**

- `Behavioral cues` are **deterministic** summaries derived from observed
  history or training-set statistics. They are computed, not learned.
- `Hidden states` are **learned** representations produced by the sequential
  backbone through gradient descent.
- RouteRec's claim: cues provide a direct routing signal **in addition to**
  what hidden states encode. The claim is not that hidden states are useless.

---

## 4. Claim Discipline

Every claim should sit at one of these levels. Do not move a claim to a
stronger level unless the evidence directly supports it.

| Claim level | Safe wording | Risky wording |
|---|---|---|
| Design motivation | "This suggests a routing-design question." | "This proves shared computation is wrong." |
| Main result | "RouteRec achieves the best overall Avg. Rank." | "RouteRec universally outperforms all baselines on all metrics." |
| Dataset pattern | "The gains are largest where cues vary more widely." | "RouteRec always helps long sessions." |
| Perturbation | "Cue corruption degrades performance, indicating cue dependence." | "The cues are the sole cause of improvement." |
| Capacity control | "The gain is not explained by parameter count alone." | "Parameter count has no effect." |
| Routing profiles | "The router learns behavior-aligned specialization." | "The route profile proves causal expert semantics." |
| Ablations | "This supports the design choice." | "This conclusively establishes optimality." |
| Scope ordering | "The coarse-to-fine ordering reduces extra depth without sacrificing coverage." | "This is the only correct ordering." |

Use epistemic verbs with precision:

- `shows` → directly observed results ("Table 2 shows that RouteRec achieves...")
- `supports` → design interpretation backed by an ablation ("This supports the use of hierarchical sparse routing.")
- `suggests` → a motivated interpretation not directly tested ("The gradient of gains suggests cue richness matters.")
- `consistent with` → connecting a pattern to motivation without claiming exclusive causality ("This pattern is consistent with the routing motivation.")
- `indicates` → an experimental result interpreted causally but with acknowledged limits ("The drop indicates cue dependence at inference.")
- Avoid `proves` in empirical sections.

---

## 5. Narrative Structure by Section

### Abstract

The abstract should miniaturize the entire paper in this order:

1. **Setting**: Sequential recommendation + session-aware variant.
2. **Gap**: Hidden states are still processed by shared blocks; behavioral
   differences reach computation only through representation.
3. **Design question**: What should guide expert allocation when MoE is available?
4. **Answer**: Behavior-guided routing from sessionized interaction history.
5. **Method sketch**: Behavioral cues → dedicated routing path → coarse-to-fine
   multi-scope routing → hierarchical sparse expert allocation.
6. **Key results**: Avg. Rank numbers, number of datasets and baselines.

The abstract should not read as a list of contributions. It should read as a
compressed argument. If a sentence could be deleted without losing the chain,
delete it.

### Introduction

Use a funnel from broad to specific:

1. Sequential recommendation predicts the next item from ordered interactions.
2. Session-aware settings give both active-session and past-session evidence.
3. Prior work improved representation learning.
4. Those representations are still transformed by **shared** parameterized blocks.
5. MoE enables conditional computation → different paths for different inputs.
6. Therefore, **expert allocation** becomes the key design question.
7. Sessionized histories contain behavioral evidence suitable for routing.
8. RouteRec operationalizes this evidence as behavioral cues via a separate path.
9. Experiments validate performance **and mechanism** (perturbation, capacity
   control, routing profiles).

Do not begin with "MoE is successful in NLP" as the lead sentence unless the
paragraph immediately returns to sequential recommendation. The paper is RecSys
first.

The intro should end with a contributions list that mirrors the funnel:
- Frame expert allocation as a routing-design question.
- Introduce behavior-guided routing via a dedicated auxiliary path.
- Propose RouteRec with multi-scope cue extraction and hierarchical sparse routing.
- Demonstrate performance **and** behavioral alignment through interpretive experiments.

### Related Work

Organize by role in the argument, not by chronology or volume:

1. **Sequential / session-aware recommendation**: establishes that there is
   behavioral structure to capture—and that existing models represent it but
   share computation.
2. **Side-information for sequential recommendation**: attributes and timestamps
   enrich representation; this is what RouteRec is *not* primarily doing.
3. **MoE in recommendation**: expert allocation works when there is a meaningful
   criterion; prior criteria are task, domain, or modality.
4. **MoE routing design**: how routing inputs affect expert specialization;
   RouteRec lacks explicit task/domain labels and uses behavioral cues instead.

When citing field anchors, match the terminology the paper uses:

- SASRec: "action history", "self-attention for next-item prediction".
- BERT4Rec: "user behavior sequence", "Cloze objective", "bidirectional modeling".
- NARM/STAMP/SR-GNN: "session intent", "current session", "sequential behavior".
- TiSASRec: "time intervals", "timestamp-aware".
- DIF-SR/FDSA: "item attributes incorporated into sequence representations".
- MoE routing work: "conditionally activates a sparse subset of experts".

Do not cite a paper as evidence that the field has "recognized the importance"
of something unless the paper actually does that explicitly.

### Method

For each component, in order:

1. State the **design problem** the component solves.
2. State the **RouteRec design choice**.
3. Give the **operational definition** in plain language.
4. Introduce **equations** to formalize.

Example structure for Section 3.2 (Behavioral Cue Construction):
- Problem: hidden-state routing may not expose the behavioral signal cleanly.
- Choice: compute behavioral cues as deterministic summaries from interaction history.
- Operation: organize into four families across three scopes.
- Equation: cue vector aggregation function.

The method should be self-contained: a reader who skips the intro should still
understand what each component does and why from the method section alone.

### Experiments

The experiments section should read as a **question-and-answer evidence chain**,
not a results dump:

1. **Overall performance** (§4.2): Does RouteRec rank best overall?
   → Answer: yes, Avg. Rank 1.63 vs. next-best 3.87.
2. **Cue perturbation** (§4.3): Do behavioral cues actually drive inference?
   → Answer: all four corruptions degrade; KuaiRec drops are substantial.
3. **Capacity control** (§4.4): Is the gain just extra parameters?
   → Answer: RouteRec outperforms SASRec-wide (same parameter budget).
4. **Routing profiles** (§4.5): Does the learned routing align with cues?
   → Answer: matched family consistently exceeds 25% uniform baseline.
5. **Appendix ablations**: Which routing inputs, scopes, organizations, losses matter?

Every subsection should begin with the question it answers. Every subsection
should end with a one-sentence takeaway that connects the result to the paper's
thesis, not just to the numbers.

Do not report every number as if it has equal narrative weight. Lead with the
comparison that answers the local question.

### Conclusion

Do not introduce new results or new terms. Conclude by restating the
routing-design question, the behavioral-cue answer, the experimental validation,
and a forward-looking sentence on what follows from this work.

---

## 6. Prose Patterns and Sentence-Level Rules

### Sentence structure

Put the main actor early. Keep one claim per sentence.

| Bad | Better |
|---|---|
| "The utilization of behavioral-feature-enhanced routing facilitates improved specialization capability under heterogeneous user behavior regimes." | "Behavioral cues give the router direct evidence about interaction patterns, so sessions with different behavior can activate different expert paths." |
| "RouteRec exploits multi-granular user behavioral semantics for personalized expert dispatching." | "RouteRec computes behavioral cues at macro, mid, and micro scopes and uses them to allocate sparse experts." |
| "It is observed that the model achieves significant gains on KuaiRec." | "RouteRec achieves the largest gains on KuaiRec, where sessions are longer and cues vary more widely." |
| "Leveraging rich contextual signals from interaction histories..." | "Using timestamps, grouping labels, and item identities from interaction histories..." |

### Voice

- **Active voice** for method actions: "The router reads the cue vector.",
  "RouteRec computes three scope-specific cue vectors."
- **Passive voice** when the actor is unimportant or implicit: "Targets absent
  from training are excluded from ranking.", "Interactions are sorted
  chronologically."
- Do not use passive voice to hide weak causal claims: "It has been suggested
  that behavioral cues matter" is weaker than "Cue perturbation results suggest
  cue dependence."

### Logical connectors

Use connectors that carry the actual logical relationship:

- `However` → genuine contrast (not just a topic shift)
- `Therefore` → design consequence derived from the preceding argument
- `Because` → a stated cause (not a correlation)
- `To test this, we` → experiment motivated by the preceding claim
- `This pattern is consistent with` → motivated interpretation without exclusive causality
- `Together` → combining multiple independent pieces of evidence
- `In contrast` → a true comparison (not a synonym for "however")
- `Although X, Y` → acknowledge a counterpoint before asserting Y

Avoid: "Additionally", "Furthermore", "Moreover" as paragraph openers—they
signal you are adding another point without a logical connection.

### Precision requirements

Replace vague intensifiers with specific content:

- "significantly improves" → "improves HR@10 from X to Y" or "reduces Avg. Rank from X to Y"
- "greatly enhances" → specify what was enhanced and by how much
- "leverages rich information" → specify which information (timestamps, category labels, repeat counts)
- "robust performance" → "consistent across six datasets" or "stable under cue corruption"
- "novel" → describe what is new instead of asserting novelty
- "state-of-the-art" → specify which models, which benchmarks, which metrics

### Noun stacks

Keep noun stacks to at most three words. Break longer stacks:

- "expert routing allocation distribution" → "routing distribution over experts"
- "behavioral feature-based multi-scope routing signal" → "behavioral cues computed across three scopes"
- "hierarchical group-level expert activation" → "group-level expert selection within a hierarchical router"

### Pronoun discipline

Ensure every pronoun (it, they, this, these, those) has a single unambiguous
referent in the same or immediately preceding sentence. When in doubt, repeat
the noun.

Bad: "RouteRec uses cue vectors. It feeds them into the router to produce it."
Better: "RouteRec feeds cue vectors into the router to produce a routing distribution."

### Paragraph structure

Each paragraph should have exactly one job. A paragraph that has two jobs
should be two paragraphs.

Standard paragraph shape:
1. **Topic sentence** → the paragraph's claim (not "In this section...").
2. **Mechanism or contrast** → why or how.
3. **Evidence or example** → concrete support.
4. **Consequence** → what this means for the paper's argument.

---

## 7. Quantitative Claim Handling

### Reporting results in prose

When citing table numbers in prose:

- Lead with the interpretation, not the table reference.
  - Bad: "As shown in Table 2, our method achieves 0.3857 HR@10 on KuaiRec."
  - Better: "RouteRec achieves the best overall Avg. Rank (1.63 vs. 3.87 for
    the next-best baseline, Table 2), with the largest margins on KuaiRec
    and LastFM."

- Include the comparison baseline when citing a number.
  - Bad: "HR@10 is 0.3857 on KuaiRec."
  - Better: "HR@10 on KuaiRec is 0.3857, compared with 0.3811 for the
    next-best FEARec."

### Relative gains

When reporting relative gains or drops:

- State the denominator explicitly ("relative to the intact model", "compared
  with the next-best baseline").
- Use brackets consistently: [+3.6%] or [−7.0%] (match whatever notation the
  paper establishes).
- Do not round a 6.8% gain to "about 7%" and a 6.2% gap to "about 6%" in the
  same sentence.

### Placeholder discipline

- Do not fill `\PLACEHOLDER{...}` values from intuition or estimation.
- Do not round placeholder neighbors.
- If a number is missing from the experiment output, mark it visibly. Do not
  silently invent it.

---

## 8. RecSys / SeqRec Field Conventions

### Task precision

Do not conflate these task variants, even when informal:

| Term | Meaning |
|---|---|
| Sequential recommendation | Modeling ordered user histories to predict next item |
| Session-based recommendation | Modeling within a single session; often anonymous |
| Session-aware sequential recommendation | Using past sessions + active session for next-item prediction; this paper's setting |
| Next-basket prediction | Predicting a set of items; not this paper's task |
| Next-session prediction | Predicting the next session; not this paper's task |

### Evaluation conventions

- State metric format consistently: `HR@10`, `NDCG@10`, `MRR@10`.
- Lower `Avg. Rank` is better; say so when first introducing it.
- Candidate-set restrictions (training-set items only) should be stated once
  in the experimental setup and not repeated unless the argument depends on it.
- "Best validation performance" should refer to the specific validation metrics
  used in model selection.

### Baseline conventions

- Group baselines by structural role, not alphabetically:
  - Conventional sequential baselines (GRU4Rec, SASRec, TiSASRec)
  - Representation-enhanced baselines (DuoRec, FEARec, BSARec)
  - Side-info and MoE baselines (DIF-SR, FDSA, FAME) — most structurally similar
    to RouteRec; comparison here is most informative.
- Use fair-comparison language: "All methods use the same processed data,
  optimizer family, and model-selection rule."
- Do not call older anchors (GRU4Rec, NARM) "strong baselines" without
  qualification; they are included for breadth and continuity, not to show
  RouteRec is the best ever published.
- "Strong baseline" is safer than "state-of-the-art baseline" for any model
  not verified as current SOTA at submission time.

### Reader assumptions

Assume readers understand:
- What a sequential recommendation task is.
- What self-attention and transformer blocks do.
- What HR@k, NDCG@k, and MRR@k measure.
- What MoE and sparse routing mean at a high level.

Do not define these from scratch. Do define:
- Behavioral cues and the four cue families (paper-specific).
- The three routing scopes and their observation windows (paper-specific).
- Hierarchical sparse expert allocation (slightly non-standard; worth one sentence).
- The auxiliary routing path separate from the sequential backbone (paper-specific).

---

## 9. Figure and Table Writing

### Table captions

A table caption should state what the table shows and what the reader should
check (not just restate the table title):

Good: "Recommendation performance of 10 methods. Each method reports the run
with the best validation performance under the shared selection rule. Lower
Avg. Rank is better."

Bad: "Performance comparison of baseline methods and our proposed model."

### Figure captions

Three parts:
1. **Object**: what is plotted (e.g., "Bars show MRR@20 on KuaiRec...").
2. **Condition**: which dataset, which variant, which metric.
3. **Reading key**: what colors, dashed lines, markers mean.

Add a short interpretive sentence at the end of bold-figure captions when the
reader might miss the key pattern (e.g., "Diamonds mark dataset medians.").

### Discussing a table or figure in text

Begin with the answer to the subsection question. Then cite the key comparison.
Then interpret cautiously.

Good:
> RouteRec achieves the best overall Avg. Rank of 1.63, compared with 3.87 for
> the next-best baseline (Table 2). The gains are largest on KuaiRec and LastFM,
> where sessions are longer and behavioral cues vary more widely (Figure 2).

Bad:
> Table 2 lists all results. As shown, our model performs better in most cases.

### Bold and underline conventions in tables

If the paper uses bold for best and underline for second-best, do not deviate
within a single table. Do not bold a number that is not the best in its column.

---

## 10. Common LLM Failure Modes

These are patterns where LLM edits silently damage the paper's argument.
Check explicitly for all of them before accepting any revised paragraph.

### 1. Terminology drift

An LLM may rotate synonyms for variety: "behavioral cues", "routing signals",
"interaction features", "behavioral inputs" used interchangeably. This breaks
precision. Fix: enforce the terminology table in §3. When in doubt, prefer
"behavioral cues."

### 2. Representation-computation conflation

An LLM may describe RouteRec as "learning better representations using
behavioral features." This collapses the paper's central distinction.
Fix: after every method description, check whether it says the cues affect
representation or computation path. It should say computation path.

### 3. Scope and authority creep

An LLM may strengthen "consistent with" to "shows" or "this suggests" to
"this proves." This inflates claims beyond what the experiments support.
Fix: read every verb of epistemic reporting and match it to §4.

### 4. Generic MoE framing takeover

An LLM may reframe RouteRec as a generic MoE efficiency / scaling paper.
("By activating only a subset of experts, RouteRec reduces computation while
improving performance.") This loses the routing-design angle.
Fix: every paragraph that mentions MoE should tie it to behavioral cues and
session-aware recommendation within two sentences.

### 5. Dataset narrative homogenization

An LLM may report all six datasets with the same tone ("RouteRec achieves best
performance on all datasets"). The paper intentionally explains why gains are
smaller on Foursquare, Beauty, and ML-1M (weaker behavioral routing demand).
Fix: maintain the gradient of gains and the explanation of why it exists.

### 6. Ablation homogenization

An LLM may describe ablations as "we try different settings" rather than as
tests of specific hypotheses. Each ablation answers a specific question.
Fix: re-read the ablation structure in §5 of this guide and make sure each
ablation subsection retains its question.

### 7. Contribution inflation

An LLM may add new contributions or reframe the contribution list to include
"efficiency", "interpretability", "personalization", or "scalability" unless
the paper evaluates these.
Fix: compare any edited contribution list against the three actual contributions
in §1 of this guide.

### 8. Passive-voice hiding

An LLM may rewrite active arguments into passive constructions that obscure
causality: "The gain is seen in RouteRec" instead of "RouteRec achieves a gain."
Fix: check subject of every sentence in method and experiment sections.

### 9. Forward-reference without payoff

An LLM may add "as we will show in experiments" or "as discussed later" without
ensuring the referenced content actually exists and supports the claim.
Fix: every forward reference must point to a specific section, table, or figure.

### 10. Near-synonym synonym

An LLM may replace "routing scope" with "resolution level", "temporal window",
or "observation granularity" for variety. These are not synonyms.
Fix: use the exact term from §3 unless a deliberate paper-wide change is made.

---

## 11. LLM Editing Protocol

Before changing any paragraph, answer these checks:

1. What is this paragraph's **role**: motivation, gap, method, evidence, or interpretation?
2. Which **core term** does it depend on: behavioral cues, routing scope, expert allocation, computation path, or sessionized history?
3. Does the edit preserve the **representation-vs-computation distinction**?
4. Does the edit keep the **claim strength** matched to the evidence (§4)?
5. Does it introduce a **synonym** that will later confuse readers?
6. Does it make the paper sound like **generic MoE/NLP work** instead of RecSys?
7. Does it preserve the intended **dataset narrative** (larger gains where cues vary more)?

When revising:

- Prefer **local clarity** over stylistic novelty.
- Preserve established terms unless there is a paper-wide terminology update.
- If a sentence is awkward, simplify it before adding new concepts.
- If a paragraph feels repetitive, merge duplicate logic but keep the evidence chain.
- If a claim sounds **stronger** after editing, check whether a figure/table/ablation
  directly supports the stronger version.
- If a claim sounds **weaker** after editing, check whether the original evidence
  supports restoring the stronger form.

Never:

- Invent new motivations not supported by the draft.
- Rename cue families, scopes, or losses casually.
- Replace "behavioral cues" with a rotating set of synonyms.
- Add fairness, debiasing, personalization, interpretability, or efficiency
  claims unless the paper evaluates them.
- Claim statistical significance unless tests are reported.
- Fill placeholder numbers from intuition.
- Rewrite a contribution to sound larger than the experiments support.

---

## 12. Useful Rewrite Patterns

These patterns preserve the paper's argument while improving readability.

**Problem-to-design**:
> Prior models can encode X, but they still process the resulting states with
> shared blocks. RouteRec addresses this by routing sparse experts using
> behavioral cues derived from the sessionized interaction history.

**Mechanism**:
> The router reads cue vectors rather than hidden states, so expert allocation
> can reflect interaction patterns that the backbone encodes only implicitly.

**Scope narrative**:
> The macro scope captures broad cross-session tendencies; the mid scope
> captures active-session behavior; the micro scope captures local transitions
> near the prediction point. Broader tendencies inform earlier routing
> decisions, and finer local patterns refine them.

**Experiment motivation**:
> The main results show that RouteRec improves ranking performance, but they
> do not by themselves establish that behavioral cues drive the gain. To test
> this, we corrupt the cue vectors at evaluation time, leaving routing weights
> unchanged.

**Capacity control framing**:
> This comparison controls for parameter count by fixing the total active-parameter
> budget, isolating whether the routing signal and routing structure—rather than
> model capacity—explain the gain.

**Cautious interpretation**:
> This pattern is consistent with the routing motivation: cues provide the
> strongest routing signal where sessions differ most in observed behavior.

**Alternative-explanation control**:
> Together, the perturbation and capacity control results argue that behavioral
> cues and the separated routing path—not additional parameters—drive the gain.

**Joining ablation results**:
> Performance improves with each additional scope (Figure 10). The largest
> drop comes from removing the macro scope, showing that cross-session context
> contributes even when within-session routing remains intact.

---

## 13. Paper-Specific Watchlist

These are issues specific to the current draft. An LLM should check for them
before and after editing.

- **Popularity vs. Exposure**: The text uses `Popularity` as the cue family.
  Some figures/labels use `Exposure`. Resolve deliberately. Do not mix casually.
- **\PLACEHOLDER{...}**: Do not fill. Do not guess. Do not silently drop.
- **Relative drops/gains**: Verify whether the denominator is the intact model,
  baseline, or variant before rewriting any percentage.
- **Abstract numbers**: "Avg. Rank 1.63 vs. 3.87" must stay synchronized with
  the main table. Do not update one without the other.
- **Novelty boundary**: The paper's strongest novelty is behavior-guided routing
  from sessionized interaction history via a separated routing path with
  multi-scope design. Not just "hierarchical sparse routing."
- **Foursquare framing**: The draft intentionally states that gains and cue
  dependence are weaker on Foursquare. Do not flatten this into "RouteRec works
  on all datasets."
- **Beauty and ML-1M framing**: Not failures. Shorter/sparser sessions leave
  less behavioral routing headroom. This is the intended interpretation.
- **Appendix ablation integration**: Appendix B ablations (routing input, scope
  count, routing organization, training loss, core stage) are referenced in the
  main text but live in the appendix. Do not describe them as main results.

---

## 14. RecSys Writing Quality: What Separates Good Papers

These are characteristics of papers in this field that are frequently cited and
well-regarded (SASRec, BERT4Rec, DuoRec, FEARec, BSARec, NARM, STAMP).
Use these as targets when assessing overall writing quality.

### Clean problem framing

The best RecSys papers name a specific limitation of the prior approach, not
just "prior work is worse." Example from SASRec: the paper names the exact
tradeoff between Markov-chain locality and RNN long-range modeling and
positions self-attention as resolving it. RouteRec names the shared-block
limitation and positions behavioral-cue routing as addressing it. Preserve
this specificity.

### Experiments that test a hypothesis, not just rank models

The best papers structure experiments to answer specific questions:
- "Does this component matter?" (ablation)
- "Is the gain from this mechanism or from more parameters?" (capacity control)
- "Is the learned behavior what we intended?" (routing profiles, visualization)

Experiments that only show "our number > baseline number" are forgettable.
RouteRec's cue perturbation and routing profile sections are the most important
differentiating experiments. They should be the most carefully written.

### Coherent argument from abstract to conclusion

Every section should be traceable back to the core question stated in the
abstract. If a paragraph in the method, experiments, or conclusion cannot be
connected back to the routing-design question, it is either misplaced or not
needed.

### Earned hedging

Good papers acknowledge limitations directly ("The gains are smaller where
sessions are shorter") rather than burying them or omitting them. This makes
claims elsewhere more credible, not less. The dataset gradient of gains in
RouteRec is an earned acknowledgment. Preserve it.

---

## 15. External Writing and Field Anchors

Papers used as anchors for terminology and argument patterns. Not templates
to copy; references for how the field talks.

- **SASRec** (Kang & McAuley, ICDM 2018): "action history", "self-attention
  for sequential recommendation", balanced Markov/RNN tradeoff framing.
- **BERT4Rec** (Sun et al., CIKM 2019): "user behavior sequence", "historical
  interactions", "Cloze objective", left-to-right vs. bidirectional framing.
- **NARM** (Li et al., CIKM 2017): "session intent", "current session",
  "sequential behavior", attention over RNN for session-based recommendation.
- **TiSASRec** (Li et al., WSDM 2020): "time intervals", "time-aware", clean
  integration of side information into sequential backbone.
- **DuoRec** (Qiu et al., WSDM 2022): "representation collapse",
  "contrastive learning for sequential recommendation", capacity-matched
  comparison framing.
- **FEARec** (Du et al., SIGIR 2023): "frequency-aware", clean observation-
  driven motivation, disciplined ablation structure.
- **FAME** (SIGIR 2024): facet-based MoE for recommendation; most structurally
  similar to RouteRec in using expert mixtures, but with explicit preference
  facets as routing criterion.
- **Switch Transformer** (Fedus et al., JMLR 2022): MoE convention—different
  parameters activated per example while keeping computation sparse.
- **Expert Choice Routing** (Zhou et al., NeurIPS 2022): routing strategy
  affects expert specialization; experts select tokens rather than tokens
  selecting experts.

---

## 16. Final Checklist Before Submission

- [ ] Title, abstract, intro, method, and conclusion tell the same routing-design story.
- [ ] `behavioral cues`, `routing control path`, `expert allocation`, and
  `computation path` used consistently throughout.
- [ ] Four cue families named consistently (Tempo / Focus / Memory / Popularity or
  Exposure—whichever is chosen, applied everywhere).
- [ ] Three routing scopes named consistently (macro / mid / micro).
- [ ] Every experimental subsection has a clear question and a direct answer.
- [ ] Claims about causality are limited to what interventions support.
- [ ] Dataset-specific interpretations match reported numbers.
- [ ] Placeholder values are either verified/replaced or visibly marked.
- [ ] No new terms introduced without definition.
- [ ] No contributions listed that the experiments do not evaluate.
- [ ] Avg. Rank numbers in abstract, intro, and table are consistent.
- [ ] Foursquare and Beauty/ML-1M are framed as informative cases, not failures.
- [ ] The paper reads as a RecSys / sequential recommendation paper first,
  and an MoE paper second.
