# MRAgent full-lifecycle memory utility project context

Last updated: 2026-12-20

This file is the project-scoped long-term context for future Codex sessions.
It records settled research decisions, the current experiment setup, known
results, and unfinished work. It must not contain API keys or credentials.

## Core research idea

The project aims to train an **operation-level, online, full-lifecycle memory
set marginal-utility evaluator**. It is not merely a semantic relevance
classifier.

Given current memory-set state `M` and a proposed operation `o`, the shared
model estimates signed marginal utility:

```text
delta_utility = Delta U(o | M), in [-1, 1]
```

- Positive utility means that executing the operation improves the current
  memory set.
- Negative utility means that executing it damages or needlessly enlarges the
  set.
- WRITE uses this value to commit or reject a proposed memory component.
- RETRIEVE will use the same semantics to keep/drop the current retrieval
  candidate and stop when another selection has no positive marginal gain.

WRITE-time utility is **not** defined as improvement on unseen future
questions. Future questions are unavailable at write time. It represents the
quality increment of the memory set after accepting the proposal.

The long-term paper claim is a single shared evaluator across writing and
retrieval, with explicit operation-specific routing and common utility
semantics.

## Settled lifecycle and memory-structure decisions

The memory representation follows the Cue--Tag--Content mechanism inspired by
arXiv:2606.06036.

- WRITE occurs after extraction/rewrite has constructed a candidate but before
  committing it to the memory graph.
- Existing rewritten logs can therefore be used directly; reconstructing the
  pre-rewrite input is unnecessary for the current WRITE definition.
- `WRITE_CUE`: judge each proposed Cue separately.
- `WRITE_CONTENT`: judge Content with its Tag as one indivisible atomic proposal,
  independently of Cue acceptance outcomes, counts, or ratios.
- Cue, Tag, and Content must not be judged as three independent atoms.
- The operation is an explicit structured routing input. There is no operation
  text embedding and no learned `operation_embedding` parameter.
- Semantic embeddings are model inputs and state-query tools, not the final
  utility rule. The learned evaluator makes the decision using the candidate
  and memory-set state.
- Runtime input is limited to SOURCE/time, the candidate, and retrieved
  Cue--Tag--Content Top-K records. Gold relation state is never an input.
- Relation state is auxiliary supervision predicted from that visible Top-K.
  Cue has four states from no Cue match through exact triple match; Content has
  five states distinguishing Tag existence, Content existence, their pairing,
  and exact Tag--Content coverage.
- Degree, edge-count, item-count, accepted-Cue-count/ratio, gold relation
  one-hots, and same-relation oracle features are excluded.
- `SUPERSEDE` and `MERGE` are intentionally unsupported for now. When old and
  new information conflict, the current policy treats the new information as
  authoritative.

## Unified outputs and supervision

WRITE and RETRIEVE must use the same output schema:

- signed `delta_utility` in `[-1, 1]`;
- binary action label derived from `delta_utility > 0`;
- the same seven factor scores in `[0, 1]`, represented to two decimals in
  label data.

The seven factors are:

1. `grounding`
2. `context_alignment`
3. `marginal_gain`
4. `non_redundancy`
5. `set_consistency`
6. `structural_coherence`
7. `cost_efficiency`

Do not create different factor dimensions for Cue and Tag+Content or for WRITE
and RETRIEVE.

## Experiment environment

| Setting | Current value |
|---|---|
| Main experiment host | AutoDL remote instance |
| GPU use | PyTorch training on AutoDL when a GPU instance is available |
| Local environment | Windows |
| Local repository | `D:\paper\MRAgent\MRAgent` |
| Git branch | `main` |
| Default generative/Judge LLM | DeepSeek |
| Current Judge provider/model | `deepseek` / `deepseek-chat` |
| Embedding provider | OpenRouter |
| Embedding model | `openai/text-embedding-3-large` |
| Main data | LoCoMo `conv-26` and `conv-41` |
| Training split decision | Mix both samples entirely into training; no validation/test split |
| Framework | PyTorch custom lifecycle utility model |

Unless a later instruction changes it, use DeepSeek as the default LLM for
generation/Judge steps and OpenRouter `openai/text-embedding-3-large` for
embedding.

Do not confuse the all-train choice with a generalization evaluation. Metrics
on these records describe fit/optimization behavior, not unbiased held-out
performance. A paper claim about generalization requires another held-out
conversation or independent dataset.

## Infrastructure constraints and current encoding workflow

- OpenRouter availability on AutoDL depends on the instance egress IP and
  region. A cloned instance has returned HTTP 403 regional restriction even
  when the API key was valid.
- AutoDL no-GPU mode exposed host memory through `free -h`, but the relevant
  cgroup had `memory.max=2147483648` (2 GiB). The former encoder was killed with
  exit code 137 while reading the 187 MB finalized JSONL.
- Commit `4f8fd56` changed lifecycle encoding to stream input, intern text into
  integer indices immediately, compact records, and avoid importing
  SentenceTransformer on the OpenRouter path.
- If AutoDL still cannot call OpenRouter, encode locally on Windows through the
  remote API, produce the platform-independent PyTorch `.pt`, verify SHA256,
  and upload it to AutoDL. Training does not need another embedding API call.
- Never commit `.env` or upload it as an experiment artifact.

## Current WRITE v2 dataset

Source data consists of complete rewrite+keyword logs for LoCoMo `conv-26` and
`conv-41`.

Prepared groups:

```text
data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz
```

- groups: 4,652
- state variants: `natural`, `exact_coverage`, `covering_omission`,
  `cue_tag_saturation`, `hard_distractor`
- each natural state is paired with a counterfactual state so the model must
  react to memory-set changes instead of memorizing candidate text alone

DeepSeek-judged and finalized all-train records:

```text
data/utility/write_lifecycle/locomo_26_41_train_all_v2.jsonl
```

The current finalized file is approximately 187 MB. The tensor target is:

```text
data/utility/write_lifecycle/locomo_26_41_train_all_v2.pt
```

Encoding defaults:

```text
weight_mode=sqrt
weight_cap=5
neighbor_k=8
embedding_provider=openrouter
embedding_model=openai/text-embedding-3-large
```

The encoded bundle uses a shared embedding matrix plus integer text indices;
it must not expand a separate copy of every embedding into every record.

## Current model and losses

The model explicitly routes fields by operation and combines:

- shared semantic embeddings;
- candidate query/support fields;
- source context;
- current memory-set state;
- temporal features;
- exact graph structural features;
- Top-K Cue neighbor embeddings and neighbor features.

Current v2 training objectives:

- sign-margin classification loss;
- signed delta regression loss;
- seven-factor regression loss;
- natural--counterfactual paired delta-change loss;
- pair-aware batching to keep pair members together when possible.

Recommended current training configuration:

```text
epochs=16
batch_size=64
hidden_dim=384
heads=6
sign_weight=1
delta_weight=1
factor_weight=0.5
pair_weight=1
pair_direction_weight=0.25
pair_margin=0.05
sign_margin=0.10
uncertainty_band=0.10
lr_schedule=cosine
warmup_ratio=0.05
min_lr_ratio=0.10
```

The current loss also gives exact-zero utility targets a one-sided boundary
penalty only when they are incorrectly predicted above zero. It does not force
zero utility to become negative. Paired supervision contains both delta-change
regression and counterfactual change-direction margin loss.

Training should save the primary checkpoint, `.best_delta.pt`, `.last.pt`, and
predictions for grouped analysis.

## Current WRITE v2 pair-direction run

The 16-epoch all-train run reported on 2026-12-14:

```text
epoch=16
loss=0.0247
sign=0.0093
delta=0.0056
factors=0.0034
pair=0.0093
accuracy=0.9161
balanced_accuracy=0.9251
delta_mae=0.0778
factor_mae=0.0551
```

Balanced accuracy increased through every observed epoch. Relative to the
previous primary checkpoint, fit improved substantially, but these remain
in-sample metrics on `conv-26` and `conv-41`; they do not establish
cross-conversation or end-to-end LoCoMo performance. The new pair loss value is
not numerically comparable with the older pair-regression-only loss because it
also contains the direction term. Exact checkpoint, history, metrics, and
prediction artifacts remain on the AutoDL experiment host unless separately
copied into this repository.

## Cross-conversation v2 result and label-policy diagnosis

The first `conv-42` evaluation of the epoch-16 v2 checkpoints did not pass the
stage-1 gate. The primary, best-delta, and last artifacts all resolved to the
same epoch-16 model and produced approximately:

```text
accuracy=0.6998
balanced_accuracy=0.7169
delta_mae=0.1755
factor_mae=0.1136
WRITE_CUE accuracy=0.6452
WRITE_TAG_CONTENT accuracy=0.8982
pair_direction_accuracy=0.6958
sign_flip_pair_accuracy=0.4219
```

Case-by-case comparison confirmed that finalized rows exactly matched their v2
Judge outputs; the loss of transfer was not caused by row alignment or encoding.
The material problem was annotation-policy drift:

- exact-coverage Cue relations were positive in `60.61%` of training cases but
  only `2.58%` of `conv-42` cases;
- exact Tag+Content duplicates were positive in `66.77%` of training cases but
  only `2.25%` of `conv-42` cases;
- generic participant-name Cues received many small positive training labels
  while the development Judge treated almost all such cases as redundant;
- natural and counterfactual states were judged independently, so synthetic
  memory items sometimes changed grounding even though SOURCE was unchanged.

Do not tune the model against this inconsistent target or advance to RETRIEVE.
Both the `conv-26/41` training labels and `conv-42` development labels must be
re-judged under the same paired policy first.

## Current paired v3 label repair

`utility.rejudge_write_lifecycle_pairs` implements the agreed repair without
changing the core utility idea or operation structure:

- judge one unchanged proposal's natural and counterfactual states together;
- derive grounding only from SOURCE and keep it identical across states;
- require exact Cue relations and exact Tag+Content duplicates to have
  nonpositive delta;
- reject positive decisions whose factors or reason state that no marginal
  value is added;
- retain provider/model, policy version, prompt SHA256, and pair-payload SHA256
  in judged and finalized data;
- validate every completed pair again when resuming.

Expected inventories are 2,326 training pairs / 4,652 groups and 1,139
`conv-42` pairs / 2,278 groups. The repaired target files are
`locomo_26_41_train_all_v3.jsonl` and `locomo_42_eval_v3.jsonl`. They are not
complete until DeepSeek has produced and the validator has accepted every pair.
Embedding and `.pt` construction are one local encoding step; after local
OpenRouter encoding, upload only the resulting train/evaluation `.pt` bundles
to AutoDL for training and evaluation. Do not commit generated judged JSONL,
embedding caches, or tensor bundles.

## WRITE v3 cross-conversation result and source-input diagnosis

The epoch-16 v3 model fit `conv-26/41` with training balanced accuracy `0.9844`
and delta MAE `0.0519`. On `conv-42` it achieved:

```text
accuracy=0.8825
balanced_accuracy=0.8576
delta_mae=0.1265
factor_mae=0.0946
normalized_decision_regret=0.0930
pair_direction_accuracy=0.9738
critical_positive_recall(delta>=0.30)=0.9276
```

This is a large improvement over v2 and shows that paired labels restored
state-sensitive behavior. It does not yet pass stage 1: delta MAE and critical
positive recall miss their gates, Cue recall is `0.7319`, and all 33 positive
`cue_tag_saturation` records were predicted negative.

A bias sweep confirmed a real global negative offset: `+0.07` produces
balanced accuracy `0.8751`, delta MAE `0.1149`, and critical-positive recall
`0.9505`. This is diagnostic only, not an accepted replacement for the fixed
`KEEP iff delta > 0` semantics. Saturation positives remain negative after a
small global shift.

Case-by-case inspection found a concrete input bug. Original LoCoMo turns with
images contain `blip_caption`, but v3 lifecycle SOURCE retained only dialogue
text. Image-origin records have delta MAE `0.1608`, versus `0.1135` for
text-only origins. The most severe false negatives are grounded visual Cues
such as `stuffed animal`, `toy iron man`, `white board`, `plate of cupcakes`,
and `bookmark`; their predicted factor scores collapse almost to zero.

The source-complete v4 implementation now:

- preserves exact-turn `blip_caption` as source evidence and a separate model
  context item;
- exposes deterministic Tag+Content exact-duplicate structure;
- optionally balances training by operation, state variant, and label;
- reuses old paired judgments only when the full public payload hash is
  identical, allowing only caption-affected pairs to be re-judged.

V4 was completed on 2026-12-19. The epoch-16 model reached training BA
`0.9862` and delta MAE `0.0472`. On `conv-42` it reached accuracy `0.8957`, BA
`0.8794`, delta MAE `0.1047`, critical-positive recall `0.9511`, and decision
regret `0.0157`. Image-source delta MAE improved from v3's `0.1608` to
`0.1084`, confirming that source completion worked.

The remaining failure is specifically `cue_tag_saturation`: training recall is
`0.9877` (80/81), while `conv-42` recall is `0.0256` (1/39). Cue saturation
transfers at 0/29 and Tag+Content at 1/10. The training history rises from
`0.0741` saturation recall at epoch 1 to `0.9877` by epoch 14, while structurally
similar development cases remain negative. This is semantic memorization, not
failure to fit or insufficient rare-cell weight.

The source-complete atomic v5 representation therefore:

- removes accepted-Cue inputs from Tag+Content routing;
- removes degree, edge, and other graph-count proxies;
- replaces them with exact categorical relation states for Cue and Tag+Content;
- computes maximum same-relation Content similarity from the configured
  embedding model;
- supports a strict development bundle during training and saves an independent
  `.best_development.pt`, prioritizing gate-passing and weakest mixed-state BA.

Existing v4 finalized train/evaluation JSONL files were migrated in place to
the v3 finalized-row schema without changing factor targets, signed deltas,
labels, splits, or weights. Their original paired-v3 Judge provenance is
retained. Future annotations use the independent atomic paired-v4 policy.

## Current mixed-conversation v6 construction

The v5 implementation was an intermediate representation and must not be used
for the next run because it supplied categorical relation state as a structural
input. V6 derives relation state from the retrieved Top-K only and stores it
under `auxiliary_targets`; the shared model predicts it with an auxiliary head.
KEEP/DROP remains derived exclusively from signed delta.

The fixed conversation manifest is
`utility/locomo_write_lifecycle_split_v6.json`:

- train: `conv-26, conv-30, conv-41, conv-43, conv-44, conv-47`;
- validation: `conv-42, conv-48`;
- untouched test: `conv-49, conv-50`.

All splits are whole-conversation, disjoint, and contain multiple
conversations. `conv-42` remains development because it has already influenced
system design. Never mix rows or sessions from one conversation across splits.

On 2026-12-20 all ten rewrite+keyword graphs were available and the mixed v6
prepared dataset was built at
`data/utility/write_lifecycle/locomo_mixed_groups_v6.jsonl.gz`:

- 12,129 natural candidates and 24,258 paired-state groups;
- 131,260 projected operation records;
- train: 6 conversations / 14,484 groups / 78,308 records;
- validation: 2 conversations / 4,842 groups / 25,152 records;
- test: 2 conversations / 4,932 groups / 27,800 records;
- maximum visible state size 20, zero gold relation fields in proposal inputs,
  complete natural/counterfactual pairing, and coverage of all four Cue plus
  all five Content auxiliary states;
- prepared-file SHA256:
  `BDDBE3D732B50317A272DD6A5FB9CBBF27A2B9C5EC422101A05F0B722A0BDCFF`.

This is a prepared, unlabelled group inventory. It is not trainable until the
paired DeepSeek Judge run is complete and the rows are finalized. Generated
graphs, judged outputs, embeddings, and tensor bundles remain ignored artifacts
and must not be committed merely for machine transfer.

## Settled experimental progression

The next experiments must proceed in the following order:

1. Re-encode and retrain the atomic-relation v5 WRITE representation, then
   repeat cross-conversation evaluation. Use `conv-42` as the current development
   conversation, not as the untouched final test, because it has already been
   used during earlier MRAgent development. The training conversations are
   `conv-26` and `conv-41`. Evaluation must use the same paired label policy,
   lifecycle definition, DeepSeek Judge, OpenRouter
   `openai/text-embedding-3-large`, `neighbor_k=8`, and a pure `test` bundle.
2. If WRITE behavior remains acceptable across conversations, construct
   RETRIEVE supervision with the identical signed delta, binary action rule,
   and seven factors, then jointly train the shared evaluator with explicit
   parameter-free operation routing.
3. Evaluate the joint WRITE+RETRIEVE model on unseen conversations and then an
   independent dataset. Conversations or datasets used for checkpoint selection
   are development data and cannot become the final test set.
4. Only after utility metrics remain stable across both levels, run the final
   end-to-end experiments against the unchanged MRAgent baseline and strong
   baselines under identical answer model, prompt, Judge, retrieval budget, and
   data scope.

Working stage-1 engineering gates are:

- held-out balanced accuracy at least `0.85`;
- held-out delta MAE at most `0.12`;
- recall at least `0.95` for positive records with target delta at least `0.30`;
- no severe per-operation or per-state collapse;
- inspect pair direction/sign-flip behavior and magnitude-weighted decision
  regret rather than advancing from aggregate accuracy alone.

These are workflow gates, not paper claims. Review all cross-conversation
metrics with the user before starting unified RETRIEVE work.

## Historical v1 result and diagnosis

One WRITE v1 training run reported:

```text
epoch=12
loss=0.4295
classification=0.2358
delta=0.1762
factors=0.0062
accuracy=0.9327
balanced_accuracy=0.8604
delta_mae=0.5208
factor_mae=0.0719
```

Detailed prediction analysis showed that high classification accuracy was not
sufficient:

- predicted signed utility was heavily saturated;
- natural/counterfactual target changes were much larger than predicted
  changes, so the model largely ignored memory state;
- Cue false positives were dominated by common person names;
- raw BCE and tanh delta regression created conflicting optimization pressure;
- exact graph-state evidence was missing.

V2 addresses these issues with exact graph features, Top-K similar Cues,
strong paired counterfactual states, pair loss, and sign-margin supervision.

## Current state versus future work

Implemented/current:

- WRITE-side v2 data construction and DeepSeek Judge pipeline;
- Cue and atomic Tag+Content decisions;
- shared factor/delta schema;
- state-aware counterfactual groups;
- compact embedding/index bundle;
- lifecycle WRITE model and paired training losses.
- one-sided zero-utility boundary loss and paired change-direction supervision;
- warmup plus cosine learning-rate schedule;
- strict evaluation-only lifecycle bundles and multi-checkpoint
  cross-conversation evaluation tooling, including leakage checks, critical
  positive recall, and decision regret.
- paired v3 WRITE re-judging with source-only grounding, duplicate invariants,
  content fingerprints, resumable pair-level validation, and provenance fields.
- source-complete v4 construction, exact payload-hash judgment reuse,
  Tag+Content exact-duplicate structure, and optional state-aware weighting.
- independent atomic v5 WRITE feature schema, in-place finalized-JSONL
  migration, count-free relation topology, keyed embedding-cache reuse, and
  optional strict development evaluation/checkpointing during training.

Not yet complete:

- constructing RETRIEVE supervision under the same delta/factor schema;
- mixing WRITE and RETRIEVE records in one joint training dataset;
- validating that the shared model works across the full lifecycle;
- encoding, retraining, and evaluating the atomic-relation v5 WRITE run;
- untouched-conversation and cross-dataset generalization evaluation;
- paper ablations against pure cosine, WRITE-only, RETRIEVE-only, no-state,
  no-pair-loss, and no-structural-feature baselines.

Do not state that the full lifecycle claim has been experimentally validated
until retrieval-side joint training and evaluation are complete.

## Result-analysis protocol

When analyzing a new run, request or inspect all available artifacts:

- checkpoint;
- history JSONL;
- metrics JSON;
- predictions JSONL.

Do not rely only on overall accuracy. Report at least:

- per operation;
- per label/class, including negative recall;
- per state variant;
- natural/counterfactual pair response and sign flips;
- delta and factor calibration/error;
- retrieval terminal/nonterminal groups once retrieval is integrated.

Compare learned ranking with cosine as a diagnostic baseline, but do not replace
the lifecycle utility evaluator with raw embedding similarity.
