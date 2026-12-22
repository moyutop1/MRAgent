# MRAgent full-lifecycle utility project memory

Last updated: 2026-12-22

This file records settled research decisions, the active experiment, concise
iteration history, and unfinished work. Generated artifacts and credentials do
not belong here.

## Core idea

Train one online, operation-level evaluator for the full memory lifecycle. For
current memory state `M` and operation `o`, it predicts:

```text
delta_utility = Delta U(o | M), in [-1, 1]
KEEP iff delta_utility > 0
```

WRITE evaluates the marginal set-quality gain before committing a candidate.
RETRIEVE will use the same semantics to keep/drop a retrieval candidate and to
stop when no positive marginal gain remains. WRITE utility is not defined using
unknown future questions.

The intended paper contribution is one shared WRITE+RETRIEVE evaluator with
common utility semantics and explicit parameter-free operation routing, not a
semantic-similarity classifier.

## Settled WRITE semantics

The memory structure is Cue--Tag--Content.

- WRITE runs after extraction/rewrite and before graph commit. Include the
  original turn speaker once among the candidate Cues before scoring. The
  speaker is subject to the same decision rule as every other Cue. The legacy
  session-level scorer in agent.py still runs earlier and is not the v8 model.
- `WRITE_CUE` evaluates one Cue -> (Tag, Content) relation.
- `WRITE_CONTENT` evaluates Content with its Tag as one indivisible operation.
- The two operations see the same pre-commit state and are independent;
  Content never consumes accepted Cue outcomes, counts, or ratios.
- Runtime input is only SOURCE/time, the candidate, and the retrieved
  Cue--Tag--Content Top-K.
- Operation is structured routing metadata. There is no operation text
  embedding or learned `operation_embedding`.
- Degree, edge count, item count, accepted-Cue statistics, gold relation
  one-hots, and other full-graph oracle features are forbidden inputs.
- `SUPERSEDE` and `MERGE` are not implemented. A newer grounded fact is treated
  as authoritative when it conflicts with an older fact.

Relation state is derived only from the visible Top-K and used as an auxiliary
prediction target, never as an input:

```text
WRITE_CUE
  NO_CUE_MATCH_IN_TOPK
  CUE_MATCH_TAG_UNSEEN_IN_TOPK
  CUE_TAG_MATCH_NEW_CONTENT_IN_TOPK
  CUE_TAG_CONTENT_MATCH_IN_TOPK

WRITE_CONTENT
  NO_TAG_NO_CONTENT_IN_TOPK
  NO_TAG_CONTENT_MATCH_IN_TOPK
  TAG_MATCH_NEW_CONTENT_IN_TOPK
  TAG_AND_CONTENT_MATCH_NEW_PAIR_IN_TOPK
  TAG_CONTENT_MATCH_IN_TOPK
```

## Shared outputs and objectives

WRITE and future RETRIEVE supervision use:

- signed `delta_utility` in `[-1, 1]`;
- action derived only from `delta_utility > 0`;
- seven higher-is-better factors in `[0, 1]`:
  `grounding`, `context_alignment`, `marginal_gain`, `non_redundancy`,
  `set_consistency`, `structural_coherence`, `cost_efficiency`;
- relation-state logits as auxiliary analysis/supervision.

Current losses are sign-margin, signed-delta regression, seven-factor
regression, relation-state cross-entropy, paired delta-change regression,
paired change-direction margin, and direct sign-flip pair pressure. Exact-zero
targets receive only a one-sided penalty when predicted positive. Natural rows
retain full pointwise weight while synthetic counterfactual rows use `0.5`;
pair losses remain fully active. Strong positive deltas and large state changes
receive bounded extra weight. Relation CE uses route-local inverse-sqrt class
weights capped at `3`.

Recommended configuration:

```text
epochs=16, batch_size=64, hidden_dim=384, heads=6
sign_weight=1, delta_weight=2, factor_weight=1
relation_weight=0.15, pair_weight=1, pair_direction_weight=0.5
pair_flip_weight=1, counterfactual_pointwise_weight=0.5
pair_margin=0.05, sign_margin=0.10, uncertainty_band=0.10
regression_beta=0.30, factor_regression_beta=0.15
critical_max_weight=3
lr=1e-4, lr_schedule=cosine, warmup_ratio=0.10, min_lr_ratio=0.10
```

## Active v8 calibration and state-response experiment

Manifest: `utility/locomo_write_lifecycle_split_v6.json`.

| Split | Conversations |
|---|---|
| train | `conv-26, 30, 41, 43, 44, 47` |
| validation | `conv-42, 48` |
| test | `conv-49, 50` |

Splits are whole-conversation, disjoint, and contain multiple conversations.
`conv-42` is development because it already influenced system design. Never
move rows or sessions from one conversation across splits.

Prepared data:

```text
data/utility/write_lifecycle/locomo_mixed_groups_v6.jsonl.gz
SHA256 BDDBE3D732B50317A272DD6A5FB9CBBF27A2B9C5EC422101A05F0B722A0BDCFF
```

Inventory:

- 12,129 natural candidates / 24,258 paired-state groups;
- 131,260 projected operation records;
- train: 14,484 groups / 78,308 records;
- validation: 4,842 groups / 25,152 records;
- test: 4,932 groups / 27,800 records;
- maximum state size 20, complete natural/counterfactual pairs, zero oracle
  proposal fields, and coverage of all nine relation states.

The first v6 run completed paired judging, finalize, BGE-small encoding,
training, validation selection, and one test evaluation. Its epoch-18 selected
checkpoint reached train BA `0.8875` but validation BA `0.5740` and test BA
`0.6004`; test delta MAE was `0.1271`, relation-state accuracy `0.3868`, and
sign-flip pair accuracy `0.1882`. WRITE therefore failed the engineering gate.

Diagnosis found two representation defects: v6 constructed semantic Cue
neighbors but disabled their model path whenever `structural_dim == 0`, and it
collapsed each visible Cue--Tag--Content item into one BGE vector. V7 keeps the
same judged labels and conversation manifest but requires new field-aware PT
bundles and training from scratch. It separates Cue, Tag, and Content tokens,
preserves memory-item binding, always enables semantic Cue-neighbor attention,
and appends only runtime-visible field-role one-hots. Gold relation state,
counts, degrees, and operation embeddings remain forbidden.

Internal implementation versions differ from the experiment nickname: raw
rows still use `write-lifecycle-v4`, field-aware indexed bundles use
`write-lifecycle-indexed-embeddings-v6`, v7 checkpoints used v4, and v8
checkpoints use v5. Old v6 PT bundles and all pre-v8 checkpoints are
intentionally incompatible with the v8 model; the judged v6 groups remain
reusable.

The completed v7 run improved representation coverage but still failed
cross-conversation validation. Its selected epoch 12 reached validation BA
`0.5862`, critical-positive recall `0.3777`, delta MAE `0.1162`, relation
accuracy `0.4066`, and pair sign-flip response `0.1331`. `WRITE_CONTENT` BA was
only `0.5335`. Validation predicted positive at `20.4%` although the target
rate was `29.5%`; on natural rows it predicted KEEP at `23.2%` against a
`44.8%` target rate. This is underprediction, not evidence that natural labels
should be manually rebalanced.

The main causes were: state-aware inverse-frequency weights up to `6.36` on
cells containing as few as four examples; equal pointwise emphasis on the
synthetic counterfactual half of the data; Huber beta `0.05`, which made most
delta errors behave like MAE; weak supervision of critical positives and
large pair changes; a relation head contaminated by SOURCE/context and
collapsed onto majority states; and BA-first checkpoint selection that favored
epoch 12 over an earlier epoch with substantially better critical recall.

V8 keeps the same judged targets, split, BGE snapshot, hidden size `384`, and
six attention heads. It re-finalizes weights by operation+label rather than
operation+state+label. The relation branch sees candidate plus visible Top-K
(including semantic Cue neighbors) but not SOURCE; its learned relation
representation is fused with the SOURCE-aware semantic branch before factor
and utility prediction. Utility also consumes the predicted seven-factor
scores. No gold relation, graph count, operation embedding, or future evidence
is added. Checkpoints use schema v5; v7 checkpoints cannot be reused.

V8 saves only `.best_development.pt`, `.best_delta.pt`, and `.last.pt`.
Development selection first prefers complete gate passage, then a fixed
composite of BA (30%), critical recall (35%), delta MAE progress (20%), and
target-flip response (15%). Best-delta also uses development MAE whenever a
development bundle is supplied.

The first v8 AutoDL run completed all 16 epochs. No epoch passed the three
numeric gates. The exported validation metrics exactly match the history at
epoch 12, selected by the highest composite. Its MAE passed, but BA and
critical recall failed. The automatic gate does not check operation or state
collapse. The composite rewards predicted flips on target flips, even when
the predicted direction is wrong, and caps the MAE contribution at 0.20.

| Epoch | Train BA | Development BA | Development delta MAE | Critical recall | Selection composite |
|---:|---:|---:|---:|---:|---:|
| 3 | `0.6736` | `0.5988` | `0.1533` | `0.9729` | `0.7239` |
| 10 | `0.8888` | `0.7506` | `0.1092` | `0.8177` | `0.8616` |
| 12 | `0.9012` | `0.7456` | `0.1088` | `0.8330` | `0.8706` |
| 14 | `0.9248` | `0.7440` | `0.1053` | `0.7787` | `0.8459` |
| 16 | `0.9322` | `0.7411` | `0.1063` | `0.7677` | `0.8405` |

Epoch 12 validation diagnosis (25,152 records, same case IDs and delta
targets as v7). No v8 test result was used.

- BA was `0.7550` on conv-42 and `0.7420` on conv-48. Natural BA was
  `0.6786`, MAE `0.1272`, and predicted KEEP `58.56%` vs target `44.82%`.
  Natural rows contributed `62.79%` of total decision regret. Overall mean
  regret fell from v7 `0.0511` to `0.0263`.
- Natural WRITE_CONTENT BA rose only from `0.5264` to `0.5452` while its
  counterfactual BA rose from `0.5293` to `0.7573`. Only 206/735 natural
  negatives were rejected. For this subset, even the best diagnostic scalar
  threshold gave BA `0.5865`. Keep the runtime rule unchanged.
- Critical recall was 1,965/2,359. The mean critical target was `0.3854`
  vs mean prediction `0.1536`. Of 394 misses, 264 had an incorrect relation
  prediction. However, 3,091/4,763 false positives had a correct relation
  prediction. Both relation recognition and within-state utility need review.
- Of 5,430 nonzero target changes, 5,333 decreased. Always predicting a
  decrease scores `98.21%` direction accuracy vs the model's `94.86%`.
  Both decisions were correct on 2,683/4,013 target flips. Of the 1,330
  failures, 666 still satisfied the default 0.05 signed difference margin.
  The current pair-flip term constrains the difference only. On 7,146
  unchanged targets the model flipped 1,486 times.

## Post-v8 speaker preparation audit

The local unlabelled trial file
`data/utility/write_lifecycle/locomo_mixed_groups_v9_speaker.jsonl.gz` was
prepared with `--include-speaker` and the unchanged v6 conversation manifest.
The original LoCoMo turns are in `data/dataset_locomo.json`. The 20 baseline
files are rewrites and keyword extractions. Across 5,882 turns, eight have
no separate rewrite origin. Their content appears merged into earlier turns
in conv-47 session 31 and conv-48 sessions 12 and 17. Review attribution before
using speaker Cues for those events.

The trial adds 6,271 speaker Cues to 12,129 natural proposals and projects
143,802 paired operations. With ordinary Cue overlap scoring, 11,284 natural
Top-K sets change and 610 natural Content relation targets change. Only 319
pairs retain identical public judge payloads. Reuse also requires the same
policy, model, provider and validated labels. Review retrieval concentration
before judging. No new labels, PT bundles, training or test scores exist for
this trial. Keep the v8 A/B model comparison separate from these data changes.

## Reviewed answers and v8 B/C controls

For merged question/answer events the proposal origin remains the question
anchor. The actual answer supplies the evidence turn and speaker. For
example, conv-47:D31:3-1 retains D31:3 and uses John's D31:4 as SOURCE.
The optional reviewed answer file covers 43 manually checked cases from the
baseline extraction. The reviewed speaker trial has 24,258 groups and
143,460 projected operations. It is unlabelled and separate from v8.
Do not infer that all retrieved history was previously useful. Of 48,000
natural validation Top-K appearances in v8, 15,240 had a nonpositive
WRITE_CONTENT target on first proposal. This says nothing definitive about
their later retrieval utility or about each associated Cue.

Run B (learned role-aligned field comparison) and C (B plus frozen
bidirectional token matching from the same BGE snapshot) on the original v8
train/validation bundles. The runner is utility.run_write_bc. No full AutoDL
results for these arms have been reported. Do not change their data, gates
or pair losses when comparing them with A. See utility/WRITE_LIFECYCLE_DATA.md.

## Concise iteration history

| Iteration | What changed | Key result | Why the next change was needed |
|---|---|---|---|
| v1 | Initial shared factor/delta WRITE scorer. | Train accuracy `0.9327`, BA `0.8604`, delta MAE `0.5208`. | Delta saturated and the model largely ignored memory-state changes; add paired counterfactual supervision and margin losses. |
| v2 | Added exact graph evidence, Top-K Cue neighbors, natural/counterfactual pairs, pair-aware batching and sign-margin loss. | Train: accuracy `0.9161`, BA `0.9251`, delta MAE `0.0778`. On `conv-42`: accuracy `0.6998`, BA `0.7169`, delta MAE `0.1755`. | Strong fit did not transfer because train/dev annotation policies drifted; judge pairs together under one invariant policy. |
| v3 | Re-judged natural/counterfactual states jointly; grounding became SOURCE-only; exact duplicates forced nonpositive. | Train BA `0.9844`, delta MAE `0.0519`. `conv-42`: accuracy `0.8825`, BA `0.8576`, delta MAE `0.1265`, critical recall `0.9276`. | Transfer improved, but visual-source cases and saturation positives still failed; restore missing image evidence. |
| v4 | Added original `blip_caption`, exact payload-hash reuse and state-aware weighting. | Train BA `0.9862`, delta MAE `0.0472`. `conv-42`: accuracy `0.8957`, BA `0.8794`, delta MAE `0.1047`, critical recall `0.9511`, regret `0.0157`. | Aggregate numeric gates passed, but saturation recall transferred at only `1/39`; the model was memorizing semantics and using shortcut structure. |
| v5 | Removed accepted-Cue/count features and introduced categorical atomic relation states plus development checkpointing. | No accepted final generalization run; this was an intermediate representation. | Gold relation state was still supplied as an input, unlike runtime. It had to become an auxiliary target derived from visible Top-K. |
| v6 | Renamed the true second operation to `WRITE_CONTENT`; relation state is output-only; added all 4+5 states, strict multi-conversation splits, shared cache across splits, and validation-only checkpoint selection. | Epoch-18 train BA `0.8875`, validation BA `0.5740`, test BA `0.6004`; relation accuracy `0.3868`, sign-flip pair accuracy `0.1882`. | Semantic Cue neighbors were dead when structural features were empty, state fields were flattened into one vector, auxiliary CE dominated the small-regression losses, and checkpoint selection over-prioritized the weakest noisy variant. |
| v7 | Always-on semantic Cue-neighbor attention; field-separated Cue/Tag/Content state with item binding; Huber beta `0.05`; relation weight `0.05`; aggregate-first validation selection. | Epoch-12 validation BA `0.5862`, critical recall `0.3777`, delta MAE `0.1162`, relation accuracy `0.4066`, pair flip response `0.1331`. | The model remained negatively calibrated, barely reacted to state changes, collapsed rare relation states, and selected later BA gains despite falling critical recall. |
| v8 | Operation-label weights, natural-first training, balanced relation CE, relation fusion and composite selection. | Completed 16 epochs. Selected epoch 12 failed validation with BA `0.7456`, MAE `0.1088`, critical recall `0.8330`, relation accuracy `0.6257` and correct flip pairs `0.6686`. | Investigate natural WRITE_CONTENT discrimination, cross-conversation relation errors and pair endpoint signs before advancing beyond WRITE. |

## Environment and artifact policy

- Main training host: AutoDL; local environment: Windows.
- Default Judge: DeepSeek `deepseek-chat`.
- V8 and final-runtime embeddings: AutoDL-local `BAAI/bge-small-en-v1.5`.
- HuggingFace cache root:
  `/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5`.
  `LOCAL_EMBEDDING_MODEL` must point to its resolved `snapshots/<revision>`
  directory, not the cache root.
- Train, validation, test, and final online WRITE/RETRIEVE must use that exact
  snapshot. Do not reuse OpenRouter/OpenAI caches, `.pt` files, event
  embeddings, or question embeddings in the v8/final experiment.
- Encoding is streaming and uses interned text plus a shared embedding matrix
  to stay within constrained memory.
- Never commit `.env`, API outputs, generated graphs/JSONL, embedding caches,
  `.pt` bundles, checkpoints, or secrets merely to transfer machines.
- Experiment code required by AutoDL must be tested, committed, and pushed.

## V8 corrected-weight finalized JSONL to PT workflow

Run on AutoDL from the unchanged complete judged and prepared v6 files. Do not
call the Judge again. Finalize a new JSONL with `--balance-mode operation-label`,
then encode new train/validation/test PT bundles. The complete v7 BGE cache may
be reused because row text, ordering, and model snapshot are unchanged; v7 PT
bundles may not be reused because their record weights differ.

```bash
BGE_SMALL_ROOT=/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5
BGE_SMALL_REV=$(cat "$BGE_SMALL_ROOT/refs/main")
export EMBEDDING_PROVIDER=local
export LOCAL_EMBEDDING_MODEL="$BGE_SMALL_ROOT/snapshots/$BGE_SMALL_REV"
export LOCAL_EMBEDDING_DEVICE=cuda
export LOCAL_EMBEDDING_BATCH_SIZE=128
```

Encode `train`, `validation`, and `test` separately with
`utility.encode_write_lifecycle_data`, using one shared field-aware cache.
The bundle metadata must report provider `local`, the resolved snapshot path,
embedding dimension `384`, input dimension `394`, indexed schema v6, and state
encoding `field-separated-with-item-binding`.

Train only from `locomo_mixed_train_v8_fieldwise_bge_small.pt`, pass
`locomo_mixed_validation_v8_fieldwise_bge_small.pt` as `--development-data`,
and select `.best_development.pt` only from validation. Training reports
`development_gate_pass`; a false value is an experiment failure even though a
best diagnostic checkpoint is still saved.

## Required progression and gates

1. Re-finalize with operation-label weights and encode v8 field-aware pure
   train/validation/test bundles on AutoDL with the resolved BGE-small snapshot.
2. Train WRITE on train and select only on validation; evaluate the preselected
   checkpoint on test only after reviewing validation gate status.
3. Begin unified WRITE+RETRIEVE supervision only if WRITE has no material
   operation/state collapse.
4. Evaluate the joint model on unseen conversations across LoCoMo and
   MemoryAgentBench, with held-out splits for both datasets.
5. Run end-to-end final experiments only after joint generalization holds.

WRITE engineering gates:

- balanced accuracy >= `0.85`;
- delta MAE <= `0.12`;
- recall >= `0.95` for positive targets with `delta_utility >= 0.30`;
- no severe per-operation or per-relation-state collapse;
- inspect pair direction/sign flips and magnitude-weighted decision regret.

These are workflow gates, not publication claims.

## Result review protocol

Inspect checkpoint, history JSONL, metrics JSON, and predictions JSONL. Report
aggregate and per-conversation results plus per-operation, per-class,
per-state-variant, per-relation-state, delta/factor error, critical-positive
recall, pair response/sign flips, and decision regret. Cosine similarity is a
diagnostic baseline only; it must not replace the learned utility evaluator.

The full lifecycle claim remains unvalidated until RETRIEVE joint training,
cross-conversation/cross-dataset evaluation, and end-to-end comparisons are
complete.
