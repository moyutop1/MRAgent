# MRAgent full-lifecycle utility project memory

Last updated: 2026-12-21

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

- WRITE runs after extraction/rewrite and before graph commit.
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
regression, relation-state cross-entropy, paired delta-change regression, and
paired change-direction margin. Exact-zero targets receive only a one-sided
penalty when predicted positive. Delta and paired-change regression use Huber
beta `0.05`; relation state remains auxiliary with weight `0.05` so its
cross-entropy scale does not dominate utility learning.

Recommended configuration:

```text
epochs=16, batch_size=64, hidden_dim=384, heads=6
sign_weight=1, delta_weight=1, factor_weight=0.5
relation_weight=0.05, pair_weight=1, pair_direction_weight=0.25
pair_margin=0.05, sign_margin=0.10, uncertainty_band=0.10
regression_beta=0.05
lr_schedule=cosine, warmup_ratio=0.05, min_lr_ratio=0.10
```

## Active v7 field-aware corrective experiment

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
`write-lifecycle-indexed-embeddings-v6`, and new checkpoints use v4. Old v6
PT bundles and checkpoint-v3 files are intentionally incompatible with the v7
field-aware model; the finalized v6 JSONL remains reusable.

## Concise iteration history

| Iteration | What changed | Key result | Why the next change was needed |
|---|---|---|---|
| v1 | Initial shared factor/delta WRITE scorer. | Train accuracy `0.9327`, BA `0.8604`, delta MAE `0.5208`. | Delta saturated and the model largely ignored memory-state changes; add paired counterfactual supervision and margin losses. |
| v2 | Added exact graph evidence, Top-K Cue neighbors, natural/counterfactual pairs, pair-aware batching and sign-margin loss. | Train: accuracy `0.9161`, BA `0.9251`, delta MAE `0.0778`. On `conv-42`: accuracy `0.6998`, BA `0.7169`, delta MAE `0.1755`. | Strong fit did not transfer because train/dev annotation policies drifted; judge pairs together under one invariant policy. |
| v3 | Re-judged natural/counterfactual states jointly; grounding became SOURCE-only; exact duplicates forced nonpositive. | Train BA `0.9844`, delta MAE `0.0519`. `conv-42`: accuracy `0.8825`, BA `0.8576`, delta MAE `0.1265`, critical recall `0.9276`. | Transfer improved, but visual-source cases and saturation positives still failed; restore missing image evidence. |
| v4 | Added original `blip_caption`, exact payload-hash reuse and state-aware weighting. | Train BA `0.9862`, delta MAE `0.0472`. `conv-42`: accuracy `0.8957`, BA `0.8794`, delta MAE `0.1047`, critical recall `0.9511`, regret `0.0157`. | Aggregate numeric gates passed, but saturation recall transferred at only `1/39`; the model was memorizing semantics and using shortcut structure. |
| v5 | Removed accepted-Cue/count features and introduced categorical atomic relation states plus development checkpointing. | No accepted final generalization run; this was an intermediate representation. | Gold relation state was still supplied as an input, unlike runtime. It had to become an auxiliary target derived from visible Top-K. |
| v6 | Renamed the true second operation to `WRITE_CONTENT`; relation state is output-only; added all 4+5 states, strict multi-conversation splits, shared cache across splits, and validation-only checkpoint selection. | Epoch-18 train BA `0.8875`, validation BA `0.5740`, test BA `0.6004`; relation accuracy `0.3868`, sign-flip pair accuracy `0.1882`. | Semantic Cue neighbors were dead when structural features were empty, state fields were flattened into one vector, auxiliary CE dominated the small-regression losses, and checkpoint selection over-prioritized the weakest noisy variant. |
| v7 | Always-on semantic Cue-neighbor attention; field-separated Cue/Tag/Content state with item binding; Huber beta `0.05`; relation weight `0.05`; aggregate-first validation selection and explicit gate status. Model capacity remains unchanged for eventual LoCoMo+MemoryAgentBench training. | Implementation complete; new AutoDL encoding and training pending. | Determine whether runtime-visible structure and balanced objectives restore cross-conversation WRITE generalization before changing model capacity. |

## Environment and artifact policy

- Main training host: AutoDL; local environment: Windows.
- Default Judge: DeepSeek `deepseek-chat`.
- V7 and final-runtime embeddings: AutoDL-local `BAAI/bge-small-en-v1.5`.
- HuggingFace cache root:
  `/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5`.
  `LOCAL_EMBEDDING_MODEL` must point to its resolved `snapshots/<revision>`
  directory, not the cache root.
- Train, validation, test, and final online WRITE/RETRIEVE must use that exact
  snapshot. Do not reuse OpenRouter/OpenAI caches, `.pt` files, event
  embeddings, or question embeddings in the v7/final experiment.
- Encoding is streaming and uses interned text plus a shared embedding matrix
  to stay within constrained memory.
- Never commit `.env`, API outputs, generated graphs/JSONL, embedding caches,
  `.pt` bundles, checkpoints, or secrets merely to transfer machines.
- Experiment code required by AutoDL must be tested, committed, and pushed.

## V7 field-aware finalized JSONL to PT workflow

Run on AutoDL after paired judging is complete and
`locomo_mixed_final_v6.jsonl` has been finalized:

```bash
BGE_SMALL_ROOT=/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5
BGE_SMALL_REV=$(cat "$BGE_SMALL_ROOT/refs/main")
export EMBEDDING_PROVIDER=local
export LOCAL_EMBEDDING_MODEL="$BGE_SMALL_ROOT/snapshots/$BGE_SMALL_REV"
export LOCAL_EMBEDDING_DEVICE=cuda
export LOCAL_EMBEDDING_BATCH_SIZE=128
```

Encode `train`, `validation`, and `test` separately with
`utility.encode_write_lifecycle_data`, using one new shared field-aware cache.
The bundle metadata must report provider `local`, the resolved snapshot path,
embedding dimension `384`, input dimension `394`, indexed schema v6, and state
encoding `field-separated-with-item-binding`.

Train only from `locomo_mixed_train_v7_fieldwise_bge_small.pt`, pass
`locomo_mixed_validation_v7_fieldwise_bge_small.pt` as `--development-data`,
and select `.best_development.pt` only from validation. Training reports
`development_gate_pass`; a false value is an experiment failure even though a
best diagnostic checkpoint is still saved.

## Required progression and gates

1. Re-encode the finalized v6 JSONL as v7 field-aware pure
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
