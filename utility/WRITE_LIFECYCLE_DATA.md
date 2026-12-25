# Lifecycle WRITE data pipeline

This pipeline builds two WRITE operation types from complete MRAgent
Cue--Tag--Content graphs:

- `WRITE_CUE`: add one Cue relation to the proposed `(Tag, Content)` package.
- `WRITE_CONTENT`: commit Content with its Tag atomically and independently of
  Cue decisions.

Both operations receive the same seven factor scores and a signed marginal
utility. The operation name is structured routing metadata; it is not text and
does not require an operation embedding.

## WRITE evaluation policy (write-retention-v1)

All current training and evaluation commands use the same assessment in
`utility/write_lifecycle_policy.py`. The numeric P0 checks are:

| Scope | Required result |
|---|---|
| All validation operations | Recall >= .95 for gold delta >= .30 and delta MAE <= .12 |
| Natural WRITE_CUE and WRITE_CONTENT separately | Each critical recall >= .95 |
| Natural operations | Retained positive utility >= .95 |
| Natural operations | 3:1 regret strictly below the always-KEEP baseline |

Retention is the sum of positive gold deltas kept divided by all positive
gold deltas. Required metrics with no support cannot pass. Regret is
(3 × missed positive mass + extra negative magnitude) / operation count.
Also report 1/2/5/10:1 and the filter-Cues-only baseline. Costs apply only
to evaluation. KEEP still requires predicted delta > 0.

Select the lowest Natural 3:1 regret among numeric passes. For ties prefer
higher macro accuracy across the two flip directions (both ends correct),
then BA, then worst conversation Natural critical recall, then earlier epoch.
If none pass, save a diagnostic checkpoint using progress through recall,
retention, MAE and regret, then the score at the first failed step.
The validation split alone selects checkpoints. Test cannot be development data.

Read `metrics.write_assessment` in exports and `development_assessment`
in model metrics. The history and checkpoint include `development_gate_pass`
for numeric P0 only. A pass requires further review of Natural critical
misses by conversation and of action collapse by operation and relation
state. Inspect `by_sample` and `by_relation_state` Natural metrics before
freezing the model for held-out evaluation.

P1 diagnostics have no veto. Targets are BA >= .85, relation accuracy >= .95,
KEEP→DROP accuracy >= .80, DROP→KEEP recovery recall >= .85 and false flips
on unchanged deltas <= .10. Recovery counts a correct positive counterfactual
even if the original negative was kept. Track both-endpoint DROP→KEEP accuracy,
critical recovery and Natural Content BA independently. P2 measures graph
size, redundancy, evidence recall@K, latency, selected precision and recall,
context tokens and QA in downstream experiments.

## Current AutoDL run (v9)

For a finished run with the original history, validation predictions and
validation metrics in the same folder, replay the policy offline:

```bash
python -m utility.reassess_write_validation result/utility/write_v9/B_full_seed7
```

This creates a separate `write_retention_v1.json`. It reconstructs each
epoch's retention from the logged missed mass and the fixed validation
positive target sum. Detailed metrics describe only the exported epoch.
Check `selected_matches_export` before using them for review. Replay never
replaces checkpoints, history or the original validation verdict.

From the synced repository root in the existing B/C environment, configure
`DEEPSEEK_API_KEY` via environment or local .env. The all stage makes paid
paired Judge calls. Inspect commands without performing them using dry-run.

```bash
python -m utility.run_write_v9 --stage all --dry-run
python -u -m utility.run_write_v9 --stage all --workers 2 --seeds 7
```

The runner checks the tracked release, resolves BGE-small from the AutoDL
cache, resumes complete Judge pairs, finalizes all labels, encodes three
disjoint splits and trains B for 16 epochs. Only validation is scored.
When present, the old `locomo_mixed_judged_v6_deepseek.jsonl` can seed exact
matches on the first run. Incomplete judging stops the pipeline. Repeat
`--stage judge` to retry failed pairs, then run `--stage encode` and
`--stage train`. Repeating train with the same variant and seed restarts
training and replaces its outputs. Results are in
`result/utility/write_v9/B_<variant>_seed<seed>/`.

Optional controls on the SAME newly encoded labels and additional seeds:

```bash
python -u -m utility.run_write_v9 --stage train --variants control endpoint --seeds 7
python -u -m utility.run_write_v9 --stage train --variants full --seeds 17 27
```

The control keeps the v8 signed difference loss. Endpoint replaces the flip
term with the sum of two signed hinges, each with margin min(0.05, |target|).
The full run also resamples intact reverse-flip pairs to approach 20:1 if
needed. Raw training metrics and all validation/test rows stay unresampled.
The costs in `metrics.natural` compare the learned writer with keeping all
and filtering Cues only on fixed states. They do not measure future retrieval.

Rebuild only in a checkout with the original baseline extractions:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --split-manifest utility/locomo_write_lifecycle_split_v6.json \
  --include-speaker --reviewed-answers utility/locomo_reviewed_answers.json \
  --enrich-omissions --output data/utility/write_lifecycle/locomo_mixed_groups_v9.jsonl.gz
```

For training only, inspect existing omission slots plus a deterministic 25%
of other slots. If a prior visible item has token Jaccard >= 0.35 or shares
the Tag and a non-speaker Cue, remove all such matches and refill in rank
order from other prior events, restoring chronology. Otherwise keep the old
edit. This heuristic proposes changes. Only the paired Judge determines
whether either operation flips.

## Speaker Cue audit after v8

For the reviewed variant retain each question's proposal `origin` and event ID.
The answer turn supplies `source.origin`, speaker and caption. These can
differ from the question's anchor. Run after B/C in the full checkout:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --split-manifest utility/locomo_write_lifecycle_split_v6.json \
  --include-speaker --reviewed-answers utility/locomo_reviewed_answers.json \
  --output data/utility/write_lifecycle/locomo_mixed_groups_v9_reviewed_speaker.jsonl.gz
```

The 43 curated answers apply to these baseline rewrites only. The loader
checks the old text hash and the evidence turn before replacing any text or
Cues in memory. Use the answer's speaker when scoring these events. This
assumes the entire session is available. A streaming writer must wait until
the answer arrives. Historical Top-K still comes from all prior proposals.

To reproduce the unlabelled speaker candidate pool from the original LoCoMo
turns and the unchanged baseline extraction, run:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --split-manifest utility/locomo_write_lifecycle_split_v6.json \
  --include-speaker \
  --output data/utility/write_lifecycle/locomo_mixed_groups_v9_speaker.jsonl.gz
```

The flag appends the original turn speaker to each keyword list before
case-insensitive deduplication and retrieval. Existing Cue indices stay in
order. Speaker is an ordinary proposed WRITE_CUE and has no automatic KEEP.
The same event supplies historical items, so this also changes retrieval and
counterfactual construction. Omit the flag for the original v6 preparation.

Check merged question/answer rewrites against the original speaker before
judging. Compare Top-K item IDs and same-speaker concentration with v6.
An alternative to test is ranking on the original extracted keywords while
still presenting speaker Cues in proposals and retrieved records. Freeze the
same ranking policy offline and online before paying for new judgments.
Reuse a judgment only via the paired judge's full payload and policy checks.
Re-finalize and re-encode after any input change.

## Controlled field comparison experiment

From the repo containing the original v8 bundles, run either arm or both:

```bash
python -u -m utility.run_write_bc --root "$PWD" --arms B C --seeds 7
```

The runner reads only the train and validation v8 PT files. For C it loads
the exact local snapshot recorded in each PT via Transformers, computes
contextual token vectors for unique candidate and memory fields, and caches
their bidirectional maximum cosine matches (mean and minimum per direction).
Special tokens and padding are excluded. It reports how many unique fields
exceed the 128-token cap. Both arms share identical comparison layers. B sets
the four token features to zero. C adds frozen late interaction to B. It
does not fine-tune BGE or jointly encode two texts as a cross-encoder.

Each arm exports best-development and epoch-12 predictions and metrics plus
summary.json under result/utility/write_bc_v8/{B,C}_seed7. A completed seed
is skipped. An interrupted training run restarts from epoch 1. Use
`--seeds 17 27` for additional runs. Keep the output folder specific to
this v8 snapshot and comparison implementation.

Use the existing v8 train and validation bundles for both arms. Keep the
speaker change separate so the model comparison uses identical inputs and
labels. Train A (unchanged v8) and B (shared field comparison) from scratch
with the same seeds, batches, loss weights, 16 epochs and selection rule.
Use seed 7 for the first paired run, then repeat with 17 and 27.

In B, compare each routed candidate field with fields of the same role in
each visible memory item. Compare the semantic vectors before adding time or
role features. Pool Cue matches within each item, then fuse Tag and Content
evidence from that item before pooling across items. Retain masks for missing
fields. Use the learned comparison in the relation branch. Never feed target
relations or a string-match decision to the model.

Compare the same case IDs at each selected epoch and also at epoch 12.
Report natural WRITE_CONTENT BA, ROC-AUC, negative recall, critical recall,
delta MAE, regret, relation confusion matrices and both-endpoint flip accuracy
for each conversation. Inspect same-Tag/new-Content vs exact matches and
cross-item vs same-item matches. If relations improve but utility does not,
review same-state positives and negatives before changing the encoder.
If both stall, compare pooled and token-level features of the same BGE
snapshot on the same cases, controlling truncation and training budget.
Keep test out of model and threshold selection.

## V8 calibration and state-response protocol

The runtime evaluator sees only SOURCE/time, the candidate, and the retrieved
Cue--Tag--Content Top-K. Cue, Tag, and Content are encoded as separate fields
with their memory-item binding preserved. Semantic Cue neighbors always enter
attention independently of numeric structural features. Field roles are
runtime-visible inputs; relation states remain deterministic auxiliary targets
and never become input one-hots. The shared model predicts signed delta, seven
factors, and relation-state logits. KEEP/DROP remains derived only from
`delta_utility > 0`.

Use `utility/locomo_write_lifecycle_split_v6.json`. It assigns whole
conversations with no overlap: six train, two validation (including the
already-used `conv-42`), and two untouched test conversations. Both train and
test contain multiple conversations. Never random-split rows or sessions from
one conversation across these sets.

If any of the seven newer graphs are absent on the experiment host, generate
them before preparing the final dataset:

```bash
python -m utility.build_locomo_baseline_graphs \
  --model deepseek-chat \
  --samples conv-30 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50
```

The v6 judged output remains valid; do not re-judge it. V8 must be finalized
again with operation+label weights so tiny operation/state/label cells no
longer receive extreme weights:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --split-manifest utility/locomo_write_lifecycle_split_v6.json \
  --output data/utility/write_lifecycle/locomo_mixed_groups_v6.jsonl.gz

python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_mixed_groups_v6.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_mixed_judged_v6_deepseek.jsonl \
  --provider deepseek --model deepseek-chat --workers 2 \
  --continue-on-error

python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_mixed_judged_v6_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_mixed_groups_v6.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_mixed_final_v8.jsonl \
  --split-manifest utility/locomo_write_lifecycle_split_v6.json \
  --balance-mode operation-label
```

Encode train, validation, and test on AutoDL with the same local BGE-small
snapshot used by final online inference. Resolve the HuggingFace snapshot and
reuse one cache across all splits:

```bash
BGE_SMALL_ROOT=/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5
BGE_SMALL_REV=$(cat "$BGE_SMALL_ROOT/refs/main")
export EMBEDDING_PROVIDER=local
export LOCAL_EMBEDDING_MODEL="$BGE_SMALL_ROOT/snapshots/$BGE_SMALL_REV"
export LOCAL_EMBEDDING_DEVICE=cuda
export LOCAL_EMBEDDING_BATCH_SIZE=128
```

```bash
python -m utility.encode_write_lifecycle_data \
  --input data/utility/write_lifecycle/locomo_mixed_final_v8.jsonl \
  --split train --output data/utility/write_lifecycle/locomo_mixed_train_v8_fieldwise_bge_small.pt \
  --cache data/utility/write_lifecycle/locomo_mixed_v7_fieldwise_bge_small.embeddings.pt \
  --batch-size 128

python -m utility.encode_write_lifecycle_data \
  --input data/utility/write_lifecycle/locomo_mixed_final_v8.jsonl \
  --split validation --output data/utility/write_lifecycle/locomo_mixed_validation_v8_fieldwise_bge_small.pt \
  --cache data/utility/write_lifecycle/locomo_mixed_v7_fieldwise_bge_small.embeddings.pt \
  --batch-size 128

python -m utility.encode_write_lifecycle_data \
  --input data/utility/write_lifecycle/locomo_mixed_final_v8.jsonl \
  --split test --output data/utility/write_lifecycle/locomo_mixed_test_v8_fieldwise_bge_small.pt \
  --cache data/utility/write_lifecycle/locomo_mixed_v7_fieldwise_bge_small.embeddings.pt \
  --batch-size 128
```

Train with the pure train bundle and use only the validation bundle for
checkpoint selection. The untouched test bundle is evaluated after training;
it must never be passed as `--development-data`.

```bash
python -m utility.train_write_lifecycle \
  --data data/utility/write_lifecycle/locomo_mixed_train_v8_fieldwise_bge_small.pt \
  --development-data data/utility/write_lifecycle/locomo_mixed_validation_v8_fieldwise_bge_small.pt \
  --output result/utility/write_lifecycle_mixed_v8_fieldwise_bge_small.pt \
  --epochs 16 --batch-size 64 --hidden-dim 384 --heads 6 \
  --lr 1e-4 --sign-weight 1 --delta-weight 2 --factor-weight 1 \
  --relation-weight 0.15 --pair-weight 1 --pair-direction-weight 0.5 \
  --pair-flip-weight 1 --counterfactual-pointwise-weight 0.5 \
  --pair-margin 0.05 --sign-margin 0.10 --uncertainty-band 0.10 \
  --regression-beta 0.30 --factor-regression-beta 0.15 \
  --critical-max-weight 3 --lr-schedule cosine --warmup-ratio 0.10 \
  --min-lr-ratio 0.10 --device cuda
```

The summary prints the numeric `development_gate_pass` and review status.
See the current WRITE policy above. Training saves `.best_development.pt`,
`.best_delta.pt`, and `.last.pt` plus epoch 12 for comparison runs.
Only checkpoint-v5 files are compatible with the v8 model. The v7
checkpoints must not be resumed or evaluated through the v8 exporter.

The older sections below document historical v2--v7 experiments and should
not be used to construct v8.

## 1. Prepare judge groups

Run from the repository root:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --dataset data/dataset_locomo.json \
  --baseline-dir data/locomo/MRAgent_baseline \
  --samples conv-26 conv-41 \
  --output data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz
```

Each group is one event under one memory-state variant. The natural state is
always present. By default, a matched counterfactual state is also generated,
using exact coverage, covering omission, Cue+Tag saturation, or a hard
distractor. Every event has exactly one natural and one counterfactual group.
The prepared v2 groups also contain exact pre-commit Cue existence, Cue degree,
and Cue+Tag edge statistics. Construction metadata and synthetic ids are removed
from the public judge payload.

Grounding uses the exact LoCoMo `origin` turn plus a two-turn context radius.
This supports pronoun resolution performed by rewrite while never exposing a
later conversation session.

The natural visible state is the top 20 candidate-relevant prior memories,
restored to chronological order. A counterfactual can contain one extra memory.
`state_summary.full_memory_count` retains the full-set size.
Change `--state-limit` if an ablation requires a different context size.

## 2. Smoke-test and run the judge

The command is resumable. Existing valid `group_id` values in the output are
skipped. Start with a small run:

```bash
python -m utility.build_write_lifecycle_data judge \
  --input data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --max-cases 10 \
  --workers 2
```

Inspect those ten rows, then resume without `--max-cases`:

```bash
python -m utility.build_write_lifecycle_data judge \
  --input data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error
```

Failed groups are written to `<output>.errors.jsonl`; a later invocation retries
them because they are absent from the valid output. Do not mix judge models in
one output file.

### 2a. Repair v2 labels with the paired v3 policy

The original v2 Judge called natural and counterfactual states independently.
That allowed the label policy to drift between datasets and occasionally let a
synthetic memory item change SOURCE grounding. Re-judge each unchanged proposal
as one natural--counterfactual pair before training again:

```bash
# Smoke test ten training pairs. Inspect the two output rows per pair first.
python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --max-pairs 10 \
  --workers 1

# Resume and finish all 2,326 training pairs.
python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error

# Apply the identical policy to all 1,139 conv-42 development pairs.
python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_42_judged_v2_deepseek.jsonl \
  --output data/utility/write_lifecycle/locomo_42_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error
```

The command is resumable at pair granularity. Run each full command again after
any failures; a complete verified output prints `pending_this_run=0`. Resume is
refused if the provider/model, policy hash, prompt hash, or pair payload hash no
longer matches. Validation also rejects:

- different SOURCE grounding scores across the two memory states;
- positive utility for an exact Cue--Tag--Content relation;
- positive utility for an exact Tag+Content duplicate;
- positive utility paired with zero utility factors or a reason saying that the
  proposal adds no marginal/retrieval value.

Finalize the repaired labels. The old complete judged files are independent
group inventories, so they can replace a missing original `groups_v2` file for
the completeness check:

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v3_paired_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_train_all_v3.jsonl \
  --all-train

python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_42_judged_v3_paired_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_42_judged_v2_deepseek.jsonl \
  --output data/utility/write_lifecycle/locomo_42_eval_v3.jsonl \
  --evaluation-only
```

The schema and the core seven-factor utility idea are unchanged. `v3` denotes a
stricter, paired annotation policy. Policy and payload fingerprints are retained
in finalized rows for provenance.

### 2b. Source-complete v4 data for multimodal turns

The v3 cross-conversation audit found that original LoCoMo turns containing an
image lost their supplied `blip_caption` when lifecycle SOURCE was built. The
rewrite proposal retained phrases such as `shared a photo of ...`, but the
evaluator received only dialogue text. V4 preserves the original caption as
SOURCE evidence, adds it as a separate encoder context item, and adds an exact
Tag+Content duplicate structural feature.

Prepare source-complete groups on AutoDL:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --dataset data/dataset_locomo.json \
  --baseline-dir data/locomo/MRAgent_baseline \
  --samples conv-26 conv-41 \
  --output data/utility/write_lifecycle/locomo_26_41_groups_v4.jsonl.gz

python -m utility.build_write_lifecycle_data prepare \
  --dataset data/dataset_locomo.json \
  --baseline-dir data/locomo/MRAgent_baseline \
  --samples conv-42 \
  --output data/utility/write_lifecycle/locomo_42_groups_v4.jsonl.gz
```

Seed judgments whose complete public payload is unchanged, then re-judge only
the image-source pairs. Hash comparison is exact; a changed SOURCE cannot be
silently copied. Start with ten changed training pairs:

```bash
python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_26_41_groups_v4.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v4_paired_deepseek.jsonl \
  --seed-from data/utility/write_lifecycle/locomo_26_41_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --max-pairs 10 \
  --workers 1
```

After inspection, resume training and development data:

```bash
python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_26_41_groups_v4.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_judged_v4_paired_deepseek.jsonl \
  --seed-from data/utility/write_lifecycle/locomo_26_41_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error

python -m utility.rejudge_write_lifecycle_pairs \
  --input data/utility/write_lifecycle/locomo_42_groups_v4.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_42_judged_v4_paired_deepseek.jsonl \
  --seed-from data/utility/write_lifecycle/locomo_42_judged_v3_paired_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error
```

Expected changed inventories are 643 training pairs and 298 `conv-42` pairs.
Repeat each command until `pending_this_run=0`. Finalize with state-aware label
weights so rare but valid saturation positives are not hidden by the aggregate
operation/label distribution:

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v4_paired_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups_v4.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_train_all_v4.jsonl \
  --all-train \
  --balance-mode operation-state-label

python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_42_judged_v4_paired_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_42_groups_v4.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_42_eval_v4.jsonl \
  --evaluation-only
```

V4 requires new embedding caches and tensor bundles because both the ordered
text inventory and structural dimension changed. Do not reuse v3 caches.

### 2c. Independent atomic-relation v5 features

V5 keeps the signed targets and seven factors but removes graph-count shortcuts
and Cue-outcome dependence. `WRITE_CUE` uses four exact topology states:

```text
CUE_ABSENT
CUE_PRESENT_TAG_ABSENT
CUE_TAG_PRESENT_NEW_CONTENT
EXACT_CUE_TAG_CONTENT
```

`WRITE_TAG_CONTENT` is judged and routed independently, with three states:

```text
TAG_ABSENT
TAG_PRESENT_NEW_CONTENT
EXACT_TAG_CONTENT
```

Neither route receives degree, edge, item-count, accepted-Cue-count, or
accepted-Cue-ratio features. The encoder computes maximum same-relation Content
cosine similarity with the configured embedding model. It can reuse cached
vectors by exact text even when the new inventory is reordered; copy an old
cache to the new output cache path first if the old artifact must be preserved.

Migrate an already finalized pair of JSONL files in place without changing
their factors, deltas, labels, splits, or weights:

```bash
python -m utility.migrate_write_lifecycle_atomic_relations \
  data/utility/write_lifecycle/locomo_26_41_train_all_v4.jsonl \
  data/utility/write_lifecycle/locomo_42_eval_v4.jsonl
```

Future prepare/re-judge/finalize runs produce the atomic schema directly. The
paired Judge policy treats Cue and Tag+Content as independent candidate
operations. Existing migrated v4 rows retain their original Judge provenance;
the migration never fabricates replacement LLM labels.

The following historical example predates strict validation-only selection.
Current runs require `split=validation` for development.

```bash
python -m utility.train_write_lifecycle \
  --data data/utility/write_lifecycle/locomo_26_41_train_all_v5.pt \
  --development-data data/utility/write_lifecycle/locomo_42_eval_v5.pt \
  --output result/utility/write_lifecycle_26_41_train_all_v5_atomic.pt \
  --epochs 16 \
  --batch-size 64 \
  --hidden-dim 384 \
  --heads 6 \
  --sign-weight 1 \
  --delta-weight 1 \
  --factor-weight 0.5 \
  --pair-weight 1 \
  --pair-direction-weight 0.25 \
  --pair-margin 0.05 \
  --sign-margin 0.10 \
  --uncertainty-band 0.10 \
  --lr-schedule cosine \
  --warmup-ratio 0.05 \
  --min-lr-ratio 0.10 \
  --device cuda \
  --save-predictions
```

Current `.best_development.pt` selection follows the WRITE evaluation policy above.

## 3. Finalize both graph-held-out folds

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_train_41_test_v2.jsonl \
  --test-sample conv-41

python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_41_train_26_test_v2.jsonl \
  --test-sample conv-26
```

The held-out graph is the test set. The final 20% of sessions in the training
graph form the chronological validation set. Training rows contain joint
operation/label inverse-frequency weights, so no Cue or minority-label records
need to be deleted. Validation and test retain their natural distributions.

If no validation or held-out evaluation is required, mix both samples into one
training set instead:

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged_v2_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_26_41_train_all_v2.jsonl \
  --all-train
```

`--all-train` marks every expanded row as `train` and creates no validation or
test rows. It is mutually exclusive with `--test-sample`.

The final JSONL includes:

- `operation`, `candidate`, and the pre-commit `memory_state`;
- all seven two-decimal `factor_scores` in a fixed `factor_vector` order;
- signed `delta_utility` and derived binary `label`;
- graph-held-out `split` and training-only balancing `sample_weight`.

## 4. Encode the mixed training set with OpenRouter

The lifecycle encoder stores every unique text embedding once and lets records
refer to the shared matrix by integer index. This avoids repeating 3,072-float
state vectors in every example.

```bash
export EMBEDDING_PROVIDER=openrouter
export OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-large

python -m utility.encode_write_lifecycle_data \
  --input data/utility/write_lifecycle/locomo_26_41_train_all_v2.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_train_all_v2.pt \
  --batch-size 64 \
  --weight-mode sqrt \
  --weight-cap 5 \
  --neighbor-k 8
```

The default cache path is `<output>.embeddings.pt`. It is updated every five
successful API batches, so rerunning the same command resumes rather than paying
to embed completed texts again. A cache is rejected if its provider/model or
ordered text inventory differs.

The encoder performs parameter-free operation routing:

- `WRITE_CUE`: Cue is the query; Tag and Content are candidate support.
- `WRITE_TAG_CONTENT`: Tag and Content are the query; accepted Cues are support.

For `WRITE_CUE`, the encoder ranks Cue strings from the candidate-relevant state
with the configured embedding model and supplies the Top-K neighbors together
with exact-match, occurrence, and same-Tag features. Exact full-graph Cue and
Cue+Tag existence remains a separate deterministic input.

Memory items and source turns remain separate sequences. No operation embedding
or operation text prefix is added. The raw inverse-frequency weights are square
rooted, capped at 5 before normalization, and normalized to mean one.

## 5. Train the shared multi-task model

```bash
python -m utility.train_write_lifecycle \
  --data data/utility/write_lifecycle/locomo_26_41_train_all_v2.pt \
  --output result/utility/write_lifecycle_26_41_train_all_v2.pt \
  --epochs 12 \
  --batch-size 64 \
  --hidden-dim 384 \
  --heads 6 \
  --sign-weight 1 \
  --delta-weight 1 \
  --factor-weight 0.5 \
  --pair-weight 1 \
  --pair-direction-weight 0.25 \
  --pair-margin 0.05 \
  --sign-margin 0.10 \
  --uncertainty-band 0.10 \
  --lr-schedule cosine \
  --warmup-ratio 0.05 \
  --min-lr-ratio 0.10 \
  --save-predictions
```

Both operation routes share the entire projection, attention stack, seven-factor
head, and signed-utility head. Operation selects the structured query/support
route but has no learned embedding. Training jointly optimizes a sign-margin
loss, signed utility Smooth L1, seven-factor Smooth L1, and paired
natural-counterfactual delta-change regression plus a direction-margin loss.
KEEP is always derived as
`delta_utility > 0`, so classification and signed utility cannot disagree at
inference. Near-zero nonzero targets receive proportionally weaker sign
supervision. Exact-zero targets retain a zero regression target and receive
only a one-sided boundary loss when incorrectly predicted above zero. The
default warmup and cosine decay reduce late-epoch decision-boundary oscillation.
The primary checkpoint is selected by training balanced accuracy, with separate
`.best_delta.pt` and `.last.pt` checkpoints also saved. With `--all-train`, all
of these remain in-sample criteria and no validation/test claim is made. Metrics
include negative recall, delta bias, per-state-variant results, pair direction
accuracy, and counterfactual sign-flip response.

## 6. Export predictions from an existing checkpoint

No retraining is required to obtain per-record diagnostics:

```bash
python -m utility.export_write_lifecycle_predictions \
  --data data/utility/write_lifecycle/locomo_26_41_train_all_v2.pt \
  --checkpoint result/utility/write_lifecycle_26_41_train_all_v2.pt \
  --output result/utility/write_lifecycle_26_41_train_all_v2.pt.predictions.jsonl \
  --batch-size 64
```

The exporter checks embedding model, input dimension, operation ids, and factor
order before loading the checkpoint. Each output row includes operation, state
variant, target/predicted factors, target/predicted signed utility, correctness,
and signed utility error. A compact metrics JSON is written beside it.

## 7. Cross-conversation checkpoint evaluation

`conv-42` was not used to train the current WRITE checkpoints, so it can measure
cross-conversation transfer. Because it has already informed earlier MRAgent
development, treat it as a development conversation rather than the untouched
final paper test set.

Prepare and judge it with exactly the same lifecycle definition and Judge used
for `conv-26` and `conv-41`:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --dataset data/dataset_locomo.json \
  --baseline-dir data/locomo/MRAgent_baseline \
  --samples conv-42 \
  --output data/utility/write_lifecycle/locomo_42_groups_v2.jsonl.gz

python -m utility.build_write_lifecycle_data judge \
  --input data/utility/write_lifecycle/locomo_42_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_42_judged_v2_deepseek.jsonl \
  --provider deepseek \
  --model deepseek-chat \
  --workers 2 \
  --continue-on-error
```

Finalize a pure test bundle. This mode assigns unit weights and cannot silently
mix the held-out records into training:

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_42_judged_v2_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_42_groups_v2.jsonl.gz \
  --output data/utility/write_lifecycle/locomo_42_eval_v2.jsonl \
  --evaluation-only

export EMBEDDING_PROVIDER=openrouter
export OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-large

python -m utility.encode_write_lifecycle_data \
  --input data/utility/write_lifecycle/locomo_42_eval_v2.jsonl \
  --output data/utility/write_lifecycle/locomo_42_eval_v2.pt \
  --batch-size 64 \
  --weight-mode none \
  --neighbor-k 8
```

Evaluate the primary, best-delta, and last checkpoints together:

```bash
python -m utility.evaluate_write_lifecycle_checkpoints \
  --data data/utility/write_lifecycle/locomo_42_eval_v2.pt \
  --checkpoints \
    result/utility/write_lifecycle_26_41_train_all_v2_pairdir_cosine.pt \
    result/utility/write_lifecycle_26_41_train_all_v2_pairdir_cosine.best_delta.pt \
    result/utility/write_lifecycle_26_41_train_all_v2_pairdir_cosine.last.pt \
  --training-samples conv-26 conv-41 \
  --expected-test-samples conv-42 \
  --output-dir result/utility/write_lifecycle_cross_conversation/conv-42 \
  --batch-size 64 \
  --device cuda
```

The evaluator refuses non-test bundles and declared train/test conversation
overlap. It reports per-operation, per-state, per-sample, pair-response, delta
and factor errors, critical-positive recall, and magnitude-weighted decision
regret. Ranking checkpoints on `conv-42` turns it into a development set; use
separate untouched conversations for the final generalization claim.
