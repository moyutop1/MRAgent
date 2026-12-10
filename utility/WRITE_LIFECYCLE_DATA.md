# Lifecycle WRITE data pipeline

This pipeline builds two WRITE operation types from the MRAgent baseline logs:

- `WRITE_CUE`: add one Cue relation to the proposed `(Tag, Content)` package.
- `WRITE_TAG_CONTENT`: commit Tag+Content atomically, conditioned on the Cue
  relations accepted in the same judge response.

Both operations receive the same seven factor scores and a signed marginal
utility. The operation name is structured routing metadata; it is not text and
does not require an operation embedding.

## 1. Prepare judge groups

Run from the repository root:

```bash
python -m utility.build_write_lifecycle_data prepare \
  --dataset data/dataset_locomo.json \
  --baseline-dir data/locomo/MRAgent_baseline \
  --samples conv-26 conv-41 \
  --output data/utility/write_lifecycle/locomo_26_41_groups.jsonl
```

Each group is one event under one memory-state variant. The natural state is
always present. By default, a matched counterfactual state is also generated,
giving an initial 50% natural / 20% omission / 20% contamination / 10% swap
target mix. Early empty states can fall back to contamination, and the actual
mix is printed and recorded. Model-rollout states must be added after training
the first model; they cannot be generated honestly at bootstrap time.

Grounding uses the exact LoCoMo `origin` turn plus a two-turn context radius.
This supports pronoun resolution performed by rewrite while never exposing a
later conversation session.

The natural visible state is the top 20 candidate-relevant prior memories,
restored to chronological order. A contamination state can contain one extra
prior distractor. `state_summary.full_memory_count` retains the full-set size.
Change `--state-limit` if an ablation requires a different context size.

## 2. Smoke-test and run the judge

The command is resumable. Existing valid `group_id` values in the output are
skipped. Start with a small run:

```bash
python -m utility.build_write_lifecycle_data judge \
  --input data/utility/write_lifecycle/locomo_26_41_groups.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_judged.jsonl \
  --provider openrouter \
  --model openai/gpt-4o-mini \
  --max-cases 10 \
  --workers 2
```

Inspect those ten rows, then resume without `--max-cases`:

```bash
python -m utility.build_write_lifecycle_data judge \
  --input data/utility/write_lifecycle/locomo_26_41_groups.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_judged.jsonl \
  --provider openrouter \
  --model openai/gpt-4o-mini \
  --workers 8 \
  --continue-on-error
```

Failed groups are written to `<output>.errors.jsonl`; a later invocation retries
them because they are absent from the valid output. Do not mix judge models in
one output file.

## 3. Finalize both graph-held-out folds

```bash
python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups.jsonl \
  --output data/utility/write_lifecycle/locomo_26_train_41_test.jsonl \
  --test-sample conv-41

python -m utility.build_write_lifecycle_data finalize \
  --input data/utility/write_lifecycle/locomo_26_41_judged.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups.jsonl \
  --output data/utility/write_lifecycle/locomo_41_train_26_test.jsonl \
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
  --input data/utility/write_lifecycle/locomo_26_41_judged_deepseek.jsonl \
  --prepared-input data/utility/write_lifecycle/locomo_26_41_groups.jsonl \
  --output data/utility/write_lifecycle/locomo_26_41_train_all.jsonl \
  --all-train
```

`--all-train` marks every expanded row as `train` and creates no validation or
test rows. It is mutually exclusive with `--test-sample`.

The final JSONL includes:

- `operation`, `candidate`, and the pre-commit `memory_state`;
- all seven two-decimal `factor_scores` in a fixed `factor_vector` order;
- signed `delta_utility` and derived binary `label`;
- graph-held-out `split` and training-only balancing `sample_weight`.
