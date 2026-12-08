# MRAgent with unified set-conditioned utility

This implementation keeps MRAgent's Cue–Tag, Topic, and Personal memory
structure, but uses one learned marginal-utility estimator for both memory
writing and retrieval.

## Mechanism

### WRITE

Each raw session is evaluated once before rewriting:

```text
U(raw session | retained sessions, WRITE)
  -> DROP
  -> KEEP -> one session rewrite -> keywords/topics/personal memory -> store
```

There is no utility decision after rewriting.

### RETRIEVE

The original coarse routing context contains only:

- `keys_candidates`: question Cue–Tag pairs;
- `similar_topic`: the eight closest Topic summaries.

`key_sentences` and `key_tag_sentences` are not used. Person–Aspect routes are
enumerated once from people recalled in the question. Every fixed route is
expanded exactly once through:

- `edges_by_tag(Cue, Tag)`;
- `query_topic_events(Topic)`;
- `query_personal_aspect(Person, Aspect)`.

All returned Content nodes form one fixed candidate set. Accepted nodes do not
create new routes. There is no second retrieval, pruning, context tool, time
tool, or keyword-expansion tool.

For every candidate, the estimator sees the question, the current selected
Content set, all recalled Cue–Tag pairs, all recalled Topic summaries, and the
candidate/current-set time fields.

## Utility model

`utility/model.py` implements four attention blocks:

1. two self-attention blocks over the current set;
2. candidate-to-set cross attention;
3. candidate-to-context cross attention.

The default hidden size is 384 with six heads. The same parameters serve WRITE
and RETRIEVE; a learned operation embedding distinguishes them.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Build LoCoMo training data

### Sample 42 from baseline caches

The builder consumes the baseline rewrite/keyword caches for retrieval and the
reviewed WRITE decision dump for WRITE supervision; no other run logs are
required. It regenerates embeddings, reconstructs the MRAgent graph, extracts
question cues, expands every fixed route, and creates both a human-readable
JSONL file and the tensor dataset. Category 5 is excluded by default, leaving
the same 199 questions used by the retrieval experiments.

```bash
python -m utility.build_sample42_data \
  --dataset data/dataset_locomo.json \
  --baseline_dir data/locomo/MRAgent_baseline \
  --decision_dir utility/locomo/conv-42 \
  --sample conv-42 \
  --exclude_categories 5 \
  --write_target_drops 155 \
  --contradiction_keeps 40 \
  --output_dir data/utility/sample42

python -m utility.train \
  --data data/utility/sample42/conv-42_set_utility.pt \
  --output checkpoints/sample42_set_utility.pt \
  --hidden_dim 384 --heads 6 --epochs 12 --accumulate 16 \
  --task joint --rank_weight 1.0
```

RETRIEVE examples from the same question and selection stage are trained as a
candidate group. Every stage contains all remaining gold candidates and all
negative candidates, matching the candidate pool seen by greedy online
retrieval. Once every gold candidate has been selected, an all-negative
terminal group teaches the model to stop. The objective combines
class-balanced binary loss with a multi-positive listwise ranking loss, while
joint mode gives WRITE and RETRIEVE equal weight per optimization step.

Re-run `utility.build_sample42_data` after pulling changes to regenerate the
`.pt` and metadata files with this group schema. `--negative_ratio` is retained
only for command compatibility and is ignored. To fine-tune an existing
normalized checkpoint only for retrieval, pass `--task retrieve` with
`--init_checkpoint <checkpoint>` and write the result to a new checkpoint path.
Checkpoint selection prioritizes validation retrieval Top-1, then group-level
keep/stop accuracy, AUC, and balanced accuracy. Retrieval loss gives positive
and hard-negative candidates equal weight within each group instead of using a
record-level positive class weight. `--hard_negative_k` controls how many
highest-scoring negatives receive pointwise and pairwise gradients, and
`--rank_margin` applies to every remaining positive candidate rather than only
the easiest positive.

The validation split calibrates the retrieval threshold from group-level greedy
decisions: non-terminal groups must select a positive candidate and terminal
groups must stop. Leave `RETRIEVE_THRESHOLD` unset to use it during inference.
Every training run automatically writes `<checkpoint>.history.jsonl`,
`<checkpoint>.metrics.json`, and `<checkpoint>.predictions.jsonl`, so console
redirection is optional.

### Zero-shot GS1 retrieval utility experiment

GS1 requires PyTorch 2.9.1 and Transformers 5.3.0, while the main MRAgent
environment intentionally uses Transformers 4.x. Keep GS1 in its own official
environment:

```bash
cd ..
git clone https://github.com/bigai-nlco/GS1.git
cd GS1
python -m pip install uv
uv sync --locked --extra cuda
cd ../MRAgent
```

Evaluate the open GS1 decision head directly on the existing RETRIEVE metadata.
The run is resumable, calibrates one threshold on validation, and reports test
classification metrics plus candidate-group Top-1 accuracy:

```bash
../GS1/.venv/bin/python -m utility.evaluate_gs1 \
  --metadata data/utility/sample42/conv-42_utility_examples.jsonl \
  --output result/utility/conv-42_gs1-2b_retrieve.jsonl \
  --model bigai/GS1-2B \
  --device cuda:0 \
  --precision bf16
```

`GS1-2B` is the safe default for a 24 GB RTX 4090. `GS1-4B` has higher public
retrieval/classification scores but is close to the card's 24 GB allocation
boundary, so try it only after the 2B pipeline succeeds. The evaluator never
places `label`, `gold_evidence`, or gold origins in the GS1 state.

The builder caches question-key extraction in
`data/utility/sample42/conv-42_question_keys.jsonl`, so an interrupted run
resumes without repeating completed LLM calls. Fixed route results are likewise
cached in `conv-42_fixed_candidates.jsonl`. Questions are stratified by category
into 70% train, 15% validation, and 15% test partitions. All candidates from one
question stay in the same partition.

WRITE supervision comes from the reviewed `session_*_write_decisions.jsonl`
files. The default sample-42 build preserves all 1,130 KEEP records and 35
natural DROP records, then adds 120 counterfactual DROP records to reach 155:
40 exact repeats, 40 semantic rewrites, and 40 fused memories that fully cover
the candidate. Forty existing KEEP records are also changed in place to include
an older conflicting memory, training the model to retain newer corrections
without changing the KEEP count. Counterfactual records remain in the training
partition and carry `counterfactual_type` and `counterfactual_of` metadata.

### General LoCoMo construction

First dump fixed retrieval candidates. Candidate-dump mode keeps every raw
session only to construct the supervised training corpus; normal runs always
apply WRITE utility.

```bash
python run.py \
  --data locomo --model deepseek-pro --file utility_candidates \
  --dump_candidates
```

The corrected conv-26/conv-41 candidate files are node-only: RETRIEVE embeds
only the question, candidate `content`, and `conversation_time`. Questions are
stratified by sample/category into 70% train, 15% validation, and 15% test.
Every greedy stage contains all remaining gold nodes. Training retains the 32
negatives with highest question similarity, while validation/test retain the
complete negative pool. The final all-negative group teaches the selector to
stop.

```bash
python -m utility.build_locomo_data \
  --candidate_results \
    result/utility/locomo/conv-26_result_deepseek-pro_utility_candidates_s26_set_utility_retrieval_candidates.jsonl \
    result/utility/locomo/conv-41_result_deepseek-pro_utility_candidates_s41_set_utility_retrieval_candidates.jsonl \
  --output data/utility/locomo_26_41_retrieve_node_only.pt \
  --train_negative_k 32 \
  --seed 7
```

Train the four-block model:

```bash
python -m utility.train \
  --data data/utility/locomo_26_41_retrieve_node_only.pt \
  --output result/utility/locomo_26_41_retrieve_node_only_v1.pt \
  --task retrieve \
  --hidden_dim 384 --heads 6 --dropout 0.1 \
  --epochs 20 --lr 1e-4 --weight_decay 1e-3 --accumulate 16 \
  --rank_weight 1.0 --hard_negative_k 32 --rank_margin 1.0 \
  --nonterminal_repeat 2 \
  --seed 7
```

## Run

```bash
python run.py \
  --data locomo --model deepseek-pro --file set_utility \
  --utility_checkpoint checkpoints/set_utility.pt \
  --workers 8
```

Retrieval-only evaluation uses the same WRITE and RETRIEVE utility path:

```bash
python run.py \
  --data locomo --model deepseek-pro --file set_utility \
  --utility_checkpoint checkpoints/set_utility.pt \
  --retrieval_only

python eval/evaluate_set_retrieval.py \
  "result/locomo/*_set_utility_retrieval.jsonl"
```

## Tests

```bash
python -m unittest tests.test_set_utility_pipeline -v
```
