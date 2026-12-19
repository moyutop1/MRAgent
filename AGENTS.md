# MRAgent project instructions

- At the beginning of a new conversation or task in this repository, read
  `PROJECT_MEMORY.md` completely before proposing changes or interpreting
  experiment results.
- Treat the decisions marked as settled in `PROJECT_MEMORY.md` as the project
  defaults. A newer explicit user instruction overrides them.
- Keep settled decisions, current implementation status, historical results,
  and future work distinct. Do not describe planned retrieval-side integration
  as already implemented.
- When a confirmed project-level decision or experiment result changes, update
  `PROJECT_MEMORY.md` as part of the same task when the user asks to maintain
  the project memory.
- Never write API keys, tokens, SSH credentials, or other secrets into project
  memory, source files, logs, commits, or responses.
- AutoDL is the main experiment host. Code needed by an AutoDL experiment must
  be committed and pushed after local verification; do not commit checkpoints,
  generated embeddings, API outputs, `.env`, or other secrets merely to move
  them between machines.

## Required experiment progression

Follow this sequence unless the user explicitly changes it. Keep completed
evidence separate from the next planned stage.

1. **Cross-conversation WRITE checkpoint evaluation.** Evaluate the current
   checkpoints trained on LoCoMo `conv-26` and `conv-41` against separately
   judged and encoded conversations. `conv-42` is the current development
   conversation because it has already influenced earlier system development;
   it is not an untouched final test conversation. Reject any train/test
   conversation overlap and report per-operation, per-class, per-state,
   pair-response, delta/factor error, critical-positive recall, and
   magnitude-weighted decision regret. Do not advance based only on aggregate
   accuracy.
2. **Unified WRITE+RETRIEVE supervision and joint training.** Begin only after
   the WRITE evaluator retains acceptable cross-conversation behavior. RETRIEVE
   must use the same signed delta, binary rule, seven factors, shared evaluator,
   and explicit parameter-free operation routing; do not weaken the settled
   lifecycle idea to improve a benchmark number.
3. **Joint-model generalization.** Test the jointly trained evaluator first
   across unseen conversations and then across an independent dataset. Preserve
   conversation/dataset-level separation and record all checkpoint, metrics,
   and prediction artifacts. A development set used for checkpoint selection is
   not a final test set.
4. **End-to-end final experiments.** Start only after the joint evaluator keeps
   its utility metrics across conversations and datasets. Compare WRITE-only,
   RETRIEVE-only, joint, ablated, and unchanged baseline systems under identical
   answer model, prompt, Judge, retrieval budget, and data scope.

Working cross-conversation acceptance targets are balanced accuracy at least
`0.85`, delta MAE at most `0.12`, critical-positive recall for
`delta_utility >= 0.30` at least `0.95`, and no severe collapse in an operation
or state variant. These are engineering gates, not published generalization
claims; show the complete metrics to the user before starting stage 2.

## Current WRITE atomic-operation semantics

- `WRITE_CUE` and `WRITE_CONTENT` are independent candidate operations
  against the same pre-commit retrieved Top-K state. Content must not consume Cue
  acceptance outcomes, counts, or ratios.
- The evaluator input is SOURCE/time, the candidate, and retrieved
  Cue--Tag--Content Top-K records. Categorical relation state is an auxiliary
  prediction target only; never feed its gold value or one-hot encoding into
  the model.
- Train, validation, and test must be split by whole conversation. Each train
  and test split must contain at least two conversations, with no overlap.
