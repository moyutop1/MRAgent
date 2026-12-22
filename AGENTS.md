# MRAgent repository instructions

## Start here

- Read `PROJECT_MEMORY.md` completely at the start of each task.
- Treat its settled decisions as defaults; newer explicit user instructions
  override them.
- Keep implemented behavior, historical evidence, active experiments, and
  future plans distinct. Do not describe RETRIEVE joint training as complete.
- Update `PROJECT_MEMORY.md` when a confirmed project decision, dataset state,
  or experiment result changes and project memory is in scope.

## Safety and synchronization

- Never expose or commit API keys, tokens, `.env`, credentials, or secrets.
- Do not commit generated graphs, judged API outputs, embeddings, tensor
  bundles, checkpoints, or results merely to transfer machines.
- AutoDL is the main training host. Test experiment code locally, then commit
  and push it so AutoDL can synchronize through Git.
- Preserve unrelated user changes in a dirty worktree.

## Current WRITE invariants

- `WRITE_CUE` and `WRITE_CONTENT` are independent operations against the same
  pre-commit retrieved Top-K state.
- Runtime inputs are SOURCE/time, candidate, and retrieved Cue--Tag--Content
  records only.
- Encode visible Cue, Tag, and Content as separate fields while preserving
  memory-item binding. Semantic Cue-neighbor attention must remain active even
  when numeric structural features are absent.
- Gold relation state is an auxiliary target/output, never an input or one-hot
  feature. Exclude graph counts, degrees, accepted-Cue statistics, and other
  full-graph oracle shortcuts.
- Output signed `delta_utility`, seven common factors, and relation-state
  logits. Derive action only as `KEEP iff delta_utility > 0`.
- Use explicit parameter-free operation routing and shared learned parameters;
  do not add an operation embedding or operation-specific utility semantics.
- Preserve natural/counterfactual pair supervision and SOURCE-only grounding.
- Split train/validation/test by whole conversation. Each train and test split
  must contain at least two conversations with no overlap. Validation selects
  checkpoints; untouched test never does.
- V8 field-aware train/validation/test bundles and final online inference must
  use the same AutoDL-local `BAAI/bge-small-en-v1.5` snapshot. Resolve it beneath
  `/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5`;
  do not reuse OpenRouter/OpenAI caches or mix embedding models across stages.

## Required progression

1. Re-finalize the unchanged v6 judgments with operation-label balancing and
   re-encode them as v8 field-aware BGE-small bundles,
   then run WRITE training, validation selection, and held-out evaluation.
2. Advance only if WRITE satisfies the engineering gates without an operation
   or state collapse.
3. Construct RETRIEVE supervision with the same delta rule and seven factors,
   then jointly train the shared evaluator.
4. Test joint generalization across unseen conversations in LoCoMo and
   MemoryAgentBench.
5. Only then run end-to-end baseline, WRITE-only, RETRIEVE-only, joint and
   ablation experiments under identical answer model, prompt, Judge, data and
   retrieval budget.

Working WRITE gates: balanced accuracy >= `0.85`, delta MAE <= `0.12`, recall
>= `0.95` for targets with `delta_utility >= 0.30`, and no severe
per-operation/per-relation-state collapse. Always inspect pair response,
critical recall and magnitude-weighted decision regret, not aggregate accuracy
alone. The development selection composite is only a ranking aid: an increase
must not be described as improvement if it hides a material critical-recall
decline, and it never substitutes for reporting every gate separately.
