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
- The approved v9 release is the unlabelled prepared JSONL.gz only. Verify
  its checksum before judging. Keep generated labels and PT files local.
- Preserve unrelated user changes in a dirty worktree.

## Current WRITE invariants

- `WRITE_CUE` and `WRITE_CONTENT` are independent operations against the same
  pre-commit retrieved Top-K state.
- Runtime inputs are SOURCE/time, candidate, and retrieved Cue--Tag--Content
  records only.
- Score after extraction and before commit. Deduplicate the source speaker
  into proposed Cues before retrieval. For reviewed merged answers preserve
  the question anchor but use the answer as SOURCE and speaker.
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
- Field-aware train/validation/test bundles and final online inference must
  use the same AutoDL-local `BAAI/bge-small-en-v1.5` snapshot. Resolve it beneath
  `/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5`;
  do not reuse OpenRouter/OpenAI caches or mix embedding models across stages.

## Required progression

1. Run v9 via `utility.run_write_v9` using paired judgments, operation-label
   balancing, field comparison B and the local BGE snapshot. Verify payload,
   policy, provider and model before reusing any judgments. Restrict targeted
   omissions and pair resampling to train. Aim for about 20 KEEP→DROP per
   DROP→KEEP operation pair without suppressing genuine reverse flips.
   Report raw and sampled counts. Never force labels or reverse pair roles.
2. Check validation P0, review high-value misses per conversation and rule
   out severe operation or relation-state collapse. Freeze the selection
   before held-out evaluation. Advance only after these checks pass.
3. Use Cue--Tag--Content to locate candidate evidence. Evaluate each retrieved
   node's marginal utility given the question and already selected evidence.
   Construct RETRIEVE supervision with the same delta rule and seven factors,
   then jointly train the shared evaluator.
4. Test joint generalization across unseen conversations in LoCoMo and
   MemoryAgentBench.
5. Only then run end-to-end baseline, WRITE-only, RETRIEVE-only, joint and
   ablation experiments under identical answer model, prompt, Judge, data and
   retrieval budget.

## WRITE evaluation (write-retention-v1)

- P0 numeric checks use overall critical recall and separate Natural Cue
  and Content critical recalls >= .95 (gold delta >= .30), Natural positive
  utility retention >= .95, overall delta MAE <= .12, and Natural 3:1 regret
  strictly below keeping all. Missing required support cannot pass.
  `development_gate_pass` covers these numeric checks only. Manual review
  of conversation, operation and relation slices is mandatory.
- Among eligible validation epochs minimize Natural 3:1 regret. Break ties
  by higher macro both-endpoint flip accuracy, BA, then worst conversation
  Natural critical recall. Preserve the earlier exact tie. Keep test out.
- P1 diagnostics only: BA >= .85, relation accuracy >= .95, KEEP→DROP
  both-endpoint accuracy >= .80, DROP→KEEP recovery >= .85, false flips on
  unchanged deltas <= .10. Track reverse both-endpoint accuracy and Natural
  Content BA. Record support, compare 1/2/3/5/10:1 missed vs extra value
  and keep-all/keep-all-Content baselines. Costs never change action labels.
- P2 measures graph size, redundancy, recall@K, latency, selected evidence
  precision/recall, token cost and QA downstream. Static WRITE metrics
  cannot establish them. See `utility/write_lifecycle_policy.py`.
