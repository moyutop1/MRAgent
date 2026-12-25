# MRAgent lifecycle utility memory

Updated 2026-12-25. See AGENTS.md for invariants and
`utility/WRITE_LIFECYCLE_DATA.md` for commands. Keep this file concise.

## Decision model

One shared evaluator predicts signed marginal utility in [-1,1]. KEEP iff
delta > 0. Seven factors are grounding, context_alignment, marginal_gain,
non_redundancy, set_consistency, structural_coherence and cost_efficiency.
Grounding uses SOURCE only. Utility is conditional on the visible set.
A newer grounded fact takes precedence on conflict. MERGE and SUPERSEDE
remain future work.

WRITE runs after extraction/rewrite and before graph commit. WRITE_CUE
adds one Cue link. WRITE_CONTENT scores Tag+Content atomically. Both see
the same pre-commit Top-K (max 20). Inputs are SOURCE/time, candidate and
item-bound fields. Route operations without learned operation embeddings.
The 4 Cue and 5 Content relation states are auxiliary targets derived from
visible records. Never feed gold states, graph counts or accepted-Cue
outcomes. Keep semantic Cue-neighbor attention active. The legacy online
session scorer still runs earlier and has not been replaced by this model.

## Active experiment — v9

- Run `python -u -m utility.run_write_v9 --stage all --workers 2 --seeds 7`
  on AutoDL. The tracked release is the unlabelled
  `data/utility/write_lifecycle/locomo_mixed_groups_v9.jsonl.gz`.
  Runner verifies its SHA256. AutoDL reported one failed pair on resume.
  The reason validator now recognizes “no exact duplicate” without changing
  the Judge prompt or payload. Resume the existing JSONL. Completion,
  training and test results are unconfirmed.
- Keep `utility/locomo_write_lifecycle_split_v6.json` fixed. Train on
  conv-26/30/41/43/44/47, validate on 42/48, hold out 49/50. There are
  12,129 proposals, 24,258 groups and 143,460 projected operations
  (85,318 train, 27,772 validation, 30,370 test).
- Include the original speaker once before Cue ranking and scoring. The
  43 reviewed answers retain question anchors but use answer evidence and
  speaker. For conv-47:D31:3-1, John's D31:4 grounds the rewrite. Wait for
  the answer in streaming mode. History uses prior proposals, including
  ones a learned writer might reject.
- Compared with reviewed speaker preparation, train adds 783 omission
  slots. Of 1,562 targeted edits, 1,543 retain K using earlier nonmatches.
  Validation/test are unchanged from that preparation. Only 283 public
  pairs match v6. Reuse requires matching policy, prompt, provider, model
  and validated paired judgments. Never infer labels from edit type.
- Paired DeepSeek Judge, operation-label balancing, field-aware indexed
  bundles and the same AutoDL-local BAAI/bge-small-en-v1.5 snapshot for
  all splits and inference. Use a fresh v9 cache and checkpoints.
- Train B (field comparison, 384 hidden, 6 heads, 16 epochs, batch 64).
  Compare control (old difference loss), endpoint (adaptive two-endpoint
  flip loss), full (endpoint plus train-only pair sampling). Target about
  20 KEEP→DROP per DROP→KEEP operation flip. Keep every real pair and
  repeat reverse pairs only if scarce. Log actual raw and sampled counts.
  Use seed 7 first, then 17/27. Compare variants on the same v9 inputs.

## Evidence retained from earlier work

v1–v5 exposed shortcuts and train-only optimism. v6–v7 exposed
cross-conversation failure, flattened fields and disabled neighbors.
v8 restored field separation, stronger calibration and relation fusion.
All v8 seed-7 arms failed validation BA across 16 epochs.

| Arm | Epoch | BA | MAE | Critical recall | Relation accuracy | Both flip ends correct |
|---|---:|---:|---:|---:|---:|---:|
| A | 12 | .7456 | .1088 | .8330 | .6257 | .6686 |
| B field | 6 | .8418 | .0890 | .9805 | .9948 | .8522 |
| C field + frozen token matching | 6 | .8464 | .0897 | .9826 | .9938 | .8540 |

C peaked at BA .84884 in epoch 7. Its small advantage reversed at epoch
12. C missed 7/686 critical natural Content positives and kept 562/735
negatives despite correct relation predictions. Natural Content BA was
.6029 (B) and .6011 (C). Training natural Content was 63.16% positive but
received 88.55% positive nominal sign weight. Check within-state decisions.
Old train flips were 10,611 vs 242. C validation got 3,401/3,936 downward
and 26/77 upward pairs right. 409/586 failures met the old difference
margin. On unchanged targets C flipped 17.65%.

## Progression

Prioritize high-value retention and state response. WRITE gates remain
BA >= .85, delta MAE <= .12 and recall >= .95 at target >= .30, plus
manual review for operation/state collapse. The composite only ranks
checkpoints. Inspect both flip directions, unchanged targets, factors,
operations and conversations. Report |gold delta| regret with 3:1 missed
vs extra writes and 1/2/5:1 sensitivity. Evaluation costs do not change
labels or decisions. C natural 3:1 regret was .02364 vs .02228 with Cue
filtering alone and .03601 keeping all on fixed states.

Select by validation, then assess the frozen model on held-out data.
After WRITE passes, build RETRIEVE supervision. Cue–Tag–Content locates
candidates. The shared evaluator selects marginal evidence given the
question and current evidence, stopping when no positive gain remains.
Measure candidate recall@K and latency separately from selected precision,
context cost and QA. Validate joint generalization on unseen LoCoMo and
MemoryAgentBench conversations before controlled end-to-end ablations.
RETRIEVE joint training and end-to-end benefits remain unverified.
