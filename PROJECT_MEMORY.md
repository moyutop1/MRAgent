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

- AutoDL completed v9 judging after the final retry and trained B full
  seed 7. Local checks verified the tracked unlabelled release
  `data/utility/write_lifecycle/locomo_mixed_groups_v9.jsonl.gz` against
  the runner SHA256, all prepared groups, paired judgments and metadata,
  and all validation targets against the exported predictions.
- Keep `utility/locomo_write_lifecycle_split_v6.json` fixed. Train on
  conv-26/30/41/43/44/47, validate on 42/48, hold out 49/50. There are
  12,129 proposals, 24,258 groups and 143,460 verified operations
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

### v9 B full seed 7 — numeric P0 passed on replay, manual review pending

- Original BA gate failed. Replaying write-retention-v1 on the fixed
  validation set passes epochs 2–8, 10 and 11. Epoch 6 still wins with
  Natural positive utility retention .98344, Cue critical recall 1126/1133
  and Content 707/713. Critical misses were 8/840 in conv-42 and 5/1006
  in conv-48. The original files keep their historical verdict. BA .83827,
  delta MAE .09006, critical recall 2,388/2,434 (.9811) and relation
  accuracy .9955. Peak BA .84779 at epoch 8 cost natural Content critical
  recall (707/713 to 682/713). Test was encoded and remains unscored.
- Natural BA .7604 vs counterfactual .8689. Natural Content BA .5833,
  KEEP rate .9285. All 580/715 negatives incorrectly kept had correct
  relation predictions. With no Cue match, 1,269/1,284 natural negatives
  were kept. Prioritize discrimination within these states.
- Train KEEP→DROP vs DROP→KEEP counts were 9,539:348 raw and 9,539:477
  sampled. Validation got both ends right on 3,367/3,782 downward and
  18/63 upward flips. Upward positive-end recovery was 55/63 (15/16
  critical). Predictions flipped on 1,730/8,279 unchanged deltas.
- Natural 3:1 regret .020704 beats keeping all (.039106) but trails Cue
  filtering alone (.019934). Compare seed-7 control and endpoint, then
  seeds 17/27. Review state collapse before held-out evaluation.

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

## Evaluation and progression (write-retention-v1)

- P0 requires recall >= .95 for gold delta >= .30 overall and separately
  for Natural Cue and Content, Natural retained positive delta mass >= .95,
  overall delta MAE <= .12 and Natural 3:1 regret below keeping all.
  `development_gate_pass` reports numeric eligibility only. Review critical
  misses per conversation and operation/relation collapse manually.
- Minimize Natural 3:1 regret among eligible validation epochs. Ties favor
  macro both-endpoint flip accuracy, BA, then the worst conversation's
  Natural critical recall. Keep the earlier exact tie. Compare 1/2/5/10:1
  sensitivity and Cue-only filtering. No cost multiplier enters training.
- P1 targets are diagnostic. BA >= .85, relation accuracy >= .95, downward
  both-endpoint accuracy >= .80, upward recovery >= .85, unchanged-delta
  false flip rate <= .10. Track upward both-endpoint accuracy and Natural
  Content BA separately. See `utility/write_lifecycle_policy.py`.

Select by validation, then assess the frozen model on held-out data.
After WRITE passes, build RETRIEVE supervision. Cue–Tag–Content locates
candidates. The shared evaluator selects marginal evidence given the
question and current evidence, stopping when no positive gain remains.
P2 covers graph size, redundancy, candidate recall@K, latency, selected
precision/recall, token cost and QA. Validate generalization on unseen LoCoMo and
MemoryAgentBench conversations before controlled end-to-end ablations.
RETRIEVE joint training and end-to-end benefits remain unverified.
