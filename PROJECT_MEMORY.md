# MRAgent lifecycle utility memory

Updated 2026-12-27. See AGENTS.md for invariants and
`utility/WRITE_LIFECYCLE_DATA.md` for commands. Keep this file concise.

Sync training code, launchers, tests and instructions through Git. Test
locally, commit and push, then pull on AutoDL. Transfer only the required
data separately. Do not bundle training code with data for upload.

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

### v9 B full seed 7 — numeric P0 passed, review focused on false DROPs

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
  relation predictions. With no Cue match, KEEP was 4,439/4,455 including
  1,269/1,284 gold DROPs. With neither Tag nor Content matched, KEEP was
  1,050/1,056 including 184/189 gold DROPs. Both conversations show
  near-constant KEEP in these states despite delta AUROCs .743 and .726
  respectively on pooled Natural rows. Audit within-state calibration and
  Judge consistency (e.g. conv-48:D15:20-1 ignores SOURCE image evidence).
- All 13 Natural critical misses had correct relation predictions. Existing
  Cue+Tag with new Content kept 12/19 critical Cues (42: 3/9, 48: 9/10).
  All seven retained Content. Existing Tag with new Content kept 276/282
  critical Contents, missing two reactions in 42 and four in 48 including
  yoga benefits and mindfulness status. Local validation_review_slices.csv
  and validation_critical_misses_natural.csv cover epoch 6 Natural rows.
- Train KEEP→DROP vs DROP→KEEP counts were 9,539:348 raw and 9,539:477
  sampled. Validation got both ends right on 3,367/3,782 downward and
  18/63 upward flips. Upward positive-end recovery was 55/63 (15/16
  critical). Predictions flipped on 1,730/8,279 unchanged deltas.
- Natural 3:1 regret .020704 beats keeping all (.039106) but trails Cue
  filtering alone (.019934) in both conversations. Content filtering saved
  8.56 negative mass and lost 6.42 positive mass. Only 1:1 favors full
  among the five reported ratios. Keep epoch 6 as a validation reference.
  Compare seed-7 control and endpoint, then seeds 17/27 on the same slices.
  Before freezing, prioritize the six lost critical Contents and the
  accessibility of the seven retained Contents with missed Cue links.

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

- User priority for WRITE: a false DROP is much more costly than a false
  KEEP. A high KEEP rate alone does not establish harmful collapse. Check
  lost facts and access paths, and track extra storage and retrieval noise
  separately. No new numeric cost ratio was specified.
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

## RETRIEVE candidate audit

- Use actual embedding search results for Candidate Memory. No online LLM
  routing or gold injection. Aim to miss no evidence, accepting broad pools.
  Validate candidate coverage before training utility admission. For a real
  conflict on the same fact, prefer the later grounded record at admission.
  Preserve timestamps and both versions in coarse search.
- On AutoDL run `python -u -m utility.audit_retrieve_recall` with the existing
  v9 BGE snapshot. Compare Content, bound Cue–Tag–Content and their deduplicated
  interleaving at equal node budgets. Outputs in `result/utility/retrieve_recall_v1`.
  Candidate ranks and node catalogs are separate from evaluation labels.
- Local inventory only, 390 validation questions (categories 1–4, report 5
  separately). Full natural proposals cover 601/603 origin references and
  388/390 complete questions. Static epoch 6 replay covers 596/603 and
  383/390. Two references are invalid (conv-42 D and D10:19). An origin
  miss need not imply a lost fact (conv-48 D7:20 appears in D7:19-1).
  These are coverage ceilings. Online QA remains unmeasured.
- AutoDL v1 rankings verified on categories 1–4. WRITE CTC top 100 covers
  453/603 references, 296/390 complete questions and 52/100 multi-origin
  questions. All three WRITE routes at K=1000 cover 593/603 and 380/390,
  missing three indexed references each (different sets). CTC needs K=1130
  for all 596 indexed references across banks of 1070 and 1178 nodes.
- Exploratory replay on the same validation rankings: keep the top half
  of WRITE CTC, expand one hop by shared case-folded Cue in seed order,
  break neighbor ties by CTC rank, backfill from CTC. At budget 100 this
  adds 43 and loses 26 references (470 hits, 307 complete). At 50 complete
  drops from 270 to 256. See local cue_expansion_{summary,review}.csv.
  90/2248 retained nodes have no retained Cue. Keep a direct access path
  when testing utility-guided traversal. No learned routing evaluated yet.

## RETRIEVE supervision design

- User decision 2026-12-27: hold all WRITE + RETRIEVE joint training,
  including pilots, until every pre-joint criterion passes. Stable
  marginal utility decisions with prior evidence are mandatory. Increase
  the fraction of history-bearing training groups substantially for both
  operations. Keep internal development at its original distribution.
  Report distinct groups separately from repeated training exposures.
  Check both operations, history and their intersections, calibration,
  relation behavior, seed stability and cross-conversation generalization
  before moving on. Missing evidence is pending. Retention of WRITE
  performance after joint training can only be tested in the joint stage.
- Separate RETRIEVE_EXPAND (visible Cue–Tag path before traversal) from
  RETRIEVE_CONTENT (returned evidence node). Keep unseen descendants out
  of EXPAND inputs. Offline route outcomes may inform supervision.
- Use whole-conversation splits. Within each training operation aim for
  one worthwhile natural action to two same-question constructed distractors
  from that conversation's original graph. Preserve actual links, node text
  and timestamps. Never invent triples or import another conversation's
  negatives. Sampling role is not a utility label or a same-action state flip.
  Leave validation untouched. User requests a matched 1:2 test set as well.
- Local pilot in result/utility/retrieve_pairs_pilot uses six train questions,
  6 natural and 12 constructed examples per operation. Manually curated
  first-step examples verified against baseline and v9, not LLM trajectories
  or final delta/factor labels. Route prompt scores are weak supervision.
- Built RETRIEVE v1 from the actual nine-conversation archive with
  `utility.build_retrieve_lifecycle_data`. Use the graph bundled with each
  trace cache, since older baseline IDs can refer to different content.
  Train 836 questions / 8,820 rows, test 314 / 3,558. Both operations have
  1:2 groups in each split. Category 5 excluded. Validation 48 reserved,
  42 absent from archive. Binary labels are weak, based on trace exposure
  and QA origins or teacher citations. Base files retain weak labels.
  See `utility/RETRIEVE_LIFECYCLE_DATA.md` for the sampling and audit fields.
- AutoDL RETRIEVE-only v1.1 seed 7, internal conv-47 (150 questions).
  Verified release hash, 16 epochs and all 1,374 exported predictions
  against train labels. Epoch 14 had the lowest operation-macro 3:1
  regret (.07176 vs .07828 admitting all). Pooled regret .06680 vs
  .07694, critical recall 325/342, MAE .24354. CONTENT improved (.05578
  vs .07397, 199/206 critical), EXPAND worsened (.08774 vs .08259,
  126/136). With history, only 9/15 critical were retained across 132
  candidates from 27 questions, regret .15432 vs .08023. All 17 critical
  misses predicted off_target. No epoch beat admit-all on both operations
  and the history slice together. Local epoch_review and critical_misses
  CSVs in result/utility/retrieve_v1_1. Internal reference only. For any
  joint comparison holding out conv-47, exclude it from WRITE training
  and initialization too. The v9 WRITE reference trained on conv-47.
- RETRIEVE history v1.2 local release in
  `data/utility/retrieve_lifecycle/history_v1_2/release/`. Per user,
  primary expansion uses real navigation events with new blind judgments.
  Resampling is a matched control only. No joint training. Fit 26/30/41/43/44
  only. Keep original conv-47 internal dev unchanged. Do not rotate this
  release into other folds without rebuilding their train-only expansion.
  Rechecked pre-round state, source, uniqueness and 125 Codex batch outputs
  for 523 new EXPAND and 762 new CONTENT triples (501 questions). One
  observed action and two graph alternatives per group. 27 review notes.
  Only 255/1,285 added groups contain a positive. History increases from
  666/7,446 to 4,521/11,301 fit rows. History critical positives 104 to
  209, but positive prevalence 34.38% to 12.41%. Check for excess SKIP.
  GPU performance and all progression gates remain to be verified.
- User prioritizes false DROP/SKIP over false KEEP in RETRIEVE too.
  Preserve historical positive prevalence. On the raw v1.2 history
  EXPAND fit slice, skipping all gives 91.19% accuracy and .07480 regret
  vs .10419 admitting all at 3:1, while missing all 49 critical paths.
  Always inspect critical recall and positive mass separately.
- Use the Git-tracked `utility/run_retrieve_v1_2_1_history.sh` and
  `utility/run_retrieve_v1_2_1_resample.sh` with the same v1.2
  `train.semantic.jsonl.gz`. See `utility/RETRIEVE_LIFECYCLE_DATA.md`.
  Each epoch includes 1,632 history rows out of
  4,080, with 561 positives (34.375%). Main keeps all 209 critical
  history rows and rotates complete groups without within-epoch repeats.
  Control repeats v1.1 history groups with matched operation and sign
  counts. Critical counts and conversation mix can differ. Original
  conv-47 unchanged. Both arms passed a synthetic-vector CPU epoch.
  68 updates/epoch vs 189 previously at batch 60. Added positive mass
  retention and 5:1/10:1 diagnostics. No new fixed cost ratio or GPU
  result. Joint training remains paused.
- RETRIEVE v1.3 (2026-12-27): rejudged the v1.2 training file in
  139 blind Codex batches using the archived graph for each trace.
  CONTENT sees only question, dated rewrite node and visible dated
  rewrites. EXPAND also sees explored paths and uses a Cue/Tag query.
  Return nodes are judge-only. Do not infer missing sibling facts or
  interpret this graph as a guarantee of future online rewrite output.
  594 second opinions, 118 disagreements or large gaps inspected.
  875 positive to SKIP and 436 SKIP to positive across 12,675 rows.
  Local data and audit files in data/utility/retrieve_lifecycle/semantic_v1_3/.
  See utility/RETRIEVE_LIFECYCLE_DATA.md for the pinned release and run command.
  Same 11,301 fit and 1,374 internal conv-47 IDs. Internal labels changed,
  formal validation and test untouched. Each epoch uses 1,488/3,720 history
  rows with 511 positives including all 249 critical positives. Verified
  16-epoch fit group coverage and a CPU smoke test with synthetic vectors.
  No GPU quality result yet. All gates including history-state performance
  must pass before joint training.
