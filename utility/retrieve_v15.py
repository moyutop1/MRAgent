"""RETRIEVE v1.5. Training losses and internal-development diagnostics only."""
from collections import Counter
from itertools import groupby

import torch
from torch.nn import functional as F

from utility.retrieve_history_pairs import selection_key as v14_key

RELATION_WEIGHTS = {"partial": 1.5, "bridge": 2.0}
RANK_WEIGHT = .15
RANK_SCALE = 4.
EXPAND_WEIGHT = .05
WINDOW = 3
STABILITY_WEIGHT = .25


def config():
    return dict(base="v1.4-A", relation_weights=RELATION_WEIGHTS, rank_weight=RANK_WEIGHT,
                rank_scale=RANK_SCALE, expand_weight=EXPAND_WEIGHT, window=WINDOW,
                stability_weight=STABILITY_WEIGHT)


def ordering_loss(delta, gold):
    """One term per positive/nonpositive pair within each intact state triple."""
    score = delta.reshape(-1, 3)
    positive = gold.reshape(-1, 3) > 0
    mask = positive[:, :, None] & ~positive[:, None, :]
    gap = score[:, :, None] - score[:, None, :]
    loss = F.softplus(-RANK_SCALE * gap) / RANK_SCALE
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def expand_loss(delta, gold, is_expand):
    """Correct the highest-scoring false admission in each EXPAND triple."""
    negative = (gold <= 0) & is_expand
    score = delta.masked_fill(~negative, -1.).reshape(-1, 3)
    excess = F.relu(score.amax(dim=1))
    support = negative.reshape(-1, 3).any(dim=1)
    return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=.1,
                            reduction="sum") / support.sum().clamp_min(1)


def diagnostics(rows, relations):
    """Rank ties get half credit. Keep the support for every reported rate."""
    gold = Counter(r["gold_relation"] for r in rows)
    predicted = Counter(r["relation"] for r in rows)
    correct = Counter(r["relation"] for r in rows if r["gold_relation"] == r["relation"])
    wins = ties = pairs = 0
    for _, group in groupby(rows, key=lambda r: r["case_id"].rsplit("/", 1)[0]):
        triple = list(group)
        if len(triple) != 3:
            raise ValueError("Expected a complete decision triple")
        positives = [r["pred"] for r in triple if r["gold"] > 0]
        negatives = [r["pred"] for r in triple if r["gold"] <= 0]
        for p in positives:
            for n in negatives:
                pairs += 1
                wins += p > n
                ties += p == n
    negatives = [r for r in rows if r["gold"] <= 0]
    fp = sum(r["pred"] > 0 for r in negatives)
    return dict(rank_pairs=pairs, rank_wins=wins, rank_ties=ties,
                rank_accuracy=(wins + .5 * ties) / pairs if pairs else None,
                negatives=len(negatives), false_admit_rate=fp / len(negatives) if negatives else None,
                relations={k: dict(gold=gold[k], predicted=predicted[k], correct=correct[k],
                                   recall=correct[k] / gold[k] if gold[k] else None)
                           for k in relations})


def selection(stats, ops, previous):
    """Prioritize the unchanged four-slice gate, then guard against one-off peaks."""
    slices = [stats[f"{state}_{op}"] for state in ("initial", "history") for op in ops]
    old = v14_key(stats, ops)
    passed = not old[0]
    # Saturate at the gate to avoid rewarding indiscriminate admission.
    floor = min(.95, *(min(s["critical_recall"] or 0., s["positive_retention"] or 0.)
                       for s in slices))
    recent = previous[-(WINDOW - 1):]
    window_floor = min([floor] + [p["floor"] for p in recent])
    stable_floor = (1 - STABILITY_WEIGHT) * floor + STABILITY_WEIGHT * window_floor
    streak = 0
    for ok in [passed] + [p["passed"] for p in reversed(recent)]:
        if not ok:
            break
        streak += 1
    worst_excess = max(s["regret_3_to_1"] - s["admit_all_regret"] for s in slices)
    key = (not passed, -streak, -stable_floor, worst_excess, *old[1:])
    return dict(passed=passed, consecutive_passes=streak, floor=floor,
                window_floor=window_floor, stable_floor=stable_floor,
                worst_regret_excess=worst_excess, key=key, v14_key=old)
