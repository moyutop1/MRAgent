"""Auxiliary RETRIEVE supervision from reviewed pairs of observed decisions."""
from collections import defaultdict
import hashlib
import json
import random

from torch.nn import functional as F

from utility.retrieve_positive_mix import FIT

# The review index contains fit case IDs only. Keep labels and source text local.
INDEX_SHA = "4e483567141bc6e492408f07852f17cfbe95de5dcedb71a623399fddd8193d46"
MARGIN = .02
MARGIN_WEIGHT = .05
PAIR_WEIGHT = .10


def load_index(path, rows, source_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("Unexpected v1.4 review index")
    info = json.loads(raw)
    if info["source_sha256"] != source_sha:
        raise ValueError("Different training release")
    fit = [r for r in rows if r["sample_id"] in FIT]
    by_id = {f"{r['group_id']}/{r['option']}": i for i, r in enumerate(fit)}
    if len(by_id) != len(fit):
        raise ValueError("Duplicate case IDs")

    def resolve(case):
        if case not in by_id:
            raise ValueError("Unverified or non-fit case")
        return by_id[case]

    critical = set(info["history_critical"])
    if len(critical) != len(info["history_critical"]) or not critical:
        raise ValueError("Missing or repeated critical IDs")
    for case in critical:
        r = fit[resolve(case)]
        if not r["inputs"]["visible_evidence"] or r["judgment"]["delta_utility"] < .30:
            raise ValueError("Invalid history margin target")
    pools = defaultdict(list)
    used = set()
    for left, right in info["pairs"]:
        i, j = resolve(left), resolve(right)
        a, b = fit[i], fit[j]
        x, y = a["inputs"], b["inputs"]
        if (any(a[k] != b[k] for k in ("sample_id", "question_id", "operation"))
                or x["question"] != y["question"] or x["candidate"] != y["candidate"]
                or x["visible_evidence"] or x["explored_paths"] or not y["visible_evidence"]
                or not (a["round"] == 0 < b["round"] and a["seq"] < b["seq"])
                or a["judgment"]["delta_utility"] <= 0 or (i, j) in used):
            raise ValueError("Invalid observed history pair")
        used.add((i, j))
        kind = "retain" if b["judgment"]["delta_utility"] > 0 else "skip"
        pools[a["operation"], kind].append((i, j))
    for op in ("RETRIEVE_CONTENT", "RETRIEVE_EXPAND"):
        if not all(pools[op, k] for k in ("retain", "skip")):
            raise ValueError(f"Missing transition support for {op}")
    return critical, dict(pools)


def pair_epoch(pools, seed, epoch):
    """Match transition counts per operation, rotating without replacement."""
    selected = []
    counts = {}
    for (op, kind), pairs in sorted(pools.items()):
        pool = list(pairs)
        random.Random(f"history:{seed}:{op}:{kind}").shuffle(pool)
        n = min(len(pools[op, k]) for k in ("retain", "skip"))
        start = (epoch - 1) * n
        selected.extend(pool[t % len(pool)] for t in range(start, start + n))
        counts[f"{op}_{kind}"] = dict(available=len(pool), sampled=n)
    random.Random(f"history:{seed}:{epoch}").shuffle(selected)
    return selected, counts


def margin_loss(delta, mask):
    # No change to signed targets or to the delta > 0 action rule.
    return (F.relu(MARGIN - delta) * mask).sum() / mask.sum().clamp_min(1)


def difference_loss(delta, target):
    # Adjacent entries are pre/post observations of the very same candidate.
    residual = (delta - target).reshape(-1, 2)
    return F.smooth_l1_loss(residual[:, 1], residual[:, 0], beta=.1)


def selection_key(stats, ops):
    # A diagnostic checkpoint is still saved when no epoch is eligible.
    slices = [stats[f"{state}_{op}"] for state in ("initial", "history") for op in ops]
    eligible = all((s["critical_recall"] or 0) >= .95
                   and (s["positive_retention"] or 0) >= .95
                   and s["regret_3_to_1"] < s["admit_all_regret"] for s in slices)
    return (not eligible, sum(stats[op]["regret_3_to_1"] for op in ops) / len(ops),
            stats["overall"]["mae"])
