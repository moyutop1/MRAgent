"""v1.10 auxiliary supervision on observed fit-only CONTENT transitions."""
from collections import Counter
import hashlib
import json
import random

import torch
from torch.nn import functional as F

from utility.write_lifecycle_data import read_jsonl

ROWS_SHA = "3389bfc304fb7694b6f741505cf2330d86945aa75235d868cbad3544cfef3d3a"
INDEX_SHA = "ab4c9182fd6cb3803dc491f0151c9d053176297b989a0cf049a6120d8f01bdb2"
COUNTS = {"SELECT_SELECT": 21, "SELECT_SKIP": 49, "SKIP_SKIP": 155}
WEIGHT = .10


def config():
    return dict(rows_sha256=ROWS_SHA, index_sha256=INDEX_SHA, weight=WEIGHT,
                transitions=COUNTS, states=2 * sum(COUNTS.values()), weighting="equal_transition_mean")


def load_pairs(folder, fit):
    path = folder / "fit.semantic.jsonl.gz"
    raw = (folder / "fit.pairs.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ROWS_SHA or hashlib.sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("Unexpected CONTENT pair release")
    index = json.loads(raw)
    rows = read_jsonl(path)
    if (index["source_sha256"] != ROWS_SHA or len(rows) != len(index["pairs"]) * 2
            or len(index["pairs"]) != sum(COUNTS.values())):
        raise ValueError("Incomplete CONTENT pair release")
    seen = {json.dumps(r["inputs"], sort_keys=True) for r in fit}
    kinds = []
    for i, ids in enumerate(index["pairs"]):
        a, b = rows[2*i:2*i+2]
        x, y = a["inputs"], b["inputs"]
        if (ids != [f"{r['group_id']}/{r['option']}" for r in (a, b)]
                or any(a[k] != b[k] for k in ("sample_id", "question_id", "operation"))
                or a["sample_id"] not in {"conv-30", "conv-43", "conv-44"}
                or a["operation"] != "RETRIEVE_CONTENT"
                or not (a["round"] == 0 < b["round"] and a["seq"] < b["seq"])
                or x["question"] != y["question"] or x["candidate"] != y["candidate"]
                or x["visible_evidence"] or x["explored_paths"] or not y["visible_evidence"]
                or any(t["content"] == x["candidate"]["content"] for t in y["visible_evidence"])):
            raise ValueError(f"Invalid CONTENT transition {ids}")
        for r in (a, b):
            token = json.dumps(r["inputs"], sort_keys=True)
            if token in seen or r["judgment"]["review_note"]:
                raise ValueError(f"Duplicate or unresolved CONTENT input {ids}")
            seen.add(token)
        kinds.append("_".join(r["judgment"]["action"] for r in (a, b)))
    if Counter(kinds) != COUNTS:
        raise ValueError("Unexpected transition mix")
    return rows, kinds


def schedule(kinds, seed, epoch, steps):
    """Visit each pair once. Across steps each transition class has weight 1/3."""
    order = list(range(len(kinds)))
    random.Random(f"content:{seed}:{epoch}").shuffle(order)
    counts = Counter(kinds)
    batches = [([], []) for _ in range(steps)]
    for n, i in enumerate(order):
        indices, weights = batches[n % steps]
        indices.extend((2*i, 2*i+1))
        weights.append(steps / (len(counts) * counts[kinds[i]]))
    return batches


def objective(pred, batch, weights):
    """Score each endpoint plus the signed after-minus-before utility difference."""
    delta, gold = pred["delta_utility"], batch["delta_target"]
    endpoint = (F.smooth_l1_loss(delta, gold, beta=.1, reduction="none")
                + .15 * F.binary_cross_entropy_with_logits(4 * pred["utility_logit"], batch["label"], reduction="none")
                + .2 * (pred["factor_scores"] - batch["factor_targets"]).square().mean(1)
                + .1 * F.cross_entropy(pred["relation_logits"], batch["relation_state_target"], reduction="none"))
    gap = F.smooth_l1_loss(delta[1::2] - delta[::2], gold[1::2] - gold[::2], beta=.1, reduction="none")
    return torch.dot(endpoint.reshape(-1, 2).mean(1) + gap, delta.new_tensor(weights))
