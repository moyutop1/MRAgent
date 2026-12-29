"""RETRIEVE-only utility input ablations on the same pre-decision evidence."""
from collections import Counter


HEADS = {
    "A": "latent_factors",
    "B": "latent_factors_relations",
    "C": "factors_relations",
}


def restore_content_paths(rows, history):
    """Join two verified releases. Only prior-round Cue/Tag pairs become new inputs."""
    fields = ("sample_id", "question_id", "group_id", "option", "operation", "round", "seq")
    counts = Counter()
    for row, prior in zip(rows, history, strict=True):
        x, old = row["inputs"], prior["inputs"]
        if any(row[k] != prior[k] for k in fields) or x["question"] != old["question"]:
            raise ValueError(f"History identity mismatch at {row['group_id']}")
        paths = old["explored_paths"]
        if row["operation"] == "RETRIEVE_EXPAND":
            if paths != x["explored_paths"] or x["candidate"] != old["candidate"]:
                raise ValueError("Unexpected EXPAND input drift")
            continue
        if x["explored_paths"]:
            raise ValueError("Expected original rewrite CONTENT inputs")
        if not paths:
            continue
        if (row["round"] <= 0 or not x["visible_evidence"]
                or x["candidate"]["content"] != old["candidate"]["content"]
                or any(not isinstance(pair, list) or len(pair) != 2
                       or not all(isinstance(t, str) and t.strip() for t in pair)
                       for pair in paths)):
            raise ValueError(f"Invalid pre-round paths at {row['group_id']}")
        x["explored_paths"] = paths
        counts["internal" if row["sample_id"] == "conv-47" else "fit"] += 1
    return dict(counts)


def diagnostics(rows):
    """Report utility and factor errors separately for critical and negative examples."""
    def band(group):
        n = len(group)
        if not n:
            return {"n": 0}
        return dict(
            n=n, selected=sum(r["pred"] > 0 for r in group),
            mean_gold=sum(r["gold"] for r in group)/n,
            mean_pred=sum(r["pred"] for r in group)/n,
            mae=sum(abs(r["pred"] - r["gold"]) for r in group)/n,
            factor_mae={name: sum(abs(r["factors"][name] - r["gold_factors"][name])
                                  for r in group)/n for name in group[0]["factors"]})

    # Diagnostic only. Never use relation predictions to override a signed action.
    positive = {"direct", "partial", "bridge"}
    return dict(
        critical=band([r for r in rows if r["gold"] >= .30]),
        other_positive=band([r for r in rows if 0 < r["gold"] < .30]),
        nonpositive=band([r for r in rows if r["gold"] <= 0]),
        relation_sign_disagreements=sum((r["relation"] in positive) != (r["pred"] > 0)
                                        for r in rows),
    )
