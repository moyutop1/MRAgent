"""RETRIEVE-only utility input ablations on the same pre-decision evidence."""
from collections import Counter
import hashlib
import json

from utility.retrieve_positive_mix import FIT
from utility.write_lifecycle_data import read_jsonl


HEADS = {
    "A": "latent_factors",
    "B": "latent_factors_relations",
    "C": "factors_relations",
}
SUPPLEMENT_SHA = "44550da6300371fa4941bbba2fb5c513b4efd31e8ead2c333e19964e4afa15dc"
CONTENT_SHA = "c4bfa7eed47dda59fccd0a014c912b776155ddb7c349fd916f63e83c4cf60ee0"


def run_name(equal_expand, positive_expand):
    if positive_expand:
        return "retrieve_v1_7_positive"
    return "retrieve_v1_7_equal" if equal_expand else "retrieve_v1_7"


def load_supplement(path, base, *, content=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (CONTENT_SHA if content else SUPPLEMENT_SHA):
        raise ValueError(f"Unexpected historical supplement: {path}")
    rows = read_jsonl(path)
    if len(rows) != 105:
        raise ValueError("Incomplete historical supplement")
    validate_supplement(rows, base, content=content)
    return rows


def validate_supplement(rows, base, *, content=False):
    def key(r):
        return r["sample_id"], r["question_id"], json.dumps(r["inputs"], sort_keys=True)

    operation = "RETRIEVE_CONTENT" if content else "RETRIEVE_EXPAND"
    fields = {"content", "time"} if content else {"cue", "tag"}
    distinct = "content" if content else "tag"
    known = {key(r) for r in base if r["operation"] == operation and r["sample_id"] in FIT}
    gids = {r["group_id"] for r in base}
    questions = set()
    for i in range(0, len(rows), 3):
        group = rows[i:i+3]
        first = group[0]
        x = first["inputs"]
        question = first["sample_id"], first["question_id"]
        if (question in questions or first["group_id"] in gids or first["sample_id"] not in FIT
                or first["operation"] != operation or not x["visible_evidence"]
                or first["round"] <= 0 or [r["option"] for r in group] != [0, 1, 2]
                or any(set(r["inputs"]["candidate"]) != fields for r in group)
                or len({r["inputs"]["candidate"][distinct].casefold() for r in group}) != 3
                or not any(r["judgment"]["delta_utility"] > 0 for r in group)):
            raise ValueError(f"Invalid supplemental {operation} triple")
        gids.add(first["group_id"])
        questions.add(question)
        for r in group:
            candidate = r["inputs"]["candidate"]
            if (any(r[k] != first[k] for k in ("sample_id", "question_id", "group_id", "operation", "round", "seq"))
                    or (not content and candidate["cue"] != x["candidate"]["cue"])
                    or (content and candidate in x["visible_evidence"])
                    or r["inputs"] != dict(x, candidate=candidate) or key(r) in known):
                raise ValueError("Mixed or repeated supplemental decision")
            known.add(key(r))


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
