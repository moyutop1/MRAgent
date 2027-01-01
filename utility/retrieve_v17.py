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
REFERENCE_SHA = {
    "fit": "f4532ce2562ce3654871bc6c7676dd8425272452774e70365084b74f6c00dc79",
    "internal": "5694deb8bec127cac94acb24134d7e08b1b7572114afabdf52018f1d60e53264",
}


def replay_inputs(rows, inputs):
    """Join unlabelled text edits in memory. Keep the original group order and targets."""
    by_id = {(r["group_id"], r["option"]): r for r in inputs}
    if len(by_id) != len(inputs) or len(inputs) != len(rows):
        raise ValueError("Repeated or missing reference inputs")

    def without_text(x):
        def strip(item):
            return dict(item, content=None) if "content" in item else item
        return dict(x, candidate=strip(x["candidate"]),
                    visible_evidence=[strip(e) for e in x["visible_evidence"]])

    result = []
    for original in rows:
        key = (original["group_id"], original["option"])
        update = by_id.pop(key, None)
        if (update is None or "judgment" in update
                or dict(update, inputs=original["inputs"], judgment=original["judgment"]) != original
                or without_text(original["inputs"]) != without_text(update["inputs"])):
            raise ValueError(f"Unexpected reference input drift at {key}")
        result.append(dict(original, inputs=update["inputs"]))
    for start in range(0, len(result), 3):
        group = result[start:start + 3]
        state = group[0]["inputs"]
        if (len({json.dumps(r["inputs"]["candidate"], sort_keys=True) for r in group}) != 3
                or any(r["inputs"] != dict(state, candidate=r["inputs"]["candidate"]) for r in group)):
            raise ValueError("Inconsistent reference triple")
    return result


def load_reference_replay(folder, rows):
    """Use repaired fit inputs and a second, non-selecting internal view."""
    splits = {}
    counts = {}
    for part, sha in REFERENCE_SHA.items():
        path = folder / (part + ".inputs.jsonl.gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected reference inputs: {path}")
        original = [r for r in rows if (r["sample_id"] == "conv-47") == (part == "internal")]
        splits[part] = replay_inputs(original, read_jsonl(path))
        counts[part] = sum(r["inputs"] != s["inputs"] for r, s in zip(original, splits[part]))
    if counts != {"fit": 4546, "internal": 275}:
        raise ValueError(f"Unexpected changed cases: {counts}")
    return splits["fit"], splits["internal"], dict(
        inputs_sha256=REFERENCE_SHA, changed=counts, targets="frozen_v17_content",
        selection="original_conv-47", diagnostic_only=True)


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
