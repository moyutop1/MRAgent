"""Replay reviewed EXPAND opportunities against their archived pre-call states."""
from collections import Counter
import gzip
import json
import random

from utility.build_expand_balance import (
    ARCHIVE, ARCHIVE_SHA, BASE, EXPAND, FIT, Graph, REWRITE, REWRITE_SHA, ROOT,
    dates, digest, identity, members, visible_ids, write_line,
)
from utility.write_lifecycle_data import FACTOR_NAMES, read_jsonl

OUT = BASE / "expand_positive_v1"
RELEASE = OUT / "fit.semantic.jsonl.gz"


def replay(gid, spec, trace, graph, time):
    s, q, rn = spec["sample_id"], spec["question_id"], spec["round"]
    events = trace["events"]
    start, = [e for e in events if e["kind"] == "round_start" and e["round"] == rn]
    calls = [e for e in events if e["kind"] == "event_by_tag" and e["returned_content_ids"]]
    prior = [[e["cue"], e["tag"]] for e in calls if e["seq"] < start["seq"]]
    ids = visible_ids(start["visible_messages"], graph)
    if (s not in FIT or (s, q) != (trace["sample_id"], trace["question_id"])
            or not ids or rn <= 0 or start["seq"] != spec["round_start"]
            or prior != spec["prior"] or ids != spec["visible"]):
        raise ValueError(f"Changed history in {gid}")
    cue, choices = spec["cue"], spec["choices"]
    tags = [x["tag"] for x in choices]
    if len(tags) != 3 or len(set(t.casefold() for t in tags)) != 3:
        raise ValueError(f"Expected three real tags in {gid}")
    path = [cue, tags[0]]
    initial = json.loads(start["visible_messages"][0]["content"])
    shown = any(c["key"] == cue and tags[0] in c["tags"] for c in initial.get("keys_candidates", []))
    matching = [e for e in calls if [e["cue"], e["tag"]] == path]
    now = [e for e in matching if e["round"] == rn]
    if spec["observed_seq"] is not None:
        call, = [e for e in now if e["seq"] == spec["observed_seq"]]
        if (call["seq"] <= start["seq"] or call["phase"] != "navigation"
                or set(call["returned_content_ids"]) != set(choices[0]["returns"])):
            raise ValueError(f"Changed tool outcome in {gid}")
        role = "called"
    else:
        if not shown or now:
            raise ValueError(f"Path was not an unselected visible option in {gid}")
        role = "shown_called_later" if any(e["round"] > rn for e in matching) else "shown_only"
    state = dict(question=trace["question"], explored_paths=prior, visible_evidence=[
        dict(content=graph.nodes[m]["text"], time=time[graph.origin(m)]) for m in ids])
    order = list(range(3))
    random.Random(gid).shuffle(order)
    rows = []
    for option, idx in enumerate(order):
        choice = choices[idx]
        tag, j = choice["tag"], choice["judgment"]
        linked = graph.paths.get((cue, tag))
        if (not linked or sorted(linked) != choice["returns"] or [cue, tag] in prior
                or (idx and any(e["round"] == rn and e["cue"] == cue and e["tag"] == tag for e in calls))):
            raise ValueError(f"Invalid graph option in {gid}")
        delta = j["delta_utility"]
        if (not -1 <= delta <= 1 or not j["reason"] or set(j["scores"]) != set(FACTOR_NAMES)
                or not all(0 <= v <= 1 for v in j["scores"].values())
                or j["action"] != ("EXPAND" if delta > 0 else "SKIP")
                or (delta > 0 and not linked.difference(ids))):
            raise ValueError(f"Invalid review in {gid}")
        rows.append(dict(sample_id=s, question_id=q, group_id=gid, option=option,
                         category=trace["category"], round=rn, seq=start["seq"], operation=EXPAND,
                         inputs=dict(**state, candidate=dict(cue=cue, tag=tag)), judgment=j))
    audit = dict(group_id=gid, role=role, anchor_option=order.index(0), round_start=start["seq"],
                 observed_seq=spec["observed_seq"], visible_ids=ids,
                 candidate_ids=[choices[i]["returns"] for i in order])
    return rows, audit


def build():
    if digest(ARCHIVE) != ARCHIVE_SHA or digest(REWRITE) != REWRITE_SHA:
        raise ValueError("Unexpected trajectory or training release")
    reviews = json.loads((OUT/"reviews.json").read_text(encoding="utf8"))
    index = {(v["sample_id"], v["question_id"]): k for k, v in reviews.items()}
    if len(index) != len(reviews) or any(s not in FIT for s, _ in index):
        raise ValueError("Repeated or non-fit question")
    corpus = {r["sample_id"]: r for r in json.loads((ROOT/"data/locomo10.json").read_bytes())
              if r["sample_id"] in FIT}
    graphs = {s: (key, Graph(json.loads(raw))) for s, key, raw in members(ARCHIVE, True) if s in FIT}
    seen = {identity(r["sample_id"], r["question_id"], r["inputs"]) for r in read_jsonl(REWRITE)
            if r["sample_id"] in FIT and r["operation"] == EXPAND}
    rows, audits = [], []
    for s, q, raw in members(ARCHIVE, False):
        if (s, q) not in index:
            continue
        t = json.loads(raw)
        qa = corpus[s]["qa"][q - 1]
        gid = index.pop((s, q))
        if (t["status"] != "complete" or t["cache_sha256"] != graphs[s][0]
                or qa["category"] == 5 or any(t[k] != qa[k] for k in ("question", "category"))):
            raise ValueError(f"Unverified trace in {gid}")
        group, audit = replay(gid, reviews[gid], t, graphs[s][1], dates(corpus[s]["conversation"]))
        for r in group:
            key = identity(s, q, r["inputs"])
            if key in seen:
                raise ValueError(f"Repeated decision in {gid}")
            seen.add(key)
        rows.extend(group)
        audits.append(audit)
    if index or not rows:
        raise ValueError("Missing reviewed trajectories")
    for file, records in [(RELEASE, rows), (OUT/"audit.jsonl.gz", audits)]:
        with gzip.GzipFile(file, "wb", mtime=0) as f:
            for row in records:
                write_line(f, row)
    summary = dict(archive=ARCHIVE_SHA, base=REWRITE_SHA, review=digest(OUT/"reviews.json"),
                   sha256=digest(RELEASE), groups=len(audits), rows=len(rows),
                   sources=Counter(a["role"] for a in audits),
                   by_conversation=Counter(r["sample_id"] for r in rows[::3]),
                   relations=Counter(r["judgment"]["relation_state"] for r in rows),
                   positives=sum(r["judgment"]["delta_utility"] > 0 for r in rows),
                   critical=sum(r["judgment"]["delta_utility"] >= .30 for r in rows))
    (OUT/"manifest.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
