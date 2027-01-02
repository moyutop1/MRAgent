"""Reproduce the unlabelled conv-47 probe inputs locally from the original archive."""
import json
import re
from pathlib import Path

from utility.build_expand_balance import (
    ARCHIVE, ARCHIVE_SHA, BASE, Graph, ROOT, dates, digest, members, visible_ids,
)

# Question, observation seq, candidate, later repeat seq, same-round distractor seq and ID.
# Fixed without scoring either checkpoint. Include prior initial appearances when available.
CASES = [
    (60, 34, "D29:1-2", 39, 34, "D29:3-1"),
    (3, 70, "D1:36-1", 77, 71, "D19:17-1"),
    (91, 33, "D10:10-1", 39, 32, "D29:1-2"),
    (81, 42, "D6:6-5", 54, 42, "D6:6-4"),
    (6, 54, "D4:16-1", 69, 54, "D4:15-1"),
    (17, 49, "D8:34-5", 78, 49, "D8:35-2"),
    (95, 40, "D13:8-1", 47, None, None),
    (19, 29, "D14:10-3", 40, 29, "D14:11-1"),
    (110, 47, "D18:16-3", 52, None, None),
    (109, 33, "D18:9-1", 70, 33, "D18:8-2"),
    (44, 42, "D20:17-1", 57, None, None),
    (46, 31, "D21:17-1", 36, None, None),
    (50, 32, "D23:10-1", 74, 32, "D23:11-1"),
    (126, 32, "D23:13-4", 37, None, None),
    (67, 31, "D31:2-1", 37, 30, "D1:24-1"),
    (131, 33, "D24:14-1", 39, 33, "D24:13-2"),
    (140, 34, "D28:25-1", 40, 34, "D28:22-1"),
]
SINGLES = [
    (114, 37, "D19:16-1"), (42, 29, "D19:12-1"), (86, 34, "D9:12-1"),
    (72, 36, "D2:19-3"), (100, 34, "D15:11-2"), (10, 63, "D1:14-1"),
    (7, 41, "D29:12-2"), (16, 52, "D8:23-1"), (98, 51, "D13:12-1"),
    (50, 74, "D23:8-2"), (50, 74, "D23:10-2"), (46, 54, "D23:3-2"),
]
SID = "conv-47"


def build():
    if digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Unexpected trace archive")
    graph = Graph(next(json.loads(raw) for s, _, raw in members(ARCHIVE, True) if s == SID))
    source = next(x for x in json.loads((ROOT / "data/dataset_locomo.json").read_bytes())
                  if x["sample_id"] == SID)
    days = dates(source["conversation"])
    turns = {t["dia_id"]: t for k, ts in source["conversation"].items()
             if re.fullmatch(r"session_\d+", k) for t in ts}
    path = ROOT / f"data/locomo/MRAgent_baseline/{SID}_rewrite.jsonl"
    old = {n["id"]: n for line in path.read_text(encoding="utf8").splitlines()
           for session in json.loads(line).values() for n in session["sentence"]}
    ref = json.loads((BASE / f"references_v1/{SID}.graph.json").read_bytes())
    texts = {}

    def resolve(mid):
        raw, node = graph.nodes[mid], ref[mid]
        def aligned(item):
            turn = turns[item.get("evidence_origin", item["origin"])]
            original = turn["speaker"] + ":" + turn["text"].strip()
            return "".join(item["raw_text"].split()).startswith("".join(original.split()))

        if (any(raw[k] != old[mid][k] for k in ("text", "origin", "time", "tag"))
                or node["origin"] != raw["origin"] or not aligned(raw) or not aligned(node)):
            raise ValueError(f"Source mismatch at {mid}")
        texts[mid] = dict(time=days[node["origin"]], content=node["text"])
        return mid

    wanted = set(SINGLES)
    for q, seq, mid, later, other, alt in CASES:
        wanted.update([(q, seq, mid), (q, later, mid)])
        if alt:
            wanted.add((q, other, alt))
    questions = {q for q, _, _ in wanted}
    rows = []
    for sid, q, raw in members(ARCHIVE, False):
        if sid != SID or q not in questions:
            continue
        trace = json.loads(raw)
        if (trace["status"] != "complete" or trace["category"] == 5
                or trace["question"] != source["qa"][q-1]["question"]):
            raise ValueError(q)
        visited, initial, starts = [], {}, {}
        for e in trace["events"]:
            seq, r = e["seq"], e["round"]
            if not r and e["kind"] == "select_finegrained_sentence":
                for mid in e["candidate_content_ids"]:
                    initial.setdefault(mid, seq)
            if e["kind"] == "round_start":
                starts[r] = (visible_ids(e["visible_messages"], graph), visited.copy())
            if e["kind"] == "event_by_tag" and e["returned_content_ids"]:
                visited.append([e["cue"], e["tag"]])
            if r and e["kind"] == "tool_result":
                obs = [dict(role="tool", content=e["observation"])]
                for mid in visible_ids(obs, graph):
                    if (q, seq, mid) in wanted:
                        wanted.remove((q, seq, mid))
                        history, paths = starts[r]
                        rows.append(dict(q=q, seq=seq, round=r, initial=initial.get(mid),
                                         question=trace["question"], candidate=resolve(mid),
                                         evidence=[resolve(m) for m in history], paths=paths))
    if wanted:
        raise ValueError(wanted)
    return dict(archive=ARCHIVE_SHA, texts=texts, observations=rows)


if __name__ == "__main__":
    # One line per observation or dated text for compact, reviewable diffs.
    def compact(obj):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)

    fixture = build()
    lines = ['{', '  "archive": ' + compact(fixture["archive"]) + ',', '  "observations": [',
             ",\n".join("    " + compact(x) for x in fixture["observations"]),
             '  ],', '  "texts": {',
             ",\n".join("    " + compact(k) + ": " + compact(v)
                        for k, v in sorted(fixture["texts"].items())),
             '  }', '}', '']
    Path(__file__).with_name("retrieve_gap_inputs.json").write_bytes("\n".join(lines).encode())
