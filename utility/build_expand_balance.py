"""Build separate 1:1 EXPAND candidate pools for review. Never infer utility from tool calls."""
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
import random
import re

from utility.build_retrieve_lifecycle_data import (
    ARCHIVE, DATA, EXPAND, Graph, ID, ROOT, before_round, digest, members, overlap, words, write_line,
)
from utility.retrieve_positive_mix import FIT

BASE = DATA / "retrieve_lifecycle"
OUT = BASE / "expand_balance_v1"
HOLDOUT = "conv-47"
REWRITE = BASE / "semantic_v1_3/train.semantic.jsonl.gz"
REWRITE_SHA = "54b2fb770246bbad8e8a94a9f138e52b12ab969d27ea66f96c5514ecddca8ea4"
ARCHIVE_SHA = "58405fc6ce9d9492b0b0ade7b992c090ba4f8effda370ab9e1804b28d745bdb6"


def visible_ids(messages, graph):
    """Resolve dated rewrites only. An ambiguous bare origin cannot supply sibling nodes."""
    ids = {}
    for text in before_round(messages):
        for token in ID.findall(text):
            if token in graph.nodes:
                ids[token] = None
            elif len(graph.by_origin.get(token, ())) == 1:
                mid = graph.by_origin[token][0]
                raw = graph.nodes[mid]["raw_text"]
                if raw and raw in text:
                    ids[mid] = None
    return list(ids)


def dates(conversation):
    result = {}
    for key, turns in conversation.items():
        if re.fullmatch(r"session_\d+", key):
            day = conversation[key + "_date_time"].split(" on ")[-1]
            value = datetime.strptime(day, "%d %B, %Y").date().isoformat()
            for turn in turns:
                result[turn["dia_id"]] = value
    return result


def identity(sid, qid, inputs):
    return sid, qid, json.dumps(inputs, sort_keys=True, ensure_ascii=False)


def candidates(trace, graph, time, used_events, used_inputs):
    sid, qid = trace["sample_id"], trace["question_id"]
    question = trace["question"]
    visited = []
    rounds = {}
    called = {(e["round"], e["cue"], e["tag"]) for e in trace["events"] if e["kind"] == "event_by_tag"}
    for e in trace["events"]:
        turn = e["round"]
        if e["kind"] == "round_start":
            rounds[turn] = (e["seq"], visible_ids(e["visible_messages"], graph), list(visited))
        if e["kind"] != "event_by_tag" or not e["returned_content_ids"]:
            continue
        cue, tag = e["cue"], e["tag"]
        path = (cue, tag)
        if not set(e["returned_content_ids"]) <= graph.paths.get(path, set()):
            raise ValueError("Trace/graph mismatch")
        visited.append([cue, tag])
        if e["phase"] != "navigation" or (sid, qid, e["seq"]) in used_events:
            continue
        start, ids, explored = rounds[turn]
        if not ids or start >= e["seq"]:
            continue
        state = dict(question=question, explored_paths=explored, visible_evidence=[
            dict(content=graph.nodes[mid]["text"], time=time[graph.origin(mid)]) for mid in ids])

        def option(t):
            return dict(**state, candidate=dict(cue=cue, tag=t))

        if identity(sid, qid, option(tag)) in used_inputs:
            continue
        # A path explored at a different state may be a useful alternative here.
        # Do not assume any candidate's sign, including a repeated real call.
        alternatives = [t for c, t in graph.by_cue[cue] if (turn, c, t) not in called
                        and t.casefold() != tag.casefold()
                        and identity(sid, qid, option(t)) not in used_inputs]
        if len(alternatives) < 2:
            continue
        gid = f"{sid}/q{qid:04d}/expand{e['seq']:04d}"
        rng = random.Random(gid)
        rng.shuffle(alternatives)
        hard = max(alternatives, key=lambda t: overlap(words(question + " " + tag), words(t)))
        others = [t for t in alternatives if t.casefold() != hard.casefold()]
        if not others:
            continue
        tags = [tag, hard, others[0]]
        rng.shuffle(tags)
        rows = [dict(sample_id=sid, question_id=qid, category=trace["category"],
                     group_id=gid, option=i, round=turn, seq=e["seq"], operation=EXPAND,
                     inputs=option(t)) for i, t in enumerate(tags)]
        audit = dict(group_id=gid, round_start=start, visible_ids=ids, observed_option=tags.index(tag),
                     observed_return_ids=e["returned_content_ids"],
                     candidate_ids=[sorted(graph.paths[cue, t]) for t in tags])
        yield rows, audit


def priority(entry):
    level, (rows, audit) = entry
    x = rows[audit["observed_option"]]["inputs"]
    pair = [x["candidate"]["cue"], x["candidate"]["tag"]]
    no_new_node = set(audit["observed_return_ids"]) <= set(audit["visible_ids"])
    return no_new_node, pair in x["explored_paths"], level


def review_packet(rows, audit, graph, time, qa):
    """Offline only. No actual call index, prior labels, raw turns or sibling expansion."""
    x = rows[0]["inputs"]
    choices = []
    for row, ids in zip(rows, audit["candidate_ids"], strict=True):
        returns = [dict(content=graph.nodes[mid]["text"], time=time[graph.origin(mid)]) for mid in ids]
        choices.append(dict(option=row["option"], candidate=row["inputs"]["candidate"], returns=returns))
    return dict(group_id=rows[0]["group_id"], question=x["question"], reference=qa.get("answer"),
                visible_evidence=x["visible_evidence"], explored_paths=x["explored_paths"], choices=choices)


def build():
    if digest(ARCHIVE) != ARCHIVE_SHA or digest(REWRITE) != REWRITE_SHA:
        raise ValueError("Unexpected trajectory archive or rewrite release")
    with gzip.open(REWRITE, "rt", encoding="utf8") as f:
        old = [r for r in map(json.loads, f) if r["operation"] == EXPAND]
    used_events = {(r["sample_id"], r["question_id"], r["seq"]) for r in old}
    used_inputs = {identity(r["sample_id"], r["question_id"], r["inputs"]) for r in old}
    conversations = FIT | {HOLDOUT}
    corpus = {r["sample_id"]: r for r in json.loads((ROOT/"data/locomo10.json").read_text(encoding="utf8"))
              if r["sample_id"] in conversations}
    time = {s: dates(r["conversation"]) for s, r in corpus.items()}
    graphs = {s: (key, Graph(json.loads(raw))) for s, key, raw in members(ARCHIVE, True) if s in conversations}
    pool = defaultdict(list)
    for sid, qid, raw in members(ARCHIVE, False):
        if sid not in conversations:
            continue
        trace = json.loads(raw)
        qa = corpus[sid]["qa"][qid-1]
        if (sid, qid, graphs[sid][0], qa["question"], qa["category"], "complete") != (
                trace["sample_id"], trace["question_id"], trace["cache_sha256"],
                trace["question"], trace["category"], trace["status"]):
            raise ValueError(f"Question mismatch {sid}/{qid}")
        if trace["category"] == 5:
            continue
        for group in candidates(trace, graphs[sid][1], time[sid], used_events, used_inputs):
            pool[sid, qid].append(group)

    OUT.mkdir(exist_ok=True)
    report = dict(archive_sha256=ARCHIVE_SHA, rewrite_sha256=REWRITE_SHA)
    for split, owners in (("fit", FIT), ("internal", {HOLDOUT})):
        original = [r for r in old if r["sample_id"] in owners]
        history = [r for r in original if r["inputs"]["visible_evidence"] or r["inputs"]["explored_paths"]]
        initial = len(original) - len(history)
        need = (initial - len(history)) // 3
        covered = {(r["sample_id"], r["question_id"]) for r in history}
        entries = []
        for key, groups in sorted(pool.items()):
            if key[0] not in owners:
                continue
            random.Random(str(key)).shuffle(groups)
            for i, group in enumerate(groups):
                entries.append((i + int(key in covered), group))
        random.Random(7).shuffle(entries)
        entries.sort(key=priority)
        additions = []
        seen = set()
        for _, (rows, audit) in entries:
            r = rows[0]
            sid, qid = r["sample_id"], r["question_id"]
            state = sid, qid, r["round"], r["inputs"]["candidate"]["cue"]
            keys = {identity(sid, qid, t["inputs"]) for t in rows}
            if state in seen or keys & used_inputs:
                continue
            used_inputs.update(keys)
            seen.add(state)
            additions.append((rows, audit))
            if len(additions) == need:
                break
        if len(additions) != need or len(history) + 3 * need != initial:
            raise ValueError(f"{split} has only {len(additions)} independent groups for {need} slots")
        new_questions = {(r["sample_id"], r["question_id"]) for rows, _ in additions for r in rows}
        repeated = sum(priority((0, item))[1] for item in additions)
        no_new = sum(priority((0, item))[0] for item in additions)
        report[split] = dict(initial_groups=initial//3, original_history_groups=len(history)//3,
                             added_history_groups=need, history_groups=len(history)//3 + need,
                             original_history_questions=len(covered), history_questions=len(covered | new_questions),
                             repeated_observed_paths=repeated, no_new_return_ids=no_new,
                             added_by_conversation=Counter(rows[0]["sample_id"] for rows, _ in additions))
        new_gold = 0
        with gzip.GzipFile(OUT/f"{split}.inputs.jsonl.gz", "wb", mtime=0) as inputs, \
                gzip.GzipFile(OUT/f"{split}.review.jsonl.gz", "wb", mtime=0) as review, \
                gzip.GzipFile(OUT/f"{split}.audit.jsonl.gz", "wb", mtime=0) as audit_file:
            for r in original:
                write_line(inputs, {k: v for k, v in r.items() if k != "judgment"})
            for rows, audit in additions:
                for r in rows:
                    write_line(inputs, r)
                write_line(audit_file, audit)
                sid = rows[0]["sample_id"]
                graph = graphs[sid][1]
                qa = corpus[sid]["qa"][rows[0]["question_id"] - 1]
                write_line(review, review_packet(rows, audit, graph, time[sid], qa))
                # Diagnostic only after sampling. One gold turn may cover several rewrites.
                unseen = set(qa["evidence"]) - {graph.origin(mid) for mid in audit["visible_ids"]}
                new_gold += int(any(graph.origin(mid) in unseen for ids in audit["candidate_ids"] for mid in ids))
        report[split]["added_groups_with_unseen_gold_origin"] = new_gold
    report["files"] = {p.name: digest(p) for p in sorted(OUT.glob("*.jsonl.gz"))}
    (OUT/"manifest.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
