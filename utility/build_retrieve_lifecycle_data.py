"""Build matched, weakly supervised RETRIEVE decisions from LoCoMo graph traces."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/utility"
ARCHIVE = DATA / "trace/locomo_retrieval_trajectory.tar.gz"
SPLIT = Path(__file__).with_name("locomo_write_lifecycle_split_v6.json")
EXPAND = "RETRIEVE_EXPAND"
CONTENT = "RETRIEVE_CONTENT"
MEMBER = re.compile(r"locomo/(conv-\d+)/(graph_([a-f0-9]{64})|q(\d{4}))\.json")
ID = re.compile(r"\bD\d+:\d+(?:-\d+)?\b")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def members(path, graphs):
    # Stream only canonical regular files. Ignore notebook checkpoints and retries.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            match = MEMBER.fullmatch(member.name)
            if member.isfile() and match and bool(match[3]) == graphs:
                raw = archive.extractfile(member).read()
                yield match[1], match[3] or int(match[4]), raw


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


class Graph:
    def __init__(self, nodes):
        self.nodes = nodes
        self.paths = defaultdict(set)
        self.by_cue = defaultdict(list)
        self.node_words = {}
        self.by_origin = defaultdict(list)
        for mid, node in sorted(nodes.items()):
            if mid != node["id"] or node["origin"] != mid.split("-")[0]:
                raise ValueError(f"Inconsistent graph ID {mid}")
            self.by_origin[node["origin"]].append(mid)
            self.node_words[mid] = words(node["tag"] + " " + node["text"])
            for cue in node["cues"]:
                path = (cue, node["tag"])
                if path not in self.paths:
                    self.by_cue[cue].append(path)
                self.paths[path].add(mid)
        self.path_words = {path: words(path[1]) for path in self.paths}

    def origin(self, mid):
        return self.nodes[mid]["origin"]

    def content(self, mid):
        n = self.nodes[mid]
        return dict(cues=n["cues"], tag=n["tag"], content=n["text"],
                    source=n["raw_text"], time=n["time"])


def node_ids(text, graph):
    """A bare origin is evidence only when its raw turn was actually displayed."""
    ids = set()
    for token in ID.findall(text):
        if token in graph.nodes:
            ids.add(token)
        elif token in graph.by_origin:
            for mid in graph.by_origin[token]:
                raw = graph.nodes[mid]["raw_text"]
                if raw and raw in text:
                    ids.add(mid)
    return sorted(ids)


def before_round(messages):
    # Only actual observations from earlier rounds. Never include assistant
    # replies, future tool outputs or private reasoning.
    visible = []
    for index, msg in enumerate(messages):
        if msg["role"] not in ("user", "tool"):
            continue
        value = msg["content"]
        if msg["role"] == "user":
            if index:
                # Later user messages are tool-budget instructions.
                continue
            initial = json.loads(value)
            for field in ("key_sentences", "key_tag_sentences", "similar_sentence", "similar_topic"):
                visible.extend(initial.get(field) or [])
        elif value:
            visible.append(value)
    return visible


def decide(trace, qa, graph, rng, stats):
    """Yield independent groups. All actions within a round use its pre-call state."""
    sid, qid = trace["sample_id"], trace["question_id"]
    question = trace["question"]
    query = words(question)
    events = trace["events"]
    gold = {o for o in qa["evidence"] if o in graph.by_origin}
    citations = {o for o in trace.get("support_origins", []) if o in graph.by_origin}
    support_ids = {m for m in trace.get("supports", []) if isinstance(m, str) and m in graph.nodes}
    citations.update(graph.origin(i) for i in support_ids)
    targets = gold | citations
    # A visited or retained action is not a safe synthetic distractor.
    used_paths, protected, tag_scores = set(), set(targets), {}
    kept = set()
    for event in events:
        if event["kind"] == "event_by_tag":
            used_paths.add((event["cue"], event["tag"]))
        elif event["kind"] == "select_finegrained_sentence":
            kept.update(event["retained_content_ids"])
        elif event.get("stage") == "select_key_tag" and event.get("decision"):
            cue = event["inputs"][0]["keyword"]
            for tag, score in (event["decision"].get("tag_scores") or {}).items():
                if isinstance(score, (float, int)):
                    tag_scores[cue, tag] = score
    protected.update(graph.origin(i) for i in kept if i in graph.nodes)
    banned = {mid for origin in protected for mid in graph.by_origin[origin]}
    seen_positive, sampled = set(), set()
    visited, visible, pending = [], [], []
    group_no = 0

    def make(op, positive, hard, easy, event, pool, reason, evidence_ids):
        nonlocal group_no
        group_no += 1
        gid = f"{sid}/q{qid:04d}/{group_no:04d}"
        initial = event["phase"] == "initial"
        state = dict(question=question, visible_evidence=[] if initial else visible.copy(),
                     explored_paths=[] if initial else [list(x) for x in visited])
        options = [(positive, "natural"), (hard, "constructed_hard"),
                   (easy, "constructed_other")]
        rng.shuffle(options)
        for idx, (option, role) in enumerate(options):
            is_path = op == EXPAND
            candidate = (dict(cue=option[0], tag=option[1]) if is_path
                         else graph.content(option))
            yield dict(group_id=gid, option=idx, sample_id=sid, question_id=qid,
                       category=trace["category"], operation=op, round=event["round"],
                       seq=event["seq"], inputs=dict(**state, candidate=candidate),
                       supervision=dict(role=role, weak_label=int(role == "natural"),
                                         natural_basis=reason if role == "natural" else None),
                       audit=dict(memory_id=None if is_path else option,
                                  in_trace_pool=option in pool,
                                  natural_return_ids=evidence_ids if is_path and role == "natural" else []))

    def choose(pool, similarity, identity, preferred):
        # Prefer unused candidates from this decision. Use a random tie break.
        ordered = sorted(pool)
        rng.shuffle(ordered)
        if not ordered:
            return None
        hard = max(ordered, key=lambda x: (x not in sampled, x in preferred, similarity(x)))
        other = [x for x in ordered if identity(x) != identity(hard)]
        if not other:
            return None
        easy = max(other, key=lambda x: (x not in sampled, x in preferred, -similarity(x)))
        sampled.update([hard, easy])
        return hard, easy

    def content_groups(event, ids, already, source):
        pool = set(ids) & graph.nodes.keys()
        # LLM saw raw turns. Keep one representative per origin and prioritize
        # a cited node over a sibling from the same turn.
        origins = defaultdict(list)
        for i in sorted(pool):
            origins[graph.origin(i)].append(i)
        for origin, ids_for_origin in origins.items():
            if origin not in targets or origin in already or origin in seen_positive:
                continue
            pos = max(ids_for_origin, key=lambda i: (i in support_ids, i in kept,
                                                     overlap(query, graph.node_words[i])))
            def allowed(i):
                n = graph.nodes[i]
                return (i not in banned and i not in sampled and n["origin"] not in already and
                        n["text"] != graph.nodes[pos]["text"] and
                        n["raw_text"] != graph.nodes[pos]["raw_text"])
            candidates = {i for i in pool if allowed(i)}
            if len({graph.origin(i) for i in candidates}) < 2:
                candidates = {i for i in graph.nodes if allowed(i)}
            def similarity(i):
                return overlap(graph.node_words[i], query | graph.node_words[pos])
            negs = choose(candidates, similarity, graph.origin, pool)
            if not negs:
                stats["no_content_pair"] += 1
                continue
            seen_positive.add(origin)
            basis = source + ("+gold_origin" if origin in gold else "+teacher_citation")
            yield from make(CONTENT, pos, *negs, event, pool, basis, [])

    initial_paths = {(c["cue"], t) for e in events if e["kind"] == "select_key_tag"
                     for c in e["candidates"] for t in c["tags"]}
    seen_paths = set()
    already = set()
    for event in events:
        kind = event["kind"]
        if kind == "round_start":
            visited.extend(pending)
            pending.clear()
            visible = before_round(event["visible_messages"])
            already = {graph.origin(mid) for v in visible for mid in node_ids(v, graph)}
        elif kind == "select_finegrained_sentence":
            yield from content_groups(event, event["candidate_content_ids"], set(), "fine_pool")
        elif kind == "initial_visible_state":
            ids = node_ids(json.dumps(event["evidence"], ensure_ascii=False), graph)
            yield from content_groups(event, ids, set(), "initial_visible")
        elif kind == "tool_result":
            text = str(event["observation"])
            if not text.startswith("Conversation_time:"):
                ids = node_ids(text, graph)
                yield from content_groups(event, ids, already, "tool_result")
        elif kind == "event_by_tag":
            path = (event["cue"], event["tag"])
            returned = event["returned_content_ids"]
            if not returned:
                stats["empty_path_calls"] += 1
                continue
            if not set(returned) <= graph.paths.get(path, set()):
                raise ValueError(f"Unbound return {sid} {qid} {event['seq']}")
            if event["phase"] == "initial":
                visited.append(path)
            else:
                pending.append(path)
            matched = {graph.origin(i) for i in returned} & targets - already
            if not matched or path in seen_paths:
                stats["no_new_supported_path"] += 1
                continue
            seen_paths.add(path)
            same_cue = set(graph.by_cue[path[0]])
            def eligible(p):
                return (p not in used_paths and p in graph.paths and
                        graph.paths[p].isdisjoint(banned) and tag_scores.get(p, 0) < .7 and
                        p[1].casefold() != path[1].casefold())
            candidates = {p for p in same_cue if eligible(p)}
            if len(candidates) < 2:
                stats["no_same_cue_pair"] += 1
                continue
            def similarity(p):
                return (tag_scores.get(p, 0) + overlap(query | graph.path_words[path],
                                                         graph.path_words[p]))
            negs = choose(candidates, similarity, lambda p: p[1].casefold(), initial_paths)
            if not negs:
                stats["no_same_cue_pair"] += 1
                continue
            basis = event["selection"] + ("+gold_origin" if matched & gold else "+teacher_citation")
            yield from make(EXPAND, path, *negs, event, initial_paths | {path}, basis, returned)


def write_line(stream, obj):
    stream.write((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def build(archive, out, seed=7):
    split = json.loads(SPLIT.read_text(encoding="utf8"))
    owners = {sid: part for part in ("train", "validation", "test")
              for sid in split[part + "_samples"]}
    if len(owners) != sum(len(split[k + "_samples"]) for k in ("train", "validation", "test")):
        raise ValueError("Overlapping conversation splits")
    qa = {s["sample_id"]: s["qa"] for s in json.loads(
        (ROOT / "data/dataset_locomo.json").read_text(encoding="utf8"))}
    graphs, hashes, info = {}, {}, {}
    for sid, key, raw in members(archive, True):
        if sid in hashes or sid not in owners:
            raise ValueError(f"Invalid or duplicate graph {sid}")
        hashes[sid] = key
        info[sid] = dict(cache_sha256=key, graph_file_sha256=hashlib.sha256(raw).hexdigest())
        if owners[sid] != "validation":
            graphs[sid] = Graph(json.loads(raw))
    required = {s for s in owners if owners[s] != "validation"}
    if required != graphs.keys():
        raise ValueError(f"Missing train/test graph {required - graphs.keys()}")
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(seed=seed, schema="retrieve-trace-v1", archive_sha256=digest(archive),
                   split=split, graphs=info, label_type="weak_binary", counts={})
    seen = set()
    counts = defaultdict(Counter)
    with gzip.GzipFile(out / "train.jsonl.gz", "wb", mtime=0) as train, \
            gzip.GzipFile(out / "test.jsonl.gz", "wb", mtime=0) as test, \
            (out / "questions.jsonl").open("wb") as audit:
        for sid, qid, raw in members(archive, False):
            trace = json.loads(raw)
            if (sid, qid) in seen or not 1 <= qid <= len(qa[sid]):
                raise ValueError(f"Invalid or duplicate question {sid} {qid}")
            seen.add((sid, qid))
            q = qa[sid][qid - 1]
            if (trace["sample_id"], trace["question_id"], trace["cache_sha256"],
                trace["question"], trace["category"], trace["status"]) != (
                    sid, qid, hashes[sid], q["question"], q["category"], "complete"):
                raise ValueError(f"Trace mismatch {sid} {qid}")
            part = owners[sid]
            if part == "validation" or q["category"] == 5:
                counts[sid]["validation_skipped" if part == "validation" else "category5_skipped"] += 1
                continue
            rng = random.Random(f"{seed}:{sid}:{qid}")
            stats = Counter()
            for row in decide(trace, q, graphs[sid], rng, stats):
                write_line(train if part == "train" else test, row)
                if row["supervision"]["weak_label"]:
                    stats[row["operation"]] += 1
                    stats["navigation_groups" if row["round"] else "initial_groups"] += 1
                    stats[row["supervision"]["natural_basis"].split("+")[-1]] += 1
                else:
                    stats["constructed"] += 1
                    if not row["audit"]["in_trace_pool"]:
                        stats["constructed_graph_backfill"] += 1
            stats["questions"] += 1
            stats["with_groups"] += int(bool(stats[EXPAND] + stats[CONTENT]))
            counts[sid].update(stats)
            write_line(audit, dict(sample_id=sid, question_id=qid, category=q["category"],
                                   split=part, stop_reason=trace["stop_reason"], counts=stats))
    if any((sid, i) not in seen for sid in required for i in range(1, len(qa[sid])+1)):
        raise ValueError("Incomplete question archive")
    summary["counts"] = dict(counts)
    summary["archive_questions"] = len(seen)
    for part in ("train", "test"):
        totals = sum((counts[s] for s in split[part + "_samples"]), Counter())
        summary[part] = totals
        print(part, totals)
    summary["files"] = {name: digest(out / name)
                        for name in ("train.jsonl.gz", "test.jsonl.gz", "questions.jsonl")}
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=DATA / "retrieve_lifecycle/v1")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    build(args.archive, args.output, args.seed)
