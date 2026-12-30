"""Prepare disjoint historical CONTENT triples from archived navigation observations."""
from collections import Counter, defaultdict
import gzip
import json
import random

from utility.build_expand_balance import (
    ARCHIVE, ARCHIVE_SHA, BASE, FIT, Graph, HOLDOUT, REWRITE, REWRITE_SHA, ROOT,
    dates, digest, identity, members, overlap, visible_ids, words, write_line,
)
from utility.build_retrieve_lifecycle_data import CONTENT
from utility.retrieve_v17 import restore_content_paths
from utility.write_lifecycle_data import read_jsonl

OUT = BASE / "content_balance_v1"
HISTORY_SHA = "3ee9bacc6d3503b27bb4438790b82e2d5b2bca2ef38c521cb26243771307b57a"


def observations(trace, graph):
    """Freeze the history before a round, even if multiple tools run together."""
    paths = []
    start = None
    for e in trace["events"]:
        if e["kind"] == "round_start":
            start = e
            ids = visible_ids(e["visible_messages"], graph)
            prior = paths.copy()
        elif e["kind"] == "event_by_tag" and e["returned_content_ids"]:
            paths.append([e["cue"], e["tag"]])
        elif e["kind"] == "tool_result" and e["round"] > 0:
            if not start or e["round"] != start["round"] or start["seq"] >= e["seq"]:
                raise ValueError("Observation without preceding round")
            if not ids:
                continue
            returned = visible_ids([dict(role="tool", content=e["observation"])], graph)
            for mid in returned:
                if mid not in ids:
                    yield dict(s=trace["sample_id"], q=trace["question_id"], r=e["round"],
                               b=start["seq"], seq=e["seq"], mid=mid, ids=ids, prev=prior, returned=returned)


def state_of(r, question, graph, time):
    def node(mid):
        return dict(content=graph.nodes[mid]["text"], time=time[graph.origin(mid)])
    return dict(question=question, explored_paths=r["prev"],
                visible_evidence=[node(mid) for mid in r["ids"]]), node


def alternatives(r, question, graph, excluded, protected):
    """Prefer other returned nodes, then real same-conversation alternatives."""
    anchor = r["mid"]
    seen = set(excluded) | {graph.nodes[m]["text"] for m in r["ids"] + [anchor]}
    banned = set(protected) | {graph.origin(m) for m in r["ids"] + [anchor]}
    def allowed(m):
        return graph.origin(m) not in banned and graph.nodes[m]["text"] not in seen
    pool = [m for m in r["returned"] if allowed(m)]
    if len({graph.origin(m) for m in pool}) < 2:
        pool = [m for m in graph.nodes if allowed(m)]
    if not pool:
        return []
    rng = random.Random(f"{r['s']}/{r['q']}/{r['seq']}/{anchor}")
    rng.shuffle(pool)
    query = words(question) | graph.node_words[anchor]
    def score(m):
        return (m in r["returned"], overlap(query, graph.node_words[m]))
    hard = max(pool, key=score)
    others = [m for m in pool if graph.origin(m) != graph.origin(hard)
              and graph.nodes[m]["text"] != graph.nodes[hard]["text"]]
    if not others:
        return []
    other = max(others, key=lambda m: (m in r["returned"], -score(m)[1]))
    return [hard, other]


def source_rows():
    history = BASE / "history_v1_2/train.semantic.jsonl.gz"
    if not history.exists():
        history = history.parent / "release" / history.name
    if digest(ARCHIVE) != ARCHIVE_SHA or digest(REWRITE) != REWRITE_SHA or digest(history) != HISTORY_SHA:
        raise ValueError("Changed source data")
    rows = read_jsonl(REWRITE)
    restore_content_paths(rows, read_jsonl(history))
    return [r for r in rows if r["operation"] == CONTENT]


def build():
    old = source_rows()
    corpus = {t["sample_id"]: t for t in json.loads((ROOT/"data/locomo10.json").read_bytes())
              if t["sample_id"] in FIT | {HOLDOUT}}
    times = {s: dates(t["conversation"]) for s, t in corpus.items()}
    graphs = {s: (key, Graph(json.loads(raw))) for s, key, raw in members(ARCHIVE, True) if s in corpus}
    reviews = json.loads((OUT/"reviews.json").read_bytes())
    def key(r):
        return r["s"], r["q"], r["seq"], r["mid"]
    checked = {key(r): r for r in reviews}
    if len(checked) != len(reviews) or any(r["s"] not in FIT for r in reviews):
        raise ValueError("Duplicate or non-training reviews")
    known, used = set(), defaultdict(set)
    covered = set()
    for row in old:
        s, q, x = row["sample_id"], row["question_id"], row["inputs"]
        known.add(identity(s, q, x))
        used[s, q, row["round"]].add(x["candidate"]["content"])
        if x["visible_evidence"] or x["explored_paths"]:
            covered.add((s, q))
    pool = defaultdict(list)
    for s, q, raw in members(ARCHIVE, False):
        if s not in corpus:
            continue
        trace = json.loads(raw)
        qa = corpus[s]["qa"][q-1]
        if (s, q, graphs[s][0], qa["question"], qa["category"], "complete") != (
                trace["sample_id"], trace["question_id"], trace["cache_sha256"],
                trace["question"], trace["category"], trace["status"]):
            raise ValueError("Mismatched trajectory")
        if trace["category"] == 5:
            continue
        graph = graphs[s][1]
        for r in observations(trace, graph):
            if graph.nodes[r["mid"]]["text"] not in used[s, q, r["r"]]:
                pool[s, q].append(r)
    report = dict(rewrite_sha256=REWRITE_SHA, history_sha256=HISTORY_SHA, archive_sha256=ARCHIVE_SHA,
                  review_sha256=digest(OUT/"reviews.json"))
    for split, owners in (("fit", FIT), ("internal", {HOLDOUT})):
        original = [r for r in old if r["sample_id"] in owners]
        n_hist = sum(bool(r["inputs"]["visible_evidence"] or r["inputs"]["explored_paths"])
                     for r in original) // 3
        initial = len(original)//3 - n_hist
        available = []
        for pair, options in sorted(pool.items()):
            if pair[0] in owners:
                random.Random(str(pair)).shuffle(options)
                for i, r in enumerate(options):
                    available.append((0 if key(r) in checked else 1, i + int(pair in covered), r))
        random.Random(7).shuffle(available)
        available.sort(key=lambda x: x[:2])
        pending, audit, review, labeled = [], [], [], []
        seen_anchor = set()
        for _, _, r in available:
            if len(audit) == initial - n_hist:
                break
            s, q, mid = r["s"], r["q"], r["mid"]
            graph = graphs[s][1]
            qa = corpus[s]["qa"][q-1]
            state, node = state_of(r, qa["question"], graph, times[s])
            taken = used[s, q, r["r"]]
            if ((s, q, mid) in seen_anchor or node(mid)["content"] in taken
                    or node(mid) in state["visible_evidence"]):
                continue
            spec = checked.get(key(r))
            if spec:
                if any(spec[k] != v for k, v in r.items()):
                    raise ValueError("Review history or observation changed")
                opts = [c["mid"] for c in spec["choices"]]
            else:
                opts = [mid] + alternatives(r, qa["question"], graph, taken, qa["evidence"])
            if len(opts) != 3:
                continue
            if (opts[0] != mid or len({graph.origin(m) for m in opts}) != 3
                    or len({node(m)["content"] for m in opts}) != 3
                    or any(node(m) in state["visible_evidence"] or node(m)["content"] in taken for m in opts)):
                raise ValueError("Invalid CONTENT candidates")
            keys = {identity(s, q, dict(**state, candidate=node(m))) for m in opts}
            if keys & known:
                continue
            known.update(keys)
            seen_anchor.add((s, q, mid))
            taken.update(node(m)["content"] for m in opts)
            gid = f"{s}/q{q:04d}/content{r['seq']:04d}-{mid}"
            order = list(range(3))
            random.Random(gid).shuffle(order)
            for i, idx in enumerate(order):
                row = dict(sample_id=s, question_id=q, group_id=gid, option=i, category=qa["category"],
                           operation=CONTENT, round=r["r"], seq=r["seq"],
                           inputs=dict(**state, candidate=node(opts[idx])))
                if spec:
                    labeled.append(dict(**row, judgment=spec["choices"][idx]["judgment"]))
                else:
                    pending.append(row)
            if spec:
                checked.pop(key(r))
            else:
                review.append(dict(group_id=gid, reference=qa.get("answer"), **state,
                                   choices=[node(opts[idx]) for idx in order]))
            audit.append(dict(group_id=gid, sample_id=s, question_id=q, seq=r["seq"], round_start=r["b"],
                              visible_ids=r["ids"], observed_option=order.index(0),
                              candidate_ids=[opts[idx] for idx in order], returned_ids=r["returned"],
                              reviewed=bool(spec)))
        if len(audit) + n_hist != initial or (split == "fit" and checked):
            raise ValueError(f"{split}: only {len(audit)} eligible groups, unmatched reviews {len(checked)}")
        files = {"pending": pending, "audit": audit, "review": review}
        if labeled:
            files["semantic"] = labeled
        for suffix, records in files.items():
            with gzip.GzipFile(OUT/f"{split}.{suffix}.jsonl.gz", "wb", mtime=0) as f:
                for record in records:
                    write_line(f, record)
        before = {p for p in covered if p[0] in owners}
        report[split] = dict(initial_groups=initial, previous_history_groups=n_hist, added_groups=len(audit),
                             reviewed_groups=len(labeled)//3, pending_groups=len(pending)//3,
                             previous_questions=len(before), questions=len(before | {(s,q) for s,q,_ in seen_anchor}),
                             reviewed_positives=sum(r["judgment"]["delta_utility"] > 0 for r in labeled),
                             reviewed_critical=sum(r["judgment"]["delta_utility"] >= .30 for r in labeled),
                             by_conversation=Counter(a["sample_id"] for a in audit))
    report["files"] = {p.name: digest(p) for p in sorted(OUT.glob("*.jsonl.gz"))}
    (OUT/"manifest.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
