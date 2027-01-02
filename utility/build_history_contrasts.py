"""Build a fit-only, additive contrast set. Requires the local reviewed v1.11 release."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import random
import re
import zipfile

from utility import retrieve_v17, retrieve_v18, retrieve_v110
from utility.build_expand_balance import ARCHIVE, ARCHIVE_SHA, BASE, FIT, Graph, ROOT, dates, digest, members, visible_ids
from utility.build_retrieve_lifecycle_data import CONTENT
from utility.write_lifecycle_data import read_jsonl

REVIEW = BASE / "review_v1_11"
RELEASE = BASE / "history_contrasts_v1.zip"
FIT_SHA = "541c17d7a21d9d426d6c25dd1fe4fbe4c763f8c43885344e80e3ab548c2b5e42"
EPOCH_SHA = "9fa5e4136b20eadb66819b1ba983d38b719165c4d6a31e0d46a082ca324ca8da"
# Initial positives reviewed again at these specific observed nonempty histories.
# q70 purpose (focus on business), q72 dancers' growth, q98 family film night.
REVIEWED_RETURNS = {("conv-30", 70, "D15:2-2", 22), ("conv-30", 72, "D13:6-1", 48),
                    ("conv-43", 98, "D8:18-1", 29)}


def key(r):
    return r["group_id"] + "/" + str(r["option"])


def token(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(x):
    return hashlib.sha256(token(x).encode()).hexdigest()


def identity(r):
    return r["sample_id"], r["question_id"], r["inputs"]["question"], token(r["inputs"]["candidate"])


def match_ids():
    ids = {key(r): r["candidate_ids"][0] for r in read_jsonl(BASE / "semantic_v1_3/lineage.jsonl.gz")
           if len(r["candidate_ids"]) == 1}
    for r in read_jsonl(BASE / "content_balance_v1/fit.audit.jsonl.gz"):
        for i, mid in enumerate(r["candidate_ids"]):
            ids[r["group_id"] + "/" + str(i)] = mid
    for r in read_jsonl(BASE / "content_pairs_v1/fit.audit.jsonl.gz"):
        for k in r["cases"]:
            ids[k] = r["candidate_id"]
    return ids


def traces(positives):
    """Index actual tool returns, with state strictly from the start of that round."""
    if digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    ids = match_ids()
    dataset = {r["sample_id"]: r for r in json.loads((ROOT / "data/dataset_locomo.json").read_bytes())
               if r["sample_id"] in FIT}
    graphs = {s: (sha, Graph(json.loads(raw))) for s, sha, raw in members(ARCHIVE, True) if s in FIT}
    texts, matched = {}, {}
    for s in FIT:
        source = dataset[s]["conversation"]
        days = dates(source)
        turns = {t["dia_id"]: t for k, v in source.items() if re.fullmatch(r"session_\d+", k) for t in v}
        ref = json.loads((BASE / f"references_v1/{s}.graph.json").read_bytes())
        file = next((ROOT / "data/locomo/MRAgent_baseline").glob(s + "_rewrite.json*"))
        with file.open(encoding="utf-8-sig") as f:
            base = {n["id"]: n for line in f for se in json.loads(line).values() for n in se["sentence"]}
        for mid, node in graphs[s][1].nodes.items():
            origin = node["origin"]
            turn = turns[origin]
            prefix = turn["speaker"] + ":" + turn["text"].strip()
            if (not " ".join(node["raw_text"].split()).startswith(" ".join(prefix.split()))
                    or ref[mid]["origin"] != origin):
                raise ValueError((s, mid, "LoCoMo mismatch"))
            matched[s, mid] = mid in base and all(node[k] == base[mid][k] for k in ("text", "origin", "time", "tag"))
            texts[s, mid] = dict(content=ref[mid]["text"], time=days[origin])
    wanted = defaultdict(set)
    for r in positives:
        s = r["sample_id"]
        mid = ids[key(r).replace("/qt/", "/")]
        if texts[s, mid] != r["inputs"]["candidate"]:
            raise ValueError(f"Candidate source mismatch at {key(r)}")
        if not r["group_id"].endswith("/qt"):
            wanted[s, r["question_id"]].add(mid)
    observed = defaultdict(list)
    for s, q, raw in members(ARCHIVE, False):
        if (s, q) not in wanted:
            continue
        sha, graph = graphs[s]
        trace = json.loads(raw)
        if (trace["cache_sha256"] != sha or trace["status"] != "complete"
                or trace["question"].strip() != dataset[s]["qa"][q-1]["question"].strip()):
            raise ValueError((s, q))
        starts, paths = {}, []
        for e in trace["events"]:
            n = e["round"]
            if e["kind"] == "round_start":
                starts[n] = visible_ids(e["visible_messages"], graph), paths.copy()
            if e["kind"] == "event_by_tag" and e["returned_content_ids"]:
                paths.append([e["cue"], e["tag"]])
            if not n or e["kind"] != "tool_result":
                continue
            history, prior = starts[n]
            if not history:
                continue
            returned = visible_ids([dict(role="tool", content=e["observation"])], graph)
            for m in returned:
                if m not in wanted[s, q] or not all(matched[s, item] for item in [m, *history]):
                    continue
                x = dict(question=trace["question"], candidate=texts[s, m],
                         visible_evidence=[texts[s, item] for item in history], explored_paths=prior)
                observed[s, q, m].append((n, e["seq"], x, history))
    return ids, observed


def real_pair(row, ids, observed, labels):
    s, q = row["sample_id"], row["question_id"]
    if row["group_id"].endswith("/qt"):
        return None
    mid = ids[key(row)]
    returns = observed[s, q, mid]
    for n, seq, x, h in returns:
        if (x["question"] != row["inputs"]["question"] or x["candidate"] != row["inputs"]["candidate"]
                or x["candidate"]["content"] in {v["content"] for v in x["visible_evidence"]}):
            continue
        if row["inputs"]["visible_evidence"] and x != row["inputs"]:
            continue
        if labels.get(fingerprint(x)) != {True} and (s, q, mid, seq) not in REVIEWED_RETURNS:
            continue
        if False in labels.get(fingerprint(x), set()):
            continue
        for later, end, y, h2 in returns:
            if (later > n and end > seq and mid in h2 and set(h) <= set(h2)
                    and True not in labels.get(fingerprint(y), set())):
                return dict(source="trace", before=x, after=y, mid=mid,
                            rounds=[n, later], events=[seq, end], visible_ids=[h, h2])
    return None


def contrast(row, prior, negatives, labels, ids):
    """Fix H and paths. Change only the presence of this exact dated candidate."""
    x = row["inputs"]
    s = row["sample_id"]
    mid = ids[key(row).replace("/qt/", "/")]

    def choices():
        if x["visible_evidence"]:
            yield x, "existing_history", [key(row)]
            return
        for v in prior[identity(row)]:
            yield v["inputs"], "matched_positive", [key(v)]
        # Prefer a different, already judged off-target candidate for this question.
        # Otherwise select a lexically distant off-target from the same conversation.
        def rank(v):
            common = words & set(re.findall("[a-z0-9]+", v["inputs"]["candidate"]["content"].lower()))
            return (v["question_id"] != row["question_id"], len(common),
                    v["group_id"] != row["group_id"])
        words = set(re.findall("[a-z0-9]+", (x["question"] + " " + x["candidate"]["content"]).lower()))
        rng = random.Random(key(row))
        options = list(negatives[s])
        rng.shuffle(options)
        same, other = [], []
        for v in sorted(options, key=rank):
            c = v["inputs"]["candidate"]
            if c["content"] == x["candidate"]["content"] or ids[key(v)].split("-")[0] == mid.split("-")[0]:
                continue
            if v["question_id"] == row["question_id"]:
                if all(c != item for item, _ in same):
                    same.append((c, key(v)))
                continue
            other.append((c, key(v)))
        # Vary history length so presence of a second item is not a perfect proxy for coverage.
        for start in range(len(same)):
            subset = same[start:start+rng.randint(1, 4)]
            yield (dict(x, visible_evidence=[item for item, _ in subset]),
                   "same_question_filler", [k for _, k in subset])
        for c, k in other:
            yield dict(x, visible_evidence=[c]), "same_conversation_filler", [k]

    for before, kind, ref in choices():
        after = dict(before, visible_evidence=before["visible_evidence"] + [before["candidate"]])
        if False not in labels.get(fingerprint(before), set()) and True not in labels.get(fingerprint(after), set()):
            return dict(source="counterfactual", before=before, after=after, mid=mid, basis=kind, history_cases=ref)
    raise ValueError(f"Could not safely pair {key(row)}")


def validate(pair, row):
    x, y = pair["before"], pair["after"]
    h, h2 = x["visible_evidence"], y["visible_evidence"]
    c = x["candidate"]
    if (row["operation"] != CONTENT or row["judgment"]["action"] != "SELECT" or row["sample_id"] not in FIT
            or not h or c["content"] in {v["content"] for v in h} or c not in h2
            or any(t not in h2 for t in h) or set(x) != set(row["inputs"]) or set(y) != set(x)
            or any(x[k] != y[k] or x[k] != row["inputs"][k] for k in ("candidate", "question"))
            or (row["inputs"]["visible_evidence"] and x != row["inputs"])):
        raise ValueError(f"Invalid transition {key(row)}")
    if pair["source"] == "counterfactual":
        if y != dict(x, visible_evidence=h + [c]):
            raise ValueError("Counterfactual changed other inputs")
    elif (pair["source"] != "trace" or pair["rounds"][0] >= pair["rounds"][1]
          or pair["events"][0] >= pair["events"][1] or pair["mid"] not in pair["visible_ids"][1]
          or y["explored_paths"][:len(x["explored_paths"])] != x["explored_paths"]):
        raise ValueError("Bad trace order")


def sources():
    for path, sha in [(REVIEW / "fit.semantic.jsonl.gz", FIT_SHA), (REVIEW / "epochs.jsonl.gz", EPOCH_SHA),
                      (BASE / "references_v1/fit.inputs.jsonl.gz", retrieve_v17.REFERENCE_SHA["fit"])]:
        if digest(path) != sha:
            raise ValueError(f"Unexpected data {path}")
    pool = read_jsonl(REVIEW / "fit.semantic.jsonl.gz")
    old, _ = retrieve_v110.load_pairs(BASE / "content_pairs_v1", [])
    extra = retrieve_v18.subqueries(BASE / "v1_8/subqueries.jsonl", read_jsonl(BASE / "references_v1/fit.inputs.jsonl.gz"))
    return pool, old, extra


def build():
    pool, old, extra = sources()
    rows = pool + old + extra
    pos = [r for r in rows if r["judgment"]["action"] == "SELECT"]
    ids, observed = traces(pos)
    prior, negatives, labels = defaultdict(list), defaultdict(list), defaultdict(set)
    for r in rows:
        if r["operation"] != CONTENT:
            continue
        labels[fingerprint(r["inputs"])].add(r["judgment"]["action"] == "SELECT")
        if r["inputs"]["visible_evidence"] and r["judgment"]["action"] == "SELECT":
            prior[identity(r)].append(r)
    for r in pool:
        if (r["operation"] == CONTENT and not r["inputs"]["visible_evidence"]
                and r["judgment"]["relation_state"] == "off_target" and r["judgment"]["delta_utility"] < 0):
            negatives[r["sample_id"]].append(r)
    pairs, links = {}, {}
    for r in pos:
        p = real_pair(r, ids, observed, labels) or contrast(r, prior, negatives, labels, ids)
        validate(p, r)
        uid = fingerprint([p["before"], p["after"]])
        if uid not in pairs or p["source"] == "trace":
            pairs[uid] = p
        links[key(r)] = uid
    if len(links) != len(pos):
        raise ValueError("Duplicate positive IDs")
    index = io.StringIO()
    out = csv.writer(index)
    out.writerow(["pool", "case", "original_action", "source", "pair"])
    stats = {}
    for name, group in (("review", pool), ("v110", old), ("subqueries", extra)):
        counts = Counter()
        for r in group:
            uid = links.get(key(r), "")
            status = pairs[uid]["source"] if uid else "existing_" + r["judgment"]["action"]
            out.writerow([name, key(r), r["judgment"]["action"], status, uid])
            counts[status] += 1
        stats[name] = counts
    manifest = dict(archive=ARCHIVE_SHA, rows=len(rows), positive_links=len(links), unique_pairs=len(pairs),
                    coverage=stats, sources=Counter(p["source"] for p in pairs.values()),
                    basis=Counter(p.get("basis", "trace") for p in pairs.values()))
    contents = {"fit.semantic.jsonl.gz": (REVIEW / "fit.semantic.jsonl.gz").read_bytes(),
                "epochs.jsonl.gz": (REVIEW / "epochs.jsonl.gz").read_bytes(),
                "coverage.csv": index.getvalue().encode(),
                "links.json": token(links).encode()}
    for kind in ("trace", "counterfactual"):
        contents[kind + ".jsonl"] = "".join(token(dict(uid=u, **p)) + "\n"
                                            for u, p in pairs.items() if p["source"] == kind).encode()
    manifest["files"] = {n: hashlib.sha256(b).hexdigest() for n, b in contents.items()}
    contents["manifest.json"] = json.dumps(manifest, indent=2).encode()
    temp = RELEASE.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w") as z:
        for name, raw in contents.items():
            z.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    temp.replace(RELEASE)
    print(json.dumps(manifest, indent=2))
    print(RELEASE, digest(RELEASE))


if __name__ == "__main__":
    build()
