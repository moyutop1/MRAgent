"""Measure validation candidate recall before RETRIEVE admission. No LLM calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from utility.run_write_v9 import BGE, GROUPS, ROOT, SHA256

REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SNAPSHOT = BGE / "snapshots" / REVISION
RUN = ROOT / "result/utility/write_v9/B_full_seed7"
OUT = ROOT / "result/utility/retrieve_recall_v1"
KS = (10, 20, 50, 100, 200, 300, 500, 800, 1000)


def load_validation():
    manifest = json.loads(Path(__file__).with_name(
        "locomo_write_lifecycle_split_v6.json").read_text(encoding="utf8"))
    samples = set(manifest["validation_samples"])
    if samples != {"conv-42", "conv-48"} or samples.intersection(manifest["test_samples"]):
        raise ValueError("Expected the fixed v9 validation split")
    if hashlib.sha256(GROUPS.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected v9 release")
    metadata = json.loads((RUN / "validation_metrics.json").read_text(encoding="utf8"))
    if metadata["checkpoint_epoch"] != 6:
        raise ValueError("Expected B_full_seed7 validation export from epoch 6")
    actions = {}
    with (RUN / "validation_predictions.jsonl").open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            if r["split"] != "validation" or r["sample_id"] not in samples:
                raise ValueError("Expected only validation predictions")
            if r["pair_role"] != "natural":
                continue
            key = r["case_id"]
            if key in actions or r["prediction"] != int(r["delta_prediction"] > 0):
                raise ValueError(f"Duplicate or inconsistent decision {key}")
            actions[key] = r["prediction"]

    banks = {sid: {"full": [], "write": []} for sid in samples}
    with gzip.open(GROUPS, "rt", encoding="utf8") as stream:
        for g in map(json.loads, stream):
            sid = g["sample_id"]
            if sid not in samples or g["state_variant"] != "natural":
                continue
            node = dict(g["proposal"], source_origin=g["source"]["origin"])
            banks[sid]["full"].append(node)
            prefix = g["group_id"] + ":WRITE_"
            cues = [cue for i, cue in enumerate(node["cues"])
                    if actions.pop(prefix + f"CUE:{i}")]
            if actions.pop(prefix + "CONTENT"):
                banks[sid]["write"].append(dict(node, cues=cues))
    if actions:
        raise ValueError("Unused WRITE predictions")
    data = json.loads((ROOT / "data/dataset_locomo.json").read_text(encoding="utf8"))
    cases = {s["sample_id"]: s for s in data if s["sample_id"] in samples}
    if cases.keys() != samples:
        raise ValueError("Missing validation conversation")
    return cases, banks


def views(node):
    # Keep all fields bound to one memory. No gold, route, ID or answer text.
    return {"content": node["content"],
            "ctc": " | ".join([*node["cues"], node["tag"], node["content"]])}


def encode(cases, banks, batch_size):
    if not (SNAPSHOT / "config.json").is_file():
        raise FileNotFoundError(f"Missing local WRITE snapshot {SNAPSHOT}")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(SNAPSHOT), device="cuda")
    texts = {q["question"] for s in cases.values() for q in s["qa"]}
    texts.update(t for bank in banks.values() for nodes in bank.values()
                 for node in nodes for t in views(node).values())
    texts = sorted(texts)
    vectors = model.encode([s.replace("\n", " ").strip() for s in texts],
                           batch_size=batch_size, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=True)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid BGE embeddings")
    return dict(zip(texts, vectors))


def rankings(questions, nodes, embeddings):
    """Exhaustive cosine scores. Interleave unique nodes at equal total K."""
    queries = np.stack([embeddings[q] for q in questions])
    orders = {}
    for route in ("content", "ctc"):
        docs = np.stack([embeddings[views(n)[route]] for n in nodes])
        orders[route] = np.argsort(-(queries @ docs.T), axis=1, kind="stable")
    for content, ctc in zip(orders["content"], orders["ctc"]):
        merged = dict.fromkeys(i for pair in zip(content, ctc) for i in pair)
        yield {"content": content.tolist(), "ctc": ctc.tolist(),
               "union": [int(i) for i in merged]}


def audit_one(sid, index, qa, valid_ids, nodes, order):
    gold = set(qa["evidence"])
    if not gold:
        raise ValueError(f"No evidence for {sid} question {index}")
    first = {}
    relevant = []
    for rank, i in enumerate(order, 1):
        origin = nodes[i]["origin"]
        if origin in gold and origin in valid_ids:
            first.setdefault(origin, rank)
            relevant.append(rank)
    return dict(sample=sid, question_index=index, question=qa["question"],
                category=qa["category"], nodes=len(order), gold=sorted(gold),
                invalid=sorted(gold - valid_ids), absent=sorted((gold & valid_ids) - first.keys()),
                first_rank=first, matching_node_ranks=relevant)


def metrics(rows, k):
    """Strict denominator includes invalid references. Indexed excludes upstream losses."""
    gold = sum(len(r["gold"]) for r in rows)
    indexed = sum(len(r["first_rank"]) for r in rows)
    hit = sum(rank <= k for r in rows for rank in r["first_rank"].values())
    complete = sum(all(i <= k for i in r["first_rank"].values()) and
                   not r["invalid"] and not r["absent"] for r in rows)
    size = sum(min(k, r["nodes"]) for r in rows)
    return dict(questions=len(rows), references=gold, indexed=indexed, hits=hit,
                strict_recall=hit / gold, indexed_recall=hit / indexed if indexed else None,
                complete_questions=complete, complete_rate=complete / len(rows),
                search_misses=indexed - hit, mean_candidates=size / len(rows),
                origin_precision=sum(i <= k for r in rows for i in r["matching_node_ranks"]) / size)


def summarize(rows, inventory):
    slices = defaultdict(list)
    for r in rows:
        if r["category"] == 5:
            slices["adversarial"].append(r)
            continue
        for label in ("main", r["sample"], f"category_{r['category']}",
                      "multi_origin" if len(r["gold"]) > 1 else "single_origin"):
            slices[label].append(r)
    result = {}
    for label, group in slices.items():
        limit = max(r["nodes"] for r in group)
        result[label] = dict(
            invalid=sum(len(r["invalid"]) for r in group),
            absent=sum(len(r["absent"]) for r in group),
            ceiling=metrics(group, limit))
        if not inventory:
            result[label].update(
                min_k_for_all_indexed=max((i for r in group for i in r["first_rank"].values()),
                                          default=None),
                by_k={k: metrics(group, k) for k in KS})
    return result


def evaluate(cases, banks, embeddings, out):
    inventory = embeddings is None
    out.mkdir(parents=True, exist_ok=True)
    all_rows = defaultdict(list)
    prefix = "inventory" if inventory else "recall"
    with gzip.open(out / f"{prefix}_evidence.jsonl.gz", "wt", encoding="utf8") as audit, \
            gzip.open(out / f"{prefix}_nodes.jsonl.gz", "wt", encoding="utf8") as catalog:
        for sid, case in sorted(cases.items()):
            valid = {turn["dia_id"] for turns in case["conversation"].values()
                     if isinstance(turns, list) for turn in turns}
            questions = [q["question"] for q in case["qa"]]
            for bank, nodes in banks[sid].items():
                for node in nodes:
                    print(json.dumps(dict(bank=bank, **node)), file=catalog)
                orders = (dict(inventory=range(len(nodes))) for _ in questions) if inventory \
                    else rankings(questions, nodes, embeddings)
                for i, routes in enumerate(orders):
                    for route, order in routes.items():
                        r = audit_one(sid, i, case["qa"][i], valid, nodes, order)
                        all_rows[bank, route].append(r)
                        item = dict(r, bank=bank, route=route)
                        if inventory:
                            item["indexed_origins"] = sorted(item.pop("first_rank"))
                            item.pop("matching_node_ranks")
                        print(json.dumps(item), file=audit)
                        if not inventory:
                            yield dict(sample=sid, question_index=i, question=questions[i],
                                       bank=bank, route=route,
                                       ranked_ids=[nodes[j]["memory_id"] for j in order])
    report = {"snapshot": None if inventory else str(SNAPSHOT),
              "split": "validation", "write_epoch": 6,
              "node_counts": {s: {b: len(v) for b, v in bank.items()} for s, bank in banks.items()},
              "results": {}}
    for (bank, route), rows in all_rows.items():
        summary = summarize(rows, inventory)
        report["results"][bank + "/" + route] = summary
        main = summary["main"]
        print(bank, route, "main ceiling", main["ceiling"], flush=True)
        if not inventory:
            print("Minimum K covering all indexed references:", main["min_k_for_all_indexed"])
            for k, m in main["by_k"].items():
                print(f"  K={k} hits={m['hits']}/{m['references']} "
                      f"complete={m['complete_questions']}/{m['questions']} "
                      f"search_misses={m['search_misses']}")
    (out / f"{prefix}_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true", help="No encoder or ranking")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cases, banks = load_validation()
    if args.inventory_only:
        list(evaluate(cases, banks, None, args.output))
        return
    vectors = encode(cases, banks, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output / "candidate_rankings.jsonl.gz", "wt", encoding="utf8") as f:
        for row in evaluate(cases, banks, vectors, args.output):
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
