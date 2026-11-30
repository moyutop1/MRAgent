import argparse
import json
import re
from collections import Counter
from pathlib import Path


ORIGIN_RE = re.compile(r"D\d+:\d+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "but",
    "by", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "hers", "him", "his", "how", "i", "in", "is", "it", "its",
    "joanna", "nate", "no", "not", "of", "on", "or", "she", "that", "the",
    "their", "them", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "yes", "you",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def origins(value):
    return set(ORIGIN_RE.findall(str(value or "")))


def child_key(child):
    return (child.get("origin"), child.get("text"))


def parent_key(parent):
    return (
        parent.get("parent_id"),
        parent.get("rewrite_content"),
        tuple(parent.get("child_ids") or []),
    )


def projected_child(child):
    return {
        "id": child.get("id"),
        "origin": child.get("origin"),
        "text": child.get("text"),
    }


def projected_parent(parent):
    return {
        "parent_id": parent["parent_id"],
        "rewrite_content": parent["rewrite_content"],
    }


def load_rewrites(path):
    rewrites = {}
    for row in read_jsonl(path):
        if len(row) != 1:
            raise ValueError(f"rewrite row must contain one session: {row.keys()}")
        session_id, rewrite = next(iter(row.items()))
        rewrites[session_id] = rewrite
    return rewrites


def audit_decisions(session_id, records, rewrite):
    errors = []
    accepted_children = []
    accepted_parents = []
    window_baseline = []
    current_window = None
    kept_child_counts = Counter()
    kept_parent_counts = Counter()

    for expected_sequence, record in enumerate(records, start=1):
        location = f"{session_id}:{expected_sequence}"
        if record.get("sequence") != expected_sequence:
            errors.append(f"{location} sequence={record.get('sequence')}")
        utility = record["utility"]
        expected_label = int(utility["keep"])
        if record.get("label") != expected_label:
            errors.append(f"{location} label disagrees with utility.keep")
        if expected_label != int(utility["marginal_utility"] > 0):
            errors.append(f"{location} keep disagrees with marginal_utility")

        state = record["memory_state"]
        judge = record["judge_input"]
        candidate_type = record["candidate_type"]
        if candidate_type == "child":
            if judge["candidate"] != projected_child(state["candidate"]):
                errors.append(f"{location} child candidate projection mismatch")
            if judge["selected_set"] != [
                projected_child(item) for item in state["selected_set"]
            ]:
                errors.append(f"{location} child selected projection mismatch")
            if not origins(state["candidate"].get("origin")).issubset(
                origins(judge["source"])
            ):
                errors.append(f"{location} candidate origin outside source window")

            window = (
                record["window"]["start_origin"],
                record["window"]["end_origin"],
            )
            if window != current_window:
                current_window = window
                window_baseline = list(accepted_children)
            expected_selected = (
                window_baseline
                if record["candidate_stage"] == "coverage_recovery"
                else accepted_children
            )
            if [child_key(item) for item in state["selected_set"]] != [
                child_key(item) for item in expected_selected
            ]:
                errors.append(f"{location} selected child state is out of sequence")
            if expected_label:
                accepted_children.append(state["candidate"])
                kept_child_counts[child_key(state["candidate"])] += 1
        elif candidate_type == "parent":
            if judge["candidate"] != state["candidate"]:
                errors.append(f"{location} parent candidate projection mismatch")
            if judge["selected_set"] != [
                projected_parent(item) for item in state["selected_set"]
            ]:
                errors.append(f"{location} parent selected projection mismatch")
            if [parent_key(item) for item in state["selected_set"]] != [
                parent_key(item) for item in accepted_parents
            ]:
                errors.append(f"{location} selected parent state is out of sequence")
            if expected_label:
                accepted_parents.append(state["candidate"])
                kept_parent_counts[parent_key(state["candidate"])] += 1

    rewrite_child_counts = Counter(child_key(item) for item in rewrite["sentence"])
    rewrite_parent_counts = Counter(parent_key(item) for item in rewrite["parent_nodes"])
    if kept_child_counts != rewrite_child_counts:
        errors.append(
            f"{session_id} kept child decisions differ from rewrite: "
            f"missing={list((kept_child_counts - rewrite_child_counts).elements())[:5]} "
            f"extra={list((rewrite_child_counts - kept_child_counts).elements())[:5]}"
        )
    if kept_parent_counts != rewrite_parent_counts:
        errors.append(
            f"{session_id} kept parent decisions differ from rewrite: "
            f"missing={list((kept_parent_counts - rewrite_parent_counts).elements())[:5]} "
            f"extra={list((rewrite_parent_counts - kept_parent_counts).elements())[:5]}"
        )
    return errors


def audit_rewrite_structure(sample, rewrites):
    errors = []
    raw_origins = {
        turn["dia_id"]
        for key, session in sample["conversation"].items()
        if key.startswith("session_") and not key.endswith("_date_time")
        for turn in session
    }
    for session_id, rewrite in rewrites.items():
        children = rewrite.get("sentence") or []
        child_ids = [child["id"] for child in children]
        if len(child_ids) != len(set(child_ids)):
            errors.append(f"{session_id} has duplicate child ids")
        for child in children:
            unknown = origins(child.get("origin")) - raw_origins
            if unknown:
                errors.append(f"{session_id}:{child['id']} unknown origins={sorted(unknown)}")
        child_id_set = set(child_ids)
        parent_ids = set()
        for parent in rewrite.get("parent_nodes") or []:
            parent_id = parent["parent_id"]
            if parent_id in parent_ids:
                errors.append(f"{session_id} duplicate parent id={parent_id}")
            parent_ids.add(parent_id)
            unknown = set(parent["child_ids"]) - child_id_set
            if unknown:
                errors.append(f"{session_id}:{parent_id} unknown child ids={sorted(unknown)}")
        for child in children:
            if child.get("parent_id") and child["parent_id"] not in parent_ids:
                errors.append(
                    f"{session_id}:{child['id']} missing parent={child['parent_id']}"
                )
    return errors


def content_tokens(text):
    return {
        token for token in TOKEN_RE.findall(str(text).lower())
        if token not in STOP_WORDS and len(token) > 1
    }


def evidence_audit(sample, rewrites, decisions, exclude_categories):
    children = [
        child
        for rewrite in rewrites.values()
        for child in rewrite.get("sentence") or []
    ]
    child_origins = [(child, origins(child.get("origin"))) for child in children]
    all_memory_text = " ".join(
        [child["text"] for child in children]
        + [
            parent["rewrite_content"]
            for rewrite in rewrites.values()
            for parent in rewrite.get("parent_nodes") or []
        ]
    )
    all_memory_tokens = content_tokens(all_memory_text)
    parents_by_child = {
        child_id: parent
        for rewrite in rewrites.values()
        for parent in rewrite.get("parent_nodes") or []
        for child_id in parent.get("child_ids") or []
    }
    raw_turns = {
        turn["dia_id"]: turn
        for key, session in sample["conversation"].items()
        if key.startswith("session_") and not key.endswith("_date_time")
        for turn in session
    }
    results = []
    for qa_index, qa in enumerate(sample["qa"], start=1):
        if str(qa["category"]) in exclude_categories:
            continue
        stated_gold = set(qa.get("evidence") or [])
        gold = stated_gold & set(raw_turns)
        matched = [
            child for child, child_origin_set in child_origins
            if child_origin_set & gold
        ]
        covered = set().union(*[
            origins(child.get("origin")) & gold for child in matched
        ]) if matched else set()
        texts = [child["text"] for child in matched]
        texts.extend(
            parents_by_child[child["id"]]["rewrite_content"]
            for child in matched if child["id"] in parents_by_child
        )
        answer_tokens = content_tokens(qa["answer"])
        memory_tokens = content_tokens(" ".join(texts))
        overlap = (
            len(answer_tokens & memory_tokens) / len(answer_tokens)
            if answer_tokens else 1.0
        )
        global_overlap = (
            len(answer_tokens & all_memory_tokens) / len(answer_tokens)
            if answer_tokens else 1.0
        )
        dropped = []
        for record in decisions:
            if (
                record.get("operation") != "WRITE"
                or record.get("candidate_type") != "child"
                or record.get("label") != 0
                or not origins(record["judge_input"]["candidate"].get("origin")) & gold
            ):
                continue
            candidate = record["judge_input"]["candidate"]
            gained_tokens = content_tokens(candidate["text"]) & (
                answer_tokens - memory_tokens
            )
            if gained_tokens:
                dropped.append({
                    "session_id": record["session_id"],
                    "sequence": record["sequence"],
                    "candidate_stage": record["candidate_stage"],
                    "candidate": candidate,
                    "gained_answer_tokens": sorted(gained_tokens),
                })
        visual_queries = [
            raw_turns[item].get("query")
            for item in sorted(gold)
            if raw_turns[item].get("query")
        ]
        visual_query_tokens = content_tokens(" ".join(visual_queries))
        results.append({
            "qa_index": qa_index,
            "category": qa["category"],
            "question": qa["question"],
            "answer": qa["answer"],
            "evidence": sorted(stated_gold),
            "invalid_evidence": sorted(stated_gold - set(raw_turns)),
            "covered_evidence": sorted(covered),
            "missing_evidence": sorted(gold - covered),
            "raw_evidence": [raw_turns[item]["text"] for item in sorted(gold)],
            "visual_queries": visual_queries,
            "matched_memories": texts,
            "answer_token_coverage": round(overlap, 4),
            "missing_answer_tokens": sorted(answer_tokens - memory_tokens),
            "global_answer_token_coverage": round(global_overlap, 4),
            "globally_missing_answer_tokens": sorted(
                answer_tokens - all_memory_tokens
            ),
            "answer_tokens_only_in_visual_query": sorted(
                (answer_tokens & visual_query_tokens) - memory_tokens
            ),
            "dropped_answer_candidates": dropped,
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset_locomo.json")
    parser.add_argument("--dump_dir", default="utility/locomo/conv-42")
    parser.add_argument("--sample", default="conv-42")
    parser.add_argument("--exclude_categories", default="5")
    parser.add_argument("--output")
    args = parser.parse_args()

    with open(args.dataset, encoding="utf-8") as source:
        sample = next(item for item in json.load(source) if item["sample_id"] == args.sample)
    dump_dir = Path(args.dump_dir)
    rewrites = load_rewrites(dump_dir / f"{args.sample}_rewrite.jsonl")
    decision_paths = {
        path.name.split("_write_decisions", 1)[0]: path
        for path in dump_dir.glob("session_*_write_decisions.jsonl")
    }
    expected_sessions = [
        key for key in sample["conversation"]
        if re.fullmatch(r"session_\d+", key)
    ]
    decision_errors = []
    for session_id, path in sorted(decision_paths.items(), key=lambda item: int(item[0].split("_")[1])):
        decision_errors.extend(
            audit_decisions(session_id, read_jsonl(path), rewrites[session_id])
        )
    decisions = [
        record
        for path in decision_paths.values()
        for record in read_jsonl(path)
    ]
    evidence = evidence_audit(
        sample, rewrites, decisions,
        {item.strip() for item in args.exclude_categories.split(",") if item.strip()},
    )
    report = {
        "sample_id": args.sample,
        "rewrite_sessions": len(rewrites),
        "decision_sessions": len(decision_paths),
        "missing_decision_sessions": [
            session_id for session_id in expected_sessions
            if session_id not in decision_paths
        ],
        "structure_errors": audit_rewrite_structure(sample, rewrites),
        "decision_errors": decision_errors,
        "question_count": len(evidence),
        "questions_with_missing_evidence": [
            item for item in evidence if item["missing_evidence"]
        ],
        "questions_with_invalid_evidence": [
            item for item in evidence if item["invalid_evidence"]
        ],
        "visual_detail_losses": [
            item for item in evidence if item["answer_tokens_only_in_visual_query"]
        ],
        "dropped_gold_detail_candidates": [
            item for item in evidence if item["dropped_answer_candidates"]
        ],
        "low_answer_detail_coverage": [
            item for item in evidence
            if not item["missing_evidence"] and item["answer_token_coverage"] < 0.5
        ],
        "low_global_answer_detail_coverage": [
            item for item in evidence
            if item["global_answer_token_coverage"] < 0.5
        ],
    }
    output = Path(args.output) if args.output else dump_dir / "audit_report.json"
    with output.open("w", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
    print(json.dumps({
        "rewrite_sessions": report["rewrite_sessions"],
        "decision_sessions": report["decision_sessions"],
        "missing_decision_sessions": report["missing_decision_sessions"],
        "structure_errors": len(report["structure_errors"]),
        "decision_errors": len(report["decision_errors"]),
        "questions": report["question_count"],
        "missing_evidence": len(report["questions_with_missing_evidence"]),
        "invalid_evidence": len(report["questions_with_invalid_evidence"]),
        "visual_detail_losses": len(report["visual_detail_losses"]),
        "dropped_gold_detail_candidates": len(report["dropped_gold_detail_candidates"]),
        "low_answer_detail_coverage": len(report["low_answer_detail_coverage"]),
        "low_global_answer_detail_coverage": len(
            report["low_global_answer_detail_coverage"]
        ),
        "report": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
