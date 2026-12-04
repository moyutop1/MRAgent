import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel


DECISION_INSTRUCTIONS = (
    "Should candidate_memory be added to the selected memories for answering "
    "the question? Return true only when it contains evidence useful for a "
    "correct answer and that useful information is not already covered by "
    "selected_memories. Return false when it is irrelevant or redundant."
)
PROMPT_VERSION = "gs1-retrieve-v1"


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def candidate_text(candidate):
    return str(
        candidate.get("content")
        or candidate.get("raw_content")
        or candidate.get("text")
        or ""
    ).strip()


def retrieval_group_id(case_id):
    parts = case_id.split(":")
    index = parts.index("RETRIEVE")
    if len(parts) <= index + 2:
        raise ValueError(f"Malformed RETRIEVE case_id: {case_id}")
    return ":".join(parts[:index + 3])


def build_node_texts(records):
    nodes = {}
    for record in records:
        candidate = record.get("candidate") or {}
        node_id = candidate.get("node_id")
        text = candidate_text(candidate)
        if node_id and text:
            nodes[node_id] = text
    return nodes


def gs1_state(record, node_texts, max_selected):
    candidate = record["candidate"]
    selected_ids = record.get("selected_node_ids") or []
    selected_ids = selected_ids[-max_selected:] if max_selected else []
    selected = [
        {"node_id": node_id, "content": node_texts.get(node_id, "")}
        for node_id in selected_ids
    ]
    cues = [
        {"key": item.get("key"), "tags": item.get("tags") or []}
        for item in record.get("keys_candidates") or []
    ]
    topics = [
        {"topic_id": item.get("topic_id"), "summary": item.get("summary")}
        for item in record.get("similar_topic") or []
    ]
    return {
        "task": "Estimate marginal utility of one candidate memory for retrieval.",
        "question": record["question"],
        "candidate_memory": {
            "content": candidate_text(candidate),
            "event_time": candidate.get("event_time"),
            "conversation_time": candidate.get("conversation_time"),
        },
        "selected_memories": selected,
        "retrieval_cues": cues,
        "retrieved_topics": topics,
    }


def noul_probability(result, question_id="keep"):
    if hasattr(result, "model_dump"):
        result = result.model_dump(mode="json")
    answer = result["answers"][question_id]
    if isinstance(answer, (int, float)):
        return float(answer)
    for key in ("noul", "value", "probability", "p_true"):
        if key in answer:
            return float(answer[key])
    raise KeyError(f"Cannot find Noul probability in answer: {answer}")


def auc(rows):
    positives = [row["probability"] for row in rows if row["label"] == 1]
    negatives = [row["probability"] for row in rows if row["label"] == 0]
    return sum(
        positive > negative or 0.5 * (positive == negative)
        for positive in positives
        for negative in negatives
    ) / (len(positives) * len(negatives))


def metrics(rows, threshold):
    tp = sum(row["label"] == 1 and row["probability"] >= threshold for row in rows)
    tn = sum(row["label"] == 0 and row["probability"] < threshold for row in rows)
    fp = sum(row["label"] == 0 and row["probability"] >= threshold for row in rows)
    fn = sum(row["label"] == 1 and row["probability"] < threshold for row in rows)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "count": len(rows),
        "threshold": threshold,
        "accuracy": (tp + tn) / len(rows),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "positive_rate": (tp + fp) / len(rows),
        "auc": auc(rows),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def best_threshold(rows):
    candidates = [0.0] + sorted({row["probability"] for row in rows}) + [1.000001]
    scored = [(metrics(rows, threshold), threshold) for threshold in candidates]
    return max(
        scored,
        key=lambda item: (
            item[0]["balanced_accuracy"], item[0]["f1"],
            -abs(item[1] - 0.5),
        ),
    )[1]


def group_top1(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    eligible = []
    for group in groups.values():
        positives = sum(row["label"] for row in group)
        if len(group) > 1 and 0 < positives < len(group):
            eligible.append(group)
    if not eligible:
        return None
    return sum(
        max(group, key=lambda row: row["probability"])["label"] == 1
        for group in eligible
    ) / len(eligible)


def validate_rows(rows, split):
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"No completed predictions for split={split}")
    if {row["label"] for row in selected} != {0, 1}:
        raise ValueError(f"Split {split} needs both labels")
    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate open GS1 as a zero-shot RETRIEVE utility model."
    )
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="bigai/GS1-2B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--max_selected", type=int, default=8)
    parser.add_argument(
        "--splits", nargs="+", default=("validation", "test"),
        choices=("train", "validation", "test"),
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.max_selected < 0:
        raise ValueError("--max_selected must be non-negative")

    splits = set(args.splits)
    metadata = [
        record for record in read_jsonl(Path(args.metadata))
        if record.get("operation") == "RETRIEVE"
        and record.get("split") in splits
    ]
    if args.limit:
        metadata = metadata[:args.limit]
    if not metadata:
        raise ValueError("Metadata contains no RETRIEVE records")
    case_ids = [record["case_id"] for record in metadata]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Metadata contains duplicate case_id values")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if output.exists():
        previous = read_jsonl(output)
        incompatible = [
            row for row in previous
            if row.get("model") != args.model
            or row.get("revision") != args.revision
            or row.get("prompt_version") != PROMPT_VERSION
            or row.get("max_selected") != args.max_selected
        ]
        if incompatible:
            raise ValueError(
                "Existing output was produced by a different model, revision, "
                "prompt, or max_selected setting; choose a new output path"
            )
        cached = {
            row["case_id"]: row for row in previous if "probability" in row
        }
    pending = [record for record in metadata if record["case_id"] not in cached]
    node_texts = build_node_texts(metadata)

    if pending:
        model = AutoModel.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=True
        ).eval().to(args.device)
        autocast_enabled = args.device.startswith("cuda") and args.precision == "bf16"
        with output.open("a", encoding="utf-8") as sink:
            for index, record in enumerate(pending, start=1):
                state = gs1_state(record, node_texts, args.max_selected)
                request = {
                    "state": state,
                    "questions": {
                        "keep": {
                            "type": "noul",
                            "instructions": DECISION_INSTRUCTIONS,
                            "criteria": {
                                "true": "Keep candidate_memory because it adds useful evidence.",
                                "false": "Drop candidate_memory because it is irrelevant or redundant.",
                            },
                        }
                    },
                }
                started = time.perf_counter()
                with torch.inference_mode(), torch.autocast(
                    torch.device(args.device).type,
                    dtype=torch.bfloat16, enabled=autocast_enabled,
                    cache_enabled=False,
                ):
                    result = model.decide(**request, precision=args.precision)
                row = {
                    "case_id": record["case_id"],
                    "split": record["split"],
                    "label": int(record["label"]),
                    "group_id": retrieval_group_id(record["case_id"]),
                    "probability": noul_probability(result),
                    "latency_seconds": time.perf_counter() - started,
                    "model": args.model,
                    "revision": args.revision,
                    "prompt_version": PROMPT_VERSION,
                    "max_selected": args.max_selected,
                }
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                cached[row["case_id"]] = row
                print(
                    f"[{index}/{len(pending)}] {row['case_id']} "
                    f"label={row['label']} p={row['probability']:.4f}"
                )

    rows = [cached[case_id] for case_id in case_ids if case_id in cached]
    if args.limit:
        print(f"smoke run completed: {len(rows)} predictions; metrics skipped")
        print(f"predictions: {output}")
        return
    validation = validate_rows(rows, "validation")
    test = validate_rows(rows, "test")
    threshold = best_threshold(validation)
    summary = {
        "model": args.model,
        "revision": args.revision,
        "prompt_version": PROMPT_VERSION,
        "validation": metrics(validation, threshold),
        "test": metrics(test, threshold),
        "validation_retrieval_top1_accuracy": group_top1(validation),
        "test_retrieval_top1_accuracy": group_top1(test),
    }
    metrics_path = output.with_suffix(output.suffix + ".metrics.json")
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"predictions: {output}")
    print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
