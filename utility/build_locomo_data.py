import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from llm.rag_utils import get_embeddings
from utility.evaluator import temporal_features
from utility.retrieval_groups import (
    greedy_retrieval_stages,
    stratified_question_splits,
    top_scored_indices,
)


ALLOWED_CANDIDATE_FIELDS = {
    "node_id", "content", "origin", "conversation_time",
}
FULL_GROUP_SCHEMA = "remaining-positives-all-negatives-node-only-v3"


def encode(texts, times):
    return np.concatenate((
        get_embeddings(texts), np.asarray(times, dtype=np.float32)
    ), axis=1).astype(np.float32)


def load_cases(patterns):
    paths = [match for pattern in patterns for match in glob.glob(pattern)]
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise ValueError("No files matched --candidate_results")
    cases = []
    for path in paths:
        with open(path, encoding="utf-8") as source:
            cases.extend(json.loads(line) for line in source if line.strip())
    return cases, paths


def split_cases(cases, seed):
    """Stratify questions by sample/category without splitting a candidate group."""
    strata = defaultdict(list)
    for index, case in enumerate(cases):
        strata[(case["sample"], str(case.get("category")))].append(index)

    splits = stratified_question_splits(strata, seed)

    missing = set(range(len(cases))) - set(splits)
    if missing:
        raise ValueError(f"Cases missing a split: {sorted(missing)}")
    return splits


def validate_case(case, case_index):
    candidates = case["retrieval"].get("candidates") or []
    evidence = list(dict.fromkeys(case.get("evidence") or []))
    if not candidates:
        raise ValueError(f"Case {case_index} has no candidates")
    if not evidence:
        raise ValueError(f"Case {case_index} has no gold evidence")

    origins = []
    for candidate in candidates:
        extra = set(candidate) - ALLOWED_CANDIDATE_FIELDS
        if extra:
            raise ValueError(
                f"Case {case_index} candidate {candidate.get('node_id')} has "
                f"forbidden fields: {sorted(extra)}"
            )
        if not str(candidate.get("content") or "").strip():
            raise ValueError(f"Case {case_index} has an empty candidate content")
        if not candidate.get("conversation_time"):
            raise ValueError(
                f"Case {case_index} candidate {candidate.get('node_id')} "
                "has no conversation_time"
            )
        origins.append(candidate["origin"])

    duplicate_origins = [
        origin for origin, count in Counter(origins).items() if count > 1
    ]
    if duplicate_origins:
        raise ValueError(
            f"Case {case_index} has duplicate candidate origins: "
            f"{duplicate_origins}"
        )
    missing_gold = set(evidence) - set(origins)
    if missing_gold:
        raise ValueError(
            f"Case {case_index} is missing gold origins: {sorted(missing_gold)}"
        )
    return candidates, set(evidence)


def build_retrieval_records(cases, splits, train_negative_k):
    records = []
    metadata = []
    counters = Counter()

    for case_index, case in enumerate(cases):
        candidates, gold = validate_case(case, case_index)
        split = splits[case_index]
        sample_id = case["sample"]
        question = case["question"]

        # RETRIEVE sees only the question as context. Candidate identity,
        # provenance, gold labels, routes, and answer text are not embedded.
        context = encode(
            [f"question: {question}"],
            [temporal_features()],
        )
        candidate_features = encode(
            [candidate["content"] for candidate in candidates],
            [
                temporal_features(None, candidate["conversation_time"])
                for candidate in candidates
            ],
        )

        positive_indices = [
            index for index, candidate in enumerate(candidates)
            if candidate["origin"] in gold
        ]
        negative_indices = [
            index for index, candidate in enumerate(candidates)
            if candidate["origin"] not in gold
        ]
        if not positive_indices or not negative_indices:
            raise ValueError(
                f"Case {case_index} needs positive and negative candidates, got "
                f"positive={len(positive_indices)} negative={len(negative_indices)}"
            )
        original_negative_count = len(negative_indices)
        if split == "train":
            semantic_scores = candidate_features[:, :-6] @ context[0, :-6]
            negative_indices = top_scored_indices(
                negative_indices, semantic_scores, train_negative_k
            )
        counters[(split, "source_negatives")] += original_negative_count
        counters[(split, "kept_negatives")] += len(negative_indices)
        group_schema = (
            f"train-top{train_negative_k}-eval-all-node-only-v4"
            if train_negative_k
            else FULL_GROUP_SCHEMA
        )

        for stage_group in greedy_retrieval_stages(
            positive_indices, negative_indices
        ):
            stage = stage_group["stage"]
            group_id = f"{sample_id}:RETRIEVE:{case_index}:{stage}"
            selected_indices = list(stage_group["selected_indices"])
            selected_features = candidate_features[selected_indices]
            selected_node_ids = [
                candidates[index]["node_id"] for index in selected_indices
            ]
            positive_set = stage_group["positive_indices"]

            counters[(split, "groups")] += 1
            counters[(split, "terminal_groups")] += int(stage_group["terminal"])
            for candidate_index in stage_group["candidate_indices"]:
                candidate = candidates[candidate_index]
                label = int(candidate_index in positive_set)
                case_id = (
                    f"{group_id}:{candidate['node_id']}"
                )
                records.append({
                    "operation": 1,
                    "group_id": group_id,
                    "group_schema": group_schema,
                    "terminal_group": stage_group["terminal"],
                    "candidate": candidate_features[candidate_index][None],
                    "selected": selected_features,
                    "context": context,
                    "label": label,
                    "split": split,
                    "sample_id": sample_id,
                    "case_id": case_id,
                })
                metadata.append({
                    "case_id": case_id,
                    "operation": "RETRIEVE",
                    "group_id": group_id,
                    "group_schema": group_schema,
                    "terminal_group": stage_group["terminal"],
                    "split": split,
                    "label": label,
                    "sample": sample_id,
                    "qa_index": case_index,
                    "category": case.get("category"),
                    "question": question,
                    "candidate": candidate,
                    "selected_node_ids": selected_node_ids,
                    "gold_evidence": sorted(gold),
                })
                counters[(split, "records")] += 1
                counters[(split, f"label_{label}")] += 1

    return records, metadata, counters


def default_metadata_path(output):
    return output.with_suffix(".examples.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate_results", nargs="+", required=True)
    parser.add_argument(
        "--output", default="data/utility/locomo_26_41_retrieve_node_only.pt"
    )
    parser.add_argument("--metadata_output")
    parser.add_argument(
        "--dataset",
        help="Deprecated; labels come only from the corrected candidate files.",
    )
    parser.add_argument(
        "--negative_ratio", type=int,
        help="Deprecated and ignored; use --train_negative_k.",
    )
    parser.add_argument(
        "--train_negative_k", type=int, default=0,
        help=(
            "For train only, retain the K negatives with highest question "
            "embedding similarity. Use 0 to retain all negatives. Validation "
            "and test always retain the complete candidate pool."
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.negative_ratio is not None:
        print(
            "warning: --negative_ratio is ignored; use --train_negative_k"
        )
    if args.train_negative_k < 0:
        raise ValueError("--train_negative_k must be non-negative")

    cases, paths = load_cases(args.candidate_results)
    splits = split_cases(cases, args.seed)
    records, metadata, counters = build_retrieval_records(
        cases, splits, args.train_negative_k
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, output)
    metadata_path = (
        Path(args.metadata_output)
        if args.metadata_output
        else default_metadata_path(output)
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as target:
        for record in metadata:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"candidate files: {paths}")
    print(f"saved tensors: {output}")
    print(f"saved metadata: {metadata_path}")
    print(f"questions: {Counter(splits.values())}")
    for split in ("train", "validation", "test"):
        print(
            f"{split}: groups={counters[(split, 'groups')]} "
            f"terminal_groups={counters[(split, 'terminal_groups')]} "
            f"records={counters[(split, 'records')]} "
            f"positive_records={counters[(split, 'label_1')]} "
            f"negative_records={counters[(split, 'label_0')]}"
            f" source_negatives={counters[(split, 'source_negatives')]}"
            f" kept_negatives={counters[(split, 'kept_negatives')]}"
        )


if __name__ == "__main__":
    main()
