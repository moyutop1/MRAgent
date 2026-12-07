import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data.get_data import get_data
from llm.rag_utils import get_embeddings
from utility.evaluator import temporal_features
from utility.retrieval_groups import greedy_retrieval_stages
from utility.retrieval_supervision import (
    bundle_candidates,
    bundle_text,
    enrich_bundles_with_raw_sources,
    evidence_units,
    inject_missing_gold_bundles,
    parse_origins,
    raw_origin_records,
)


def features(texts, times):
    return np.concatenate((
        get_embeddings(texts), np.asarray(times, dtype=np.float32)
    ), axis=1).astype(np.float32)


def load_dataset(path):
    with Path(path).open(encoding="utf-8") as source:
        samples = json.load(source)
    return {sample["sample_id"]: sample for sample in samples}


def corrected_question(sample, case):
    question_text = case["question"]
    matches = [
        question for question in sample.get("qa") or []
        if question.get("question") == question_text
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one corrected QA for {sample['sample_id']} "
            f"question={question_text!r}, found {len(matches)}"
        )
    return matches[0]


def build_write_records(dataset_path, sample_ids, split=None):
    conversations, questions, _, _ = get_data("locomo", dataset_path)
    records = []
    for sample_id in sorted(sample_ids):
        gold = set(parse_origins([
            evidence
            for question in questions[sample_id]
            for evidence in question.get("evidence") or []
        ]))
        selected = []
        context = features(
            ["operation: retain this raw session before rewriting"],
            [temporal_features()],
        )
        for index, session in enumerate(conversations[sample_id].values(), start=1):
            lines = [line for line in session.splitlines() if line.strip()]
            conversation_time = lines[0].removeprefix("time:")
            candidate = features(
                lines,
                [temporal_features(conversation_time, conversation_time)] * len(lines),
            )
            label = int(any(origin.startswith(f"D{index}:") for origin in gold))
            record = {
                "operation": 0,
                "candidate": candidate,
                "selected": np.stack(selected) if selected else np.empty(
                    (0, candidate.shape[1]), np.float32
                ),
                "context": context,
                "label": label,
                "sample_id": sample_id,
                "case_id": f"{sample_id}:WRITE:D{index}",
            }
            if split:
                record["split"] = split
            records.append(record)
            if label:
                selected.append(candidate.mean(axis=0))
    return records


def retrieval_context(retrieval):
    texts = [f"question: {retrieval['query']}"]
    for item in retrieval["keys_candidates"]:
        texts.extend(f"cue: {item['key']}; tag: {tag}" for tag in item["tags"])
    texts.extend(
        f"topic: {item['topic_id']}; summary: {item['summary']}"
        for item in retrieval["similar_topic"]
    )
    return features(texts, [temporal_features()] * len(texts))


def build_retrieval_records(result_paths, samples, split=None):
    records = []
    metadata = []
    counts = Counter()
    matched_paths = [
        match for pattern in result_paths for match in glob.glob(pattern)
    ]
    if not matched_paths:
        raise ValueError("No files matched --candidate_results")

    for path in matched_paths:
        with open(path, encoding="utf-8") as source:
            cases = [json.loads(line) for line in source if line.strip()]
        for case_index, case in enumerate(cases):
            sample_id = case["sample"]
            if sample_id not in samples:
                raise ValueError(f"Unknown sample {sample_id} in {path}")
            question = corrected_question(samples[sample_id], case)
            units, invalid = evidence_units(question.get("evidence"))
            if invalid or not units:
                raise ValueError(
                    f"Unusable corrected evidence for {sample_id} "
                    f"question={question['question']!r}: {invalid}"
                )
            gold = set(parse_origins(question["evidence"]))
            raw_records = raw_origin_records(samples[sample_id])
            retrieval = case["retrieval"]
            bundles = bundle_candidates(retrieval.get("candidates") or [])
            enrich_bundles_with_raw_sources(bundles, raw_records)
            upstream = {
                origin for bundle in bundles for origin in bundle["origins"]
            }
            injected = inject_missing_gold_bundles(
                bundles, sorted(gold), raw_records
            )
            final = {
                origin for bundle in bundles for origin in bundle["origins"]
            }
            missing = gold - final
            if missing:
                raise ValueError(
                    f"Corrected gold origins absent from raw conversation: "
                    f"{sample_id} qa={case_index} missing={sorted(missing)}"
                )
            counts["questions"] += 1
            counts["upstream_exact"] += int(gold <= upstream)
            counts["injected_origins"] += len(injected)
            counts["final_exact"] += int(gold <= final)

            context = retrieval_context(retrieval)
            candidate_features = features(
                [bundle_text(bundle) for bundle in bundles],
                [
                    temporal_features(
                        (bundle.get("event_times") or [None])[0],
                        (bundle.get("conversation_times") or [None])[0],
                    )
                    for bundle in bundles
                ],
            )
            positive_indices = [
                index for index, bundle in enumerate(bundles)
                if set(bundle["origins"]) & gold
            ]
            negative_indices = [
                index for index, bundle in enumerate(bundles)
                if not set(bundle["origins"]) & gold
            ]
            question_vector = context[0, :-6]
            negative_indices.sort(
                key=lambda index: float(
                    candidate_features[index, :-6] @ question_vector
                ),
                reverse=True,
            )

            for stage_group in greedy_retrieval_stages(
                positive_indices, negative_indices
            ):
                stage = stage_group["stage"]
                group_id = f"{sample_id}:RETRIEVE:{case_index}:{stage}"
                selected_indices = list(stage_group["selected_indices"])
                selected_features = candidate_features[selected_indices]
                selected_ids = [
                    bundles[index]["bundle_id"] for index in selected_indices
                ]
                positive_set = stage_group["positive_indices"]
                for candidate_index in stage_group["candidate_indices"]:
                    bundle = bundles[candidate_index]
                    label = int(candidate_index in positive_set)
                    case_id = f"{group_id}:{bundle['bundle_id']}"
                    record = {
                        "operation": 1,
                        "group_id": group_id,
                        "group_schema": "origin-bundles-full-source-v3",
                        "terminal_group": stage_group["terminal"],
                        "candidate": candidate_features[candidate_index][None],
                        "selected": selected_features,
                        "context": context,
                        "label": label,
                        "sample_id": sample_id,
                        "case_id": case_id,
                    }
                    if split:
                        record["split"] = split
                    records.append(record)
                    metadata.append({
                        "case_id": case_id,
                        "operation": "RETRIEVE",
                        "group_id": group_id,
                        "group_schema": "origin-bundles-full-source-v3",
                        "terminal_group": stage_group["terminal"],
                        "split": split,
                        "label": label,
                        "sample": sample_id,
                        "qa_index": case_index,
                        "category": question.get("category"),
                        "question": question["question"],
                        "answer": question.get("answer"),
                        "candidate": bundle,
                        "selected_node_ids": selected_ids,
                        "gold_evidence": question["evidence"],
                        "gold_origins": sorted(gold),
                        "evidence_units": units,
                        "oracle_injected": bool(bundle["oracle_injected"]),
                    })
    return records, metadata, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset_locomo.json")
    parser.add_argument("--candidate_results", nargs="+", required=True)
    parser.add_argument("--output", default="data/utility/locomo_set_utility.pt")
    parser.add_argument(
        "--base_data",
        help=(
            "Optional existing sample42 .pt. When supplied, new samples are "
            "appended as train records while its validation/test splits remain."
        ),
    )
    parser.add_argument(
        "--negative_ratio", type=int, default=None,
        help="Deprecated and ignored; corrected groups use every negative bundle.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Compatibility option")
    args = parser.parse_args()
    if args.negative_ratio is not None:
        print("warning: --negative_ratio is ignored; all negatives are retained")

    samples = load_dataset(args.dataset)
    retrieval_records, metadata, counts = build_retrieval_records(
        args.candidate_results, samples, split="train" if args.base_data else None
    )
    sample_ids = {record["sample_id"] for record in retrieval_records}
    write_records = build_write_records(
        args.dataset, sample_ids, split="train" if args.base_data else None
    )
    records = write_records + retrieval_records
    if args.base_data:
        base_records = torch.load(args.base_data, weights_only=False)
        records = base_records + records

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, output)
    metadata_path = output.with_suffix(".examples.jsonl")
    with metadata_path.open("w", encoding="utf-8") as target:
        for row in metadata:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"saved {len(records)} records to {output}")
    print(f"saved retrieval metadata to {metadata_path}")
    print(f"added samples: {sorted(sample_ids)}")
    print(f"labels: {Counter((row['operation'], row['label']) for row in records)}")
    print(
        "candidate coverage: "
        f"upstream_exact={counts['upstream_exact']}/{counts['questions']} "
        f"after_gold_injection={counts['final_exact']}/{counts['questions']} "
        f"injected_origins={counts['injected_origins']}"
    )


if __name__ == "__main__":
    main()
