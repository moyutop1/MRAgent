import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from agent.agent import Agent
from data.get_data import get_data
from llm.controller import LLM
from llm.rag_utils import get_embeddings
from memory.controller import MemoryController
from memory.system import MemorySystem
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
from utility.write_decision_data import build_write_examples


def encode(texts, times):
    return np.concatenate((
        get_embeddings(texts), np.asarray(times, dtype=np.float32)
    ), axis=1).astype(np.float32)


def split_questions(indexed_questions, seed):
    groups = defaultdict(list)
    for index, question in indexed_questions:
        groups[str(question["category"])].append(index)
    rng = random.Random(seed)
    splits = {}
    for indices in groups.values():
        rng.shuffle(indices)
        train_end = int(len(indices) * 0.7)
        validation_end = train_end + max(1, int(len(indices) * 0.15))
        for index in indices[:train_end]:
            splits[index] = "train"
        for index in indices[train_end:validation_end]:
            splits[index] = "validation"
        for index in indices[validation_end:]:
            splits[index] = "test"
    return splits


def load_question_keys(cache_path):
    if not cache_path.exists():
        return {}
    with cache_path.open(encoding="utf-8") as source:
        return {
            record["qa_index"]: record["question_keys"]
            for record in (json.loads(line) for line in source if line.strip())
        }


def load_candidate_routes(cache_path):
    if not cache_path.exists():
        return {}
    with cache_path.open(encoding="utf-8") as source:
        return {
            record["qa_index"]: record
            for record in (json.loads(line) for line in source if line.strip())
        }


def build_memory(agent, raw_text, rewrite_path, keyword_path):
    with rewrite_path.open(encoding="utf-8") as source:
        rewrites = [json.loads(line) for line in source if line.strip()]
    sentence_ids = []
    sentence_texts = []
    topic_ids = []
    topic_texts = []
    for session_index, record in enumerate(rewrites, start=1):
        session = next(iter(record.values()))
        for sentence in session["sentence"]:
            sentence_ids.append(sentence["id"])
            sentence_texts.append(sentence["text"])
        for topic_id, summary in session["topics"].items():
            topic_ids.append(f"D{session_index}:{topic_id}")
            topic_texts.append(summary)
    sentence_embeddings = get_embeddings(sentence_texts)
    topic_embeddings = get_embeddings(topic_texts)
    agent.store_raw_text(
        raw_text,
        dict(zip(sentence_ids, sentence_embeddings)),
        topic_ids,
        topic_embeddings,
    )
    agent.store_keyword(str(keyword_path), str(rewrite_path))


def retrieval_examples(
    agent, sample_id, indexed_questions, question_embeddings, question_keys,
    splits, candidate_routes, candidate_output, raw_records,
):
    tensors = []
    metadata = []
    coverage = Counter()
    for qa_index, question in indexed_questions:
        query = Agent.question_format("locomo", question)
        if qa_index in candidate_routes:
            route_record = candidate_routes[qa_index]
            candidates = route_record["candidates"]
            coarse_context = route_record["coarse_context"]
            personal_routes = route_record["personal_routes"]
        else:
            candidates, coarse_context, personal_routes = agent.retrieve_candidates(
                query, question_embeddings[qa_index], question_keys[qa_index]
            )
            route_record = {
                "qa_index": qa_index,
                "candidates": candidates,
                "coarse_context": coarse_context,
                "personal_routes": personal_routes,
            }
            candidate_routes[qa_index] = route_record
            candidate_output.write(json.dumps(route_record, ensure_ascii=False) + "\n")
            candidate_output.flush()
        split = splits[qa_index]
        units, invalid_evidence = evidence_units(question.get("evidence"))
        if invalid_evidence or not units:
            raise ValueError(
                f"Missing or invalid evidence for {sample_id} qa_index={qa_index}: "
                f"{invalid_evidence}"
            )
        gold = set(parse_origins(question.get("evidence")))
        bundles = bundle_candidates(candidates)
        enrich_bundles_with_raw_sources(bundles, raw_records)
        upstream_covered = {
            origin for bundle in bundles for origin in bundle["origins"]
        } & gold
        injected = inject_missing_gold_bundles(bundles, sorted(gold), raw_records)
        final_covered = {
            origin for bundle in bundles for origin in bundle["origins"]
        } & gold
        coverage[(split, "questions")] += 1
        coverage[(split, "upstream_covered")] += int(upstream_covered == gold)
        coverage[(split, "covered")] += int(final_covered == gold)
        coverage[(split, "injected_origins")] += len(injected)
        if final_covered != gold:
            missing = sorted(gold - final_covered)
            raise ValueError(
                f"Gold evidence is absent from raw data for {sample_id} "
                f"qa_index={qa_index}: {missing}"
            )
        if not bundles:
            continue

        context_texts = [f"question: {query}"]
        for item in coarse_context["keys_candidates"]:
            context_texts.extend(
                f"cue: {item['key']}; tag: {tag}" for tag in item["tags"]
            )
        context_texts.extend(
            f"topic: {item['topic_id']}; summary: {item['summary']}"
            for item in coarse_context["similar_topic"]
        )
        context = encode(context_texts, [temporal_features()] * len(context_texts))
        candidate_features = encode(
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
            key=lambda index: float(candidate_features[index, :-6] @ question_vector),
            reverse=True,
        )

        for stage_group in greedy_retrieval_stages(
            positive_indices, negative_indices
        ):
            stage = stage_group["stage"]
            group_id = f"{sample_id}:RETRIEVE:{qa_index}:{stage}"
            selected_indices = list(stage_group["selected_indices"])
            selected_features = candidate_features[selected_indices]
            selected_node_ids = [
                bundles[index]["bundle_id"] for index in selected_indices
            ]
            positive_set = stage_group["positive_indices"]
            for candidate_index in stage_group["candidate_indices"]:
                label = int(candidate_index in positive_set)
                candidate = bundles[candidate_index]
                case_id = f"{sample_id}:RETRIEVE:{qa_index}:{stage}:{candidate['bundle_id']}"
                tensors.append({
                    "operation": 1,
                    "group_id": group_id,
                    "group_schema": "origin-bundles-full-source-v3",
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
                    "group_schema": "origin-bundles-full-source-v3",
                    "terminal_group": stage_group["terminal"],
                    "split": split,
                    "label": label,
                    "qa_index": qa_index,
                    "category": question["category"],
                    "question": query,
                    "candidate": candidate,
                    "selected_node_ids": selected_node_ids,
                    "keys_candidates": coarse_context["keys_candidates"],
                    "similar_topic": coarse_context["similar_topic"],
                    "personal_routes": personal_routes,
                    "gold_evidence": question.get("evidence") or [],
                    "gold_origins": sorted(gold),
                    "evidence_units": units,
                    "oracle_injected": bool(candidate.get("oracle_injected")),
                })
    return tensors, metadata, coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset_locomo.json")
    parser.add_argument("--baseline_dir", default="data/locomo/MRAgent_baseline")
    parser.add_argument("--sample", default="conv-42")
    parser.add_argument("--exclude_categories", default="5")
    parser.add_argument("--output_dir", default="data/utility/sample42")
    parser.add_argument(
        "--negative_ratio", type=int, default=None,
        help="Deprecated and ignored; every retrieval group now uses all negatives.",
    )
    parser.add_argument("--decision_dir")
    parser.add_argument("--write_target_drops", type=int, default=155)
    parser.add_argument("--contradiction_keeps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.negative_ratio is not None:
        print(
            "warning: --negative_ratio is deprecated and ignored; "
            "all retrieval negatives are included"
        )

    _, questions, _, raw_texts = get_data("locomo", args.dataset)
    with Path(args.dataset).open(encoding="utf-8") as source:
        dataset_samples = {
            sample["sample_id"]: sample for sample in json.load(source)
        }
    if args.sample not in dataset_samples:
        raise ValueError(f"Sample {args.sample} is absent from {args.dataset}")
    raw_records = raw_origin_records(dataset_samples[args.sample])
    excluded = {value.strip() for value in args.exclude_categories.split(",") if value.strip()}
    indexed_questions = [
        (index, question)
        for index, question in enumerate(questions[args.sample])
        if str(question["category"]) not in excluded
    ]
    splits = split_questions(indexed_questions, args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = Path(args.baseline_dir)
    rewrite_path = baseline_dir / f"{args.sample}_rewrite.jsonl"
    keyword_path = baseline_dir / f"{args.sample}_keyword.jsonl"

    llm = LLM()
    memory = MemorySystem()
    agent = Agent(llm, memory, MemoryController(memory), utility=object())
    build_memory(agent, raw_texts[args.sample], rewrite_path, keyword_path)
    question_embeddings = get_embeddings([
        question["question"] for question in questions[args.sample]
    ])

    question_key_path = output_dir / f"{args.sample}_question_keys.jsonl"
    question_keys = load_question_keys(question_key_path)
    with question_key_path.open("a", encoding="utf-8") as output:
        for qa_index, question in indexed_questions:
            if qa_index not in question_keys:
                query = Agent.question_format("locomo", question)
                question_keys[qa_index] = agent.extract_question_keys(query)
                output.write(json.dumps({
                    "qa_index": qa_index,
                    "question_keys": question_keys[qa_index],
                }, ensure_ascii=False) + "\n")
                output.flush()

    decision_dir = (
        Path(args.decision_dir)
        if args.decision_dir
        else Path("utility/locomo") / args.sample
    )
    write_tensors, write_metadata, write_counts = build_write_examples(
        decision_dir,
        args.sample,
        args.write_target_drops,
        args.contradiction_keeps,
        args.seed,
    )
    candidate_path = output_dir / f"{args.sample}_fixed_candidates.jsonl"
    candidate_routes = load_candidate_routes(candidate_path)
    with candidate_path.open("a", encoding="utf-8") as candidate_output:
        retrieve_tensors, retrieve_metadata, coverage = retrieval_examples(
            agent, args.sample, indexed_questions, question_embeddings,
            question_keys, splits, candidate_routes, candidate_output, raw_records,
        )
    tensors = write_tensors + retrieve_tensors
    metadata_path = output_dir / f"{args.sample}_utility_examples.jsonl"
    with metadata_path.open("w", encoding="utf-8") as output:
        for record in write_metadata + retrieve_metadata:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    tensor_path = output_dir / f"{args.sample}_set_utility.pt"
    torch.save(tensors, tensor_path)

    print(f"saved metadata: {metadata_path}")
    print(f"saved tensors: {tensor_path}")
    print(f"records: {len(tensors)} labels={Counter(record['label'] for record in tensors)}")
    print(f"splits: {Counter(record['split'] for record in tensors)}")
    print("split labels:", Counter(
        (record["split"], record["operation"], record["label"])
        for record in tensors
    ))
    print(f"write counterfactuals: {write_counts}")
    for split in ("train", "validation", "test"):
        total = coverage[(split, "questions")]
        upstream = coverage[(split, "upstream_covered")]
        exact = coverage[(split, "covered")]
        injected = coverage[(split, "injected_origins")]
        print(
            f"candidate exact coverage {split}: "
            f"upstream={upstream}/{total}={upstream / total:.4f} "
            f"after_gold_injection={exact}/{total}={exact / total:.4f} "
            f"injected_origins={injected}"
        )


if __name__ == "__main__":
    main()
