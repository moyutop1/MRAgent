"""Structured encoding helpers for lifecycle WRITE supervision."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from utility.write_lifecycle_data import FACTOR_NAMES, SCHEMA_VERSION


ENCODING_SCHEMA_VERSION = "write-lifecycle-indexed-embeddings-v2"
OPERATION_IDS = {"WRITE_CUE": 0, "WRITE_TAG_CONTENT": 1}
OPERATION_NAMES = {value: key for key, value in OPERATION_IDS.items()}
DATE_RE = re.compile(r"(\d{4})[-/](\d{2})[-/](\d{2})")
STRUCTURAL_FEATURE_NAMES = (
    "cue_exact_exists",
    "cue_degree_scaled",
    "cue_tag_count_scaled",
    "cue_content_count_scaled",
    "cue_tag_exact_exists",
    "cue_tag_edge_count_scaled",
    "cue_tag_content_max_similarity",
    "full_memory_count_scaled",
    "visible_memory_count_scaled",
    "accepted_cue_count_scaled",
)


def read_jsonl(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def memory_item_text(item: Mapping) -> str:
    """Serialize Cue--Tag--Content without synthetic class-revealing prose."""
    cues = [clean_text(value) for value in item.get("cues") or [] if clean_text(value)]
    parts = []
    if cues:
        parts.append(" ; ".join(cues))
    parts.extend((clean_text(item.get("tag")), clean_text(item.get("content"))))
    return "\n".join(part for part in parts if part)


def source_texts(source: Mapping) -> list[str]:
    context = source.get("context") or []
    rows = []
    for item in context:
        text = clean_text(item.get("text"))
        speaker = clean_text(item.get("speaker"))
        if text:
            rows.append(f"{speaker}: {text}" if speaker else text)
    if not rows:
        text = clean_text(source.get("text"))
        speaker = clean_text(source.get("speaker"))
        if text:
            rows.append(f"{speaker}: {text}" if speaker else text)
    if not rows:
        raise ValueError("source has no usable text")
    return rows


def temporal_features(event_time: object, reference_time: object) -> list[float]:
    """Absolute event date plus clipped signed distance from current proposal."""
    def parse(value: object) -> datetime | None:
        match = DATE_RE.search(str(value or ""))
        if not match:
            return None
        try:
            return datetime(*map(int, match.groups()))
        except ValueError:
            return None

    event = parse(event_time)
    reference = parse(reference_time)
    if event is None:
        absolute = (0.0, 0.0, 0.0)
    else:
        absolute = ((event.year - 2000) / 100.0, event.month / 12.0, event.day / 31.0)
    if event is None or reference is None:
        relative = (0.0, 0.0, 0.0)
    else:
        days = max(-3650, min(3650, (event - reference).days))
        relative = (
            days / 3650.0,
            math.sin(2.0 * math.pi * days / 365.25),
            math.cos(2.0 * math.pi * days / 365.25),
        )
    return [*absolute, *relative]


def scaled_count(value: object) -> float:
    return min(1.0, math.log1p(max(0.0, float(value or 0))) / 8.0)


def aggregate_graph_features(values: Sequence[Mapping]) -> dict:
    if not values:
        return {}
    count_fields = (
        "cue_degree", "cue_tag_count", "cue_content_count", "cue_tag_edge_count"
    )
    result = {
        "cue_exact_exists": any(value.get("cue_exact_exists") for value in values),
        "cue_tag_exact_exists": any(
            value.get("cue_tag_exact_exists") for value in values
        ),
        "cue_tag_content_max_similarity": max(
            float(value.get("cue_tag_content_max_similarity") or 0.0)
            for value in values
        ),
    }
    for field in count_fields:
        result[field] = sum(float(value.get(field) or 0.0) for value in values) / len(values)
    return result


def structural_vector(
    graph: Mapping,
    state_summary: Mapping,
    accepted_cue_count: int,
) -> list[float]:
    return [
        float(bool(graph.get("cue_exact_exists"))),
        scaled_count(graph.get("cue_degree")),
        scaled_count(graph.get("cue_tag_count")),
        scaled_count(graph.get("cue_content_count")),
        float(bool(graph.get("cue_tag_exact_exists"))),
        scaled_count(graph.get("cue_tag_edge_count")),
        float(graph.get("cue_tag_content_max_similarity") or 0.0),
        scaled_count(state_summary.get("full_memory_count")),
        scaled_count(state_summary.get("visible_relevant_count")),
        scaled_count(accepted_cue_count),
    ]


def structured_text_record(row: Mapping) -> dict:
    operation_name = row.get("operation")
    if operation_name not in OPERATION_IDS:
        raise ValueError(f"unsupported operation {operation_name!r}")
    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{row.get('case_id')} has schema {row.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )
    candidate = row.get("candidate") or {}
    current_time = candidate.get("conversation_time")
    if operation_name == "WRITE_CUE":
        query_texts = [clean_text(candidate.get("cue"))]
        support_texts = [
            clean_text(candidate.get("tag")),
            clean_text(candidate.get("content")),
        ]
        graph_features = candidate.get("graph_features") or {}
        accepted_cue_count = 1
    else:
        query_texts = [
            clean_text(candidate.get("tag")),
            clean_text(candidate.get("content")),
        ]
        support_texts = [
            clean_text(value) for value in candidate.get("accepted_cues") or []
        ]
        graph_features = aggregate_graph_features(
            candidate.get("accepted_cue_graph_features") or []
        )
        accepted_cue_count = len(support_texts)
    query_texts = [text for text in query_texts if text]
    support_texts = [text for text in support_texts if text]
    if not query_texts:
        raise ValueError(f"{row.get('case_id')} has an empty routed query")

    state_items = row.get("memory_state") or []
    state_texts = [memory_item_text(item) for item in state_items]
    if any(not text for text in state_texts):
        raise ValueError(f"{row.get('case_id')} has an empty memory item")
    context_texts = source_texts(row.get("source") or {})
    neighbor_candidates = []
    if operation_name == "WRITE_CUE":
        by_cue = {}
        candidate_tag = clean_text(candidate.get("tag")).casefold()
        for item in state_items:
            tag_match = clean_text(item.get("tag")).casefold() == candidate_tag
            for cue in item.get("cues") or []:
                text = clean_text(cue)
                if not text:
                    continue
                stats = by_cue.setdefault(text.casefold(), {
                    "text": text, "occurrence_count": 0, "tag_match_count": 0,
                })
                stats["occurrence_count"] += 1
                stats["tag_match_count"] += int(tag_match)
        neighbor_candidates = list(by_cue.values())
    factor_scores = row.get("factor_scores") or {}
    if set(factor_scores) != set(FACTOR_NAMES):
        raise ValueError(f"{row.get('case_id')} has invalid factor scores")
    factors = [float(factor_scores[name]) for name in FACTOR_NAMES]
    if any(not 0.0 <= value <= 1.0 for value in factors):
        raise ValueError(f"{row.get('case_id')} factor score outside [0, 1]")
    delta = float(row.get("delta_utility"))
    if not -1.0 <= delta <= 1.0:
        raise ValueError(f"{row.get('case_id')} delta outside [-1, 1]")
    label = int(row.get("label"))
    if label not in (0, 1) or label != int(delta > 0):
        raise ValueError(f"{row.get('case_id')} label disagrees with delta utility")

    current_features = temporal_features(current_time, current_time)
    state_times = [
        temporal_features(item.get("conversation_time"), current_time)
        for item in state_items
    ]
    return {
        "case_id": row["case_id"],
        "group_id": row["group_id"],
        "sample_id": row["sample_id"],
        "operation": OPERATION_IDS[operation_name],
        "operation_name": operation_name,
        "state_variant": row.get("state_variant", "natural"),
        "pair_id": row.get("pair_id", row["case_id"]),
        "pair_role": row.get("pair_role", "unpaired"),
        "split": row.get("split", "train"),
        "query_texts": query_texts,
        "support_texts": support_texts,
        "state_texts": state_texts,
        "context_texts": context_texts,
        "neighbor_candidates": neighbor_candidates,
        "query_times": [current_features] * len(query_texts),
        "support_times": [current_features] * len(support_texts),
        "state_times": state_times,
        "context_times": [current_features] * len(context_texts),
        "structural_features": structural_vector(
            graph_features, row.get("state_summary") or {}, accepted_cue_count
        ),
        "factor_targets": factors,
        "delta_target": delta,
        "label": label,
        "raw_sample_weight": float(row.get("sample_weight", 1.0)),
    }


def transform_sample_weights(
    records: Sequence[dict], mode: str = "sqrt", cap: float = 5.0
) -> dict:
    if mode not in {"none", "sqrt", "raw"}:
        raise ValueError("weight mode must be none, sqrt, or raw")
    if cap <= 0:
        raise ValueError("weight cap must be positive")
    values = []
    for record in records:
        raw = record["raw_sample_weight"]
        if not math.isfinite(raw) or raw <= 0:
            raise ValueError("sample weights must be finite and positive")
        value = 1.0 if mode == "none" else math.sqrt(raw) if mode == "sqrt" else raw
        values.append(min(cap, value))
    mean = sum(values) / len(values)
    normalized = [value / mean for value in values]
    for record, value in zip(records, normalized):
        record["sample_weight"] = float(value)
    return {
        "mode": mode,
        "cap_before_normalization": cap,
        "normalization_mean": mean,
        "minimum": min(normalized),
        "maximum": max(normalized),
        "mean": sum(normalized) / len(normalized),
    }


def collect_unique_texts(records: Sequence[Mapping]) -> list[str]:
    seen = set()
    result = []
    for record in records:
        for field in ("query_texts", "support_texts", "state_texts", "context_texts"):
            for text in record[field]:
                if text not in seen:
                    seen.add(text)
                    result.append(text)
        for neighbor in record["neighbor_candidates"]:
            text = neighbor["text"]
            if text not in seen:
                seen.add(text)
                result.append(text)
    return result


def index_records(
    records: Sequence[Mapping],
    text_to_index: Mapping[str, int],
    embeddings: np.ndarray,
    neighbor_k: int,
) -> list[dict]:
    indexed = []
    for record in records:
        item = {
            key: record[key]
            for key in (
                "case_id", "group_id", "sample_id", "operation",
                "operation_name", "state_variant", "split", "factor_targets",
                "delta_target", "label", "raw_sample_weight", "sample_weight",
                "pair_id", "pair_role", "structural_features",
            )
        }
        for prefix in ("query", "support", "state", "context"):
            item[f"{prefix}_indices"] = [
                text_to_index[text] for text in record[f"{prefix}_texts"]
            ]
            item[f"{prefix}_times"] = record[f"{prefix}_times"]
        if record["operation_name"] == "WRITE_CUE":
            query_index = item["query_indices"][0]
            query_vector = embeddings[query_index]
            ranked = []
            for neighbor in record["neighbor_candidates"]:
                neighbor_index = text_to_index[neighbor["text"]]
                similarity = float(query_vector @ embeddings[neighbor_index])
                ranked.append((similarity, neighbor_index, neighbor))
            ranked.sort(key=lambda value: (value[0], value[2]["text"]), reverse=True)
            ranked = ranked[:neighbor_k]
            item["neighbor_indices"] = [value[1] for value in ranked]
            item["neighbor_features"] = [
                [
                    value[0],
                    float(value[2]["text"].casefold() == record["query_texts"][0].casefold()),
                    scaled_count(value[2]["occurrence_count"]),
                    scaled_count(value[2]["tag_match_count"]),
                    float(value[2]["tag_match_count"] > 0),
                    1.0,
                ]
                for value in ranked
            ]
        else:
            item["neighbor_indices"] = []
            item["neighbor_features"] = []
        indexed.append(item)
    return indexed


def validate_embedding_matrix(texts: Sequence[str], embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError(
            f"embedding shape {embeddings.shape} does not match {len(texts)} texts"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("embedding matrix contains non-finite values")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("embedding matrix contains zero vectors")
    return embeddings / norms


def build_bundle(
    finalized_rows: Sequence[Mapping],
    embeddings: np.ndarray,
    texts: Sequence[str],
    embedding_provider: str,
    embedding_model: str,
    weight_mode: str = "sqrt",
    weight_cap: float = 5.0,
    storage_dtype: torch.dtype = torch.float16,
    neighbor_k: int = 8,
) -> dict:
    records = [structured_text_record(row) for row in finalized_rows]
    weight_config = transform_sample_weights(records, weight_mode, weight_cap)
    expected_texts = collect_unique_texts(records)
    if list(texts) != expected_texts:
        raise ValueError("embedding text order does not match structured records")
    matrix = validate_embedding_matrix(texts, embeddings)
    text_to_index = {text: index for index, text in enumerate(texts)}
    indexed = index_records(records, text_to_index, matrix, neighbor_k)
    return {
        "schema_version": ENCODING_SCHEMA_VERSION,
        "source_schema_version": SCHEMA_VERSION,
        "factor_names": list(FACTOR_NAMES),
        "operation_ids": dict(OPERATION_IDS),
        "embedding_provider": embedding_provider,
        "embedding_model": embedding_model,
        "embedding_dim": int(matrix.shape[1]),
        "temporal_dim": 6,
        "structural_feature_names": list(STRUCTURAL_FEATURE_NAMES),
        "structural_dim": len(STRUCTURAL_FEATURE_NAMES),
        "neighbor_k": neighbor_k,
        "input_dim": int(matrix.shape[1] + 6),
        "embedding_texts": list(texts),
        "embeddings": torch.as_tensor(matrix, dtype=storage_dtype),
        "records": indexed,
        "weight_config": weight_config,
        "counts": {
            "records": len(indexed),
            "unique_texts": len(texts),
            "by_operation_label": {
                f"{OPERATION_NAMES[operation]}:{label}": count
                for (operation, label), count in Counter(
                    (record["operation"], record["label"]) for record in indexed
                ).items()
            },
        },
    }
