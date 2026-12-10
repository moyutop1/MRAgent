"""Dataset, collation, loss, and metrics for lifecycle utility training."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from utility.write_lifecycle_encoding import ENCODING_SCHEMA_VERSION, OPERATION_NAMES


class IndexedLifecycleDataset(Dataset):
    def __init__(self, bundle: dict):
        if bundle.get("schema_version") != ENCODING_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported bundle schema {bundle.get('schema_version')!r}"
            )
        self.embeddings = bundle["embeddings"]
        self.records = bundle["records"]
        self.input_dim = int(bundle["input_dim"])

    def __len__(self) -> int:
        return len(self.records)

    def _features(self, record: dict, prefix: str) -> torch.Tensor:
        indices = torch.tensor(record[f"{prefix}_indices"], dtype=torch.long)
        semantic = self.embeddings.index_select(0, indices).float()
        temporal = torch.tensor(record[f"{prefix}_times"], dtype=torch.float32)
        if temporal.numel() == 0:
            temporal = temporal.reshape(0, 6)
        return torch.cat((semantic, temporal), dim=1)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        return {
            "query": self._features(record, "query"),
            "support": self._features(record, "support"),
            "state": self._features(record, "state"),
            "context": self._features(record, "context"),
            "operation": int(record["operation"]),
            "factor_targets": torch.tensor(record["factor_targets"], dtype=torch.float32),
            "delta_target": float(record["delta_target"]),
            "label": float(record["label"]),
            "sample_weight": float(record["sample_weight"]),
            "case_id": record["case_id"],
        }


def _pad_sequences(values: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    batch = len(values)
    feature_dim = values[0].shape[1]
    length = max(1, max(value.shape[0] for value in values))
    padded = values[0].new_zeros((batch, length, feature_dim))
    mask = torch.ones((batch, length), dtype=torch.bool)
    for index, value in enumerate(values):
        if value.shape[0]:
            padded[index, :value.shape[0]] = value
            mask[index, :value.shape[0]] = False
    return padded, mask


def collate_lifecycle(batch: Sequence[dict]) -> dict:
    result = {}
    for field in ("query", "support", "state", "context"):
        result[field], result[f"{field}_mask"] = _pad_sequences(
            [item[field] for item in batch]
        )
    result.update({
        "operation": torch.tensor([item["operation"] for item in batch], dtype=torch.long),
        "factor_targets": torch.stack([item["factor_targets"] for item in batch]),
        "delta_target": torch.tensor([item["delta_target"] for item in batch]),
        "label": torch.tensor([item["label"] for item in batch]),
        "sample_weight": torch.tensor([item["sample_weight"] for item in batch]),
        "case_id": [item["case_id"] for item in batch],
    })
    return result


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def forward_batch(model, batch: dict) -> dict:
    return model(
        batch["query"], batch["query_mask"],
        batch["support"], batch["support_mask"],
        batch["state"], batch["state_mask"],
        batch["context"], batch["context_mask"],
        batch["operation"],
    )


def lifecycle_loss(
    outputs: dict,
    batch: dict,
    classification_weight: float,
    delta_weight: float,
    factor_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    classification = F.binary_cross_entropy_with_logits(
        outputs["utility_logit"], batch["label"], reduction="none"
    )
    delta = F.smooth_l1_loss(
        outputs["delta_utility"], batch["delta_target"], reduction="none"
    )
    factors = F.smooth_l1_loss(
        outputs["factor_scores"], batch["factor_targets"], reduction="none"
    ).mean(dim=1)
    per_example = (
        classification_weight * classification
        + delta_weight * delta
        + factor_weight * factors
    )
    weights = batch["sample_weight"]
    loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-8)
    return loss, {
        "classification": float(classification.mean().detach()),
        "delta": float(delta.mean().detach()),
        "factors": float(factors.mean().detach()),
    }


def classification_metrics(labels: list[int], predictions: list[int]) -> dict:
    tp = sum(label == 1 and prediction == 1 for label, prediction in zip(labels, predictions))
    tn = sum(label == 0 and prediction == 0 for label, prediction in zip(labels, predictions))
    fp = sum(label == 0 and prediction == 1 for label, prediction in zip(labels, predictions))
    fn = sum(label == 1 and prediction == 0 for label, prediction in zip(labels, predictions))
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": 0.5 * (recall + specificity),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "positive_rate": sum(predictions) / len(predictions),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def summarize_predictions(rows: list[dict], factor_names: Sequence[str]) -> dict:
    metrics = classification_metrics(
        [row["label"] for row in rows], [row["prediction"] for row in rows]
    )
    metrics["delta_mae"] = sum(
        abs(row["delta_prediction"] - row["delta_target"]) for row in rows
    ) / len(rows)
    metrics["factor_mae"] = sum(
        abs(prediction - target)
        for row in rows
        for prediction, target in zip(row["factor_predictions"], row["factor_targets"])
    ) / (len(rows) * len(factor_names))
    for index, name in enumerate(factor_names):
        metrics[f"factor_mae_{name}"] = sum(
            abs(row["factor_predictions"][index] - row["factor_targets"][index])
            for row in rows
        ) / len(rows)
    metrics["by_operation"] = {}
    for operation in sorted({row["operation"] for row in rows}):
        selected = [row for row in rows if row["operation"] == operation]
        operation_metrics = classification_metrics(
            [row["label"] for row in selected],
            [row["prediction"] for row in selected],
        )
        operation_metrics["count"] = len(selected)
        operation_metrics["delta_mae"] = sum(
            abs(row["delta_prediction"] - row["delta_target"]) for row in selected
        ) / len(selected)
        metrics["by_operation"][OPERATION_NAMES[operation]] = operation_metrics
    metrics["counts"] = dict(Counter(
        f"{OPERATION_NAMES[row['operation']]}:{row['label']}" for row in rows
    ))
    return metrics
