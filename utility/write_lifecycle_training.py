"""Dataset, collation, loss, and metrics for lifecycle utility training."""

from __future__ import annotations

from collections import Counter
import math
import random
from typing import Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from utility.write_lifecycle_encoding import (
    ENCODING_SCHEMA_VERSION, FIELD_ROLE_IDS, OPERATION_NAMES, RELATION_STATE_IDS,
)
from utility.write_lifecycle_policy import CRITICAL_DELTA, write_assessment


class IndexedLifecycleDataset(Dataset):
    def __init__(self, bundle: dict):
        if bundle.get("schema_version") != ENCODING_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported bundle schema {bundle.get('schema_version')!r}"
            )
        if dict(bundle.get("field_role_ids") or {}) != FIELD_ROLE_IDS:
            raise ValueError("bundle field-role ids do not match the runtime schema")
        if bundle.get("state_encoding") != "field-separated-with-item-binding":
            raise ValueError("bundle does not preserve field-aware memory-item binding")
        self.embeddings = bundle["embeddings"]
        self.records = bundle["records"]
        self.input_dim = int(bundle["input_dim"])
        self.field_role_dim = int(bundle.get("field_role_dim", 0))
        self.structural_dim = int(bundle.get("structural_dim", 0))
        self.alignment = bundle.get("token_alignment")
        if self.alignment is not None:
            from utility.write_token_alignment import ALIGNMENT_VERSION
            if bundle.get("alignment_version") != ALIGNMENT_VERSION:
                raise ValueError("unsupported token alignment")
            self.offsets = [0]
            for row in self.records:
                self.offsets.append(self.offsets[-1] + len(row["state_indices"]))
            if tuple(self.alignment.shape) != (self.offsets[-1], 4):
                raise ValueError("invalid token alignment size")

    def __len__(self) -> int:
        return len(self.records)

    def _features(self, record: dict, prefix: str) -> torch.Tensor:
        indices = torch.tensor(record[f"{prefix}_indices"], dtype=torch.long)
        semantic = self.embeddings.index_select(0, indices).float()
        temporal = torch.tensor(record[f"{prefix}_times"], dtype=torch.float32)
        if temporal.numel() == 0:
            temporal = temporal.reshape(0, 6)
        role_ids = torch.tensor(record[f"{prefix}_role_ids"], dtype=torch.long)
        roles = F.one_hot(
            role_ids, num_classes=self.field_role_dim
        ).to(dtype=torch.float32)
        return torch.cat((semantic, temporal, roles), dim=1)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        state = self._features(record, "state")
        if self.alignment is not None:
            alignment = self.alignment[self.offsets[index]:self.offsets[index + 1]]
            state = torch.cat((state, alignment.float()), dim=1)
        item_ids = record.get("state_item_ids") or []
        state_items = [
            state[
                torch.tensor(
                    [value == item_id for value in item_ids], dtype=torch.bool
                )
            ]
            for item_id in sorted(set(item_ids))
        ]
        if record.get("neighbor_indices"):
            indices = torch.tensor(record["neighbor_indices"], dtype=torch.long)
            roles = F.one_hot(
                torch.full(
                    (len(indices),), FIELD_ROLE_IDS["CUE"], dtype=torch.long
                ),
                num_classes=self.field_role_dim,
            ).to(dtype=torch.float32)
            neighbor = torch.cat((
                self.embeddings.index_select(0, indices).float(),
                torch.tensor(record["neighbor_features"], dtype=torch.float32),
                roles,
            ), dim=1)
        else:
            neighbor = torch.empty((0, self.input_dim), dtype=torch.float32)
        return {
            "has_alignment": self.alignment is not None,
            "query": self._features(record, "query"),
            "support": self._features(record, "support"),
            "state_items": state_items,
            "context": self._features(record, "context"),
            "neighbor": neighbor,
            "structural_features": torch.tensor(
                record.get("structural_features") or [], dtype=torch.float32
            ),
            "operation": int(record["operation"]),
            "factor_targets": torch.tensor(record["factor_targets"], dtype=torch.float32),
            "relation_state_target": int(record["relation_state_target"]),
            "delta_target": float(record["delta_target"]),
            "label": float(record["label"]),
            "sample_weight": float(record["sample_weight"]),
            "case_id": record["case_id"],
            "group_id": record.get("group_id", record["case_id"]),
            "sample_id": record.get("sample_id", "unknown"),
            "state_variant": record.get("state_variant", "unknown"),
            "pair_id": record.get("pair_id", record["case_id"]),
            "pair_role": record.get("pair_role", "unpaired"),
        }


class PairBatchSampler(Sampler[list[int]]):
    """Keep natural/counterfactual records for one candidate in one batch."""

    def __init__(self, records: Sequence[dict], batch_size: int, seed: int = 7,
                 flip_ratio: int | None = None):
        if batch_size < 2:
            raise ValueError("pair-aware batch size must be at least 2")
        grouped = {}
        for index, record in enumerate(records):
            grouped.setdefault(record.get("pair_id", record["case_id"]), []).append(index)
        if any(len(unit) > 2 for unit in grouped.values()):
            raise ValueError("a lifecycle pair contains more than two records")
        self.units = list(grouped.values())
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.record_count = len(records)
        self.sampling = None
        if flip_ratio is not None:
            if flip_ratio < 1 or any(r.get("split") != "train" for r in records):
                raise ValueError("flip resampling requires a positive ratio and train only")
            self.reverse = []
            self.other = []
            down = 0
            for unit in self.units:
                roles = {records[i]["pair_role"]: records[i]["label"] for i in unit}
                if set(roles) != {"natural", "counterfactual"}:
                    raise ValueError("flip resampling requires complete pairs")
                change = roles["counterfactual"] - roles["natural"]
                down += int(change < 0)
                (self.reverse if change > 0 else self.other).append(unit)
            up = len(self.reverse)
            if not up or not down:
                raise ValueError("both flip directions must exist in training labels")
            # Never discard a judged example or amplify the majority direction.
            self.up_draws = max(up, round(down / flip_ratio))
            self.record_count += 2 * (self.up_draws - up)
            self.sampling = dict(target_max_ratio=flip_ratio, keep_to_drop=down,
                                 drop_to_keep=up, sampled_drop_to_keep=self.up_draws,
                                 sampled_ratio=down / self.up_draws)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        if self.sampling:
            # Deal copies to distinct batches. A duplicated pair_id within
            # one batch would silently overwrite its first two endpoints.
            batches = [[] for _ in range(len(self))]
            cursor = 0
            reverse = rng.sample(self.reverse, len(self.reverse))
            for i, unit in enumerate(reverse):
                copies = self.up_draws // len(reverse) + (i < self.up_draws % len(reverse))
                for _ in range(copies):
                    batches[cursor % len(batches)].extend(unit)
                    cursor += 1
            for unit in rng.sample(self.other, len(self.other)):
                batches[cursor % len(batches)].extend(unit)
                cursor += 1
            rng.shuffle(batches)
            yield from batches
            return
        units = [list(unit) for unit in self.units]
        rng.shuffle(units)
        batch = []
        for unit in units:
            if batch and len(batch) + len(unit) > self.batch_size:
                yield batch
                batch = []
            batch.extend(unit)
        if batch:
            yield batch

    def __len__(self) -> int:
        if self.sampling:
            return max(math.ceil(self.record_count / (2 * (self.batch_size // 2))),
                       math.ceil(self.up_draws / len(self.reverse)))
        return math.ceil(self.record_count / self.batch_size)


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


def _pad_state_items(
    values: Sequence[Sequence[torch.Tensor]],
    prototype: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = len(values)
    template = next(
        (item for row in values for item in row),
        prototype,
    )
    feature_dim = template.shape[1]
    item_count = max(1, max(len(row) for row in values))
    field_count = max(
        1,
        max((item.shape[0] for row in values for item in row), default=0),
    )
    padded = template.new_zeros((batch, item_count, field_count, feature_dim))
    field_mask = torch.ones((batch, item_count, field_count), dtype=torch.bool)
    item_mask = torch.ones((batch, item_count), dtype=torch.bool)
    for batch_index, row in enumerate(values):
        for item_index, item in enumerate(row):
            padded[batch_index, item_index, :item.shape[0]] = item
            field_mask[batch_index, item_index, :item.shape[0]] = False
            item_mask[batch_index, item_index] = False
    return padded, field_mask, item_mask


def collate_lifecycle(batch: Sequence[dict]) -> dict:
    result = {}
    for field in ("query", "support", "context", "neighbor"):
        result[field], result[f"{field}_mask"] = _pad_sequences(
            [item[field] for item in batch]
        )
    prototype = batch[0]["query"]
    aligned = batch[0].get("has_alignment", False)
    if aligned:
        prototype = prototype.new_empty(0, prototype.shape[1] + 4)
    (
        result["state"],
        result["state_field_mask"],
        result["state_item_mask"],
    ) = _pad_state_items(
        [item["state_items"] for item in batch], prototype
    )
    if aligned:
        result["state"], result["alignment"] = result["state"].split(
            [prototype.shape[1] - 4, 4], dim=-1
        )
    result.update({
        "operation": torch.tensor([item["operation"] for item in batch], dtype=torch.long),
        "factor_targets": torch.stack([item["factor_targets"] for item in batch]),
        "relation_state_target": torch.tensor(
            [item["relation_state_target"] for item in batch], dtype=torch.long
        ),
        "delta_target": torch.tensor([item["delta_target"] for item in batch]),
        "label": torch.tensor([item["label"] for item in batch]),
        "sample_weight": torch.tensor([item["sample_weight"] for item in batch]),
        "structural_features": torch.stack([
            item["structural_features"] for item in batch
        ]),
        "case_id": [item["case_id"] for item in batch],
        "group_id": [item["group_id"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "state_variant": [item["state_variant"] for item in batch],
        "pair_id": [item["pair_id"] for item in batch],
        "pair_role": [item["pair_role"] for item in batch],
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
        batch["state"], batch["state_field_mask"], batch["state_item_mask"],
        batch["context"], batch["context_mask"],
        batch["neighbor"], batch["neighbor_mask"],
        batch["structural_features"],
        batch["operation"],
        alignment=batch.get("alignment"),
    )


def compute_relation_class_weights(
    records: Sequence[dict], relation_state_count: int, cap: float = 3.0
) -> torch.Tensor:
    """Return route-local inverse-sqrt weights with unit sample mean.

    Cue and Content occupy disjoint relation vocabularies, so balancing them
    together would let the larger operation distort the smaller one.
    """
    if relation_state_count < 1 or cap < 1:
        raise ValueError("relation_state_count must be positive and cap >= 1")
    weights = torch.ones(relation_state_count, dtype=torch.float32)
    counts_by_route = {}
    for record in records:
        route = int(record["operation"])
        target = int(record["relation_state_target"])
        counts_by_route.setdefault(route, Counter())[target] += 1
    for counts in counts_by_route.values():
        total = sum(counts.values())
        raw = {target: count ** -0.5 for target, count in counts.items()}
        free = set(raw)
        balanced = {}
        while free:
            remaining_total = total - sum(
                counts[target] * value
                for target, value in balanced.items()
            )
            raw_total = sum(counts[target] * raw[target] for target in free)
            scale = remaining_total / raw_total
            newly_capped = {
                target for target in free if raw[target] * scale > cap
            }
            if not newly_capped:
                balanced.update({
                    target: raw[target] * scale for target in free
                })
                break
            for target in newly_capped:
                balanced[target] = cap
            free -= newly_capped
        for target, value in balanced.items():
            weights[target] = value
    return weights


def lifecycle_loss(
    outputs: dict,
    batch: dict,
    sign_weight: float,
    delta_weight: float,
    factor_weight: float,
    relation_weight: float = 0.05,
    pair_weight: float = 1.0,
    pair_direction_weight: float = 0.25,
    pair_margin: float = 0.05,
    sign_margin: float = 0.10,
    uncertainty_band: float = 0.10,
    regression_beta: float = 0.30,
    factor_regression_beta: float = 0.15,
    critical_delta: float = 0.30,
    critical_max_weight: float = 3.0,
    counterfactual_pointwise_weight: float = 0.50,
    pair_change_scale: float = 0.30,
    pair_change_min_weight: float = 0.25,
    pair_change_max_weight: float = 3.0,
    pair_flip_weight: float = 1.0,
    relation_class_weights: torch.Tensor | None = None,
    flip_loss: str = "difference",
) -> tuple[torch.Tensor, dict[str, float]]:
    if flip_loss not in {"difference", "endpoint"}:
        raise ValueError("unknown flip loss")
    if regression_beta <= 0 or factor_regression_beta <= 0:
        raise ValueError("regression betas must be positive")
    if critical_delta <= 0 or critical_max_weight < 1:
        raise ValueError("critical delta must be positive and max weight >= 1")
    if not 0 < counterfactual_pointwise_weight <= 1:
        raise ValueError("counterfactual pointwise weight must be in (0, 1]")
    if (
        pair_change_scale <= 0 or pair_change_min_weight <= 0
        or pair_change_max_weight < pair_change_min_weight
        or pair_flip_weight < 0
    ):
        raise ValueError("invalid pair-change weighting configuration")
    signed_label = batch["label"] * 2.0 - 1.0
    confidence = (batch["delta_target"].abs() / uncertainty_band).clamp(0.0, 1.0)
    margin_sign = F.relu(
        sign_margin - signed_label * outputs["delta_utility"]
    ) * confidence
    # A zero-utility proposal is a REJECT under the settled ``delta > 0``
    # rule.  Its regression target should remain exactly zero, so only penalize
    # predictions on the wrong (positive) side instead of forcing a negative
    # artificial margin.  Previously these rows had confidence=0 and received
    # no classification pressure at all.
    zero_target = batch["delta_target"].abs() <= 1e-8
    zero_boundary = F.relu(outputs["delta_utility"])
    sign = torch.where(zero_target, zero_boundary, margin_sign)
    delta = F.smooth_l1_loss(
        outputs["delta_utility"], batch["delta_target"],
        reduction="none", beta=regression_beta,
    )
    factor_elements = F.smooth_l1_loss(
        outputs["factor_scores"], batch["factor_targets"],
        reduction="none", beta=factor_regression_beta,
    )
    factor_emphasis = factor_elements.new_tensor(
        [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0]
    )
    if factor_elements.shape[1] != factor_emphasis.numel():
        raise ValueError("lifecycle loss expects the settled seven factors")
    factors = (factor_elements * factor_emphasis).sum(dim=1) / factor_emphasis.sum()
    relation = F.cross_entropy(
        outputs["relation_logits"], batch["relation_state_target"],
        reduction="none", weight=relation_class_weights,
    )
    positive_strength = (
        batch["delta_target"].clamp_min(0.0) / critical_delta
    ).clamp(0.0, 1.0)
    critical_weight = 1.0 + (critical_max_weight - 1.0) * positive_strength
    per_example = (
        critical_weight * (sign_weight * sign + delta_weight * delta)
        + factor_weight * factors
        + relation_weight * relation
    )
    role_weight = per_example.new_tensor([
        counterfactual_pointwise_weight if role == "counterfactual" else 1.0
        for role in batch["pair_role"]
    ])
    weights = batch["sample_weight"] * role_weight
    pointwise = (per_example * weights).sum() / weights.sum().clamp_min(1e-8)

    pair_regression_losses = []
    pair_direction_losses = []
    pair_direction_weights = []
    pair_flip_losses = []
    pair_flip_masks = []
    pair_change_weights = []
    endpoint = F.relu(
        batch["delta_target"].abs().clamp_max(pair_margin)
        - signed_label * outputs["delta_utility"]
    ) if flip_loss == "endpoint" else None
    by_pair = {}
    for index, (pair_id, role) in enumerate(zip(batch["pair_id"], batch["pair_role"])):
        by_pair.setdefault(pair_id, {})[role] = index
    for roles in by_pair.values():
        if "natural" not in roles or "counterfactual" not in roles:
            continue
        natural = roles["natural"]
        counter = roles["counterfactual"]
        predicted_change = (
            outputs["delta_utility"][counter] - outputs["delta_utility"][natural]
        )
        target_change = (
            batch["delta_target"][counter] - batch["delta_target"][natural]
        )
        change_weight = pair_change_min_weight + (
            pair_change_max_weight - pair_change_min_weight
        ) * (target_change.abs() / pair_change_scale).clamp(0.0, 1.0)
        pair_change_weights.append(change_weight)
        pair_regression_losses.append(
            F.smooth_l1_loss(
                predicted_change, target_change, beta=regression_beta
            ) * change_weight
        )
        change_confidence = (target_change.abs() / uncertainty_band).clamp(0.0, 1.0)
        pair_direction_weights.append(change_weight * change_confidence)
        pair_direction_losses.append(
            F.relu(
                pair_margin - target_change.sign() * predicted_change
            ) * change_confidence * change_weight
        )
        flip_mask = (
            batch["label"][natural] != batch["label"][counter]
        ).to(predicted_change.dtype)
        pair_flip_masks.append(flip_mask)
        penalty = (endpoint[natural] + endpoint[counter] if endpoint is not None
                   else F.relu(pair_margin - target_change.sign() * predicted_change))
        pair_flip_losses.append(penalty * change_weight * flip_mask)
    zero = outputs["delta_utility"].new_zeros(())
    pair_weight_sum = (
        torch.stack(pair_change_weights).sum().clamp_min(1e-8)
        if pair_change_weights else zero
    )
    direction_weight_sum = (
        torch.stack(pair_direction_weights).sum().clamp_min(1e-8)
        if pair_direction_weights else zero
    )
    pair_regression = (
        torch.stack(pair_regression_losses).sum() / pair_weight_sum
        if pair_regression_losses else zero
    )
    pair_direction = (
        torch.stack(pair_direction_losses).sum() / direction_weight_sum
        if pair_direction_losses else zero
    )
    pair_flip = (
        torch.stack(pair_flip_losses).sum()
        / torch.stack(pair_flip_masks).sum().clamp_min(1.0)
        if pair_flip_losses else zero
    )
    pair = (
        pair_regression + pair_direction_weight * pair_direction
        + pair_flip_weight * pair_flip
    )
    loss = pointwise + pair_weight * pair
    return loss, {
        "sign": float(sign.mean().detach()),
        "delta": float(delta.mean().detach()),
        "factors": float(factors.mean().detach()),
        "relation": float(relation.mean().detach()),
        "pair": float(pair.detach()),
        "pair_regression": float(pair_regression.detach()),
        "pair_direction": float(pair_direction.detach()),
        "pair_flip": float(pair_flip.detach()),
        "pairs": len(pair_regression_losses),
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
        "negative_recall": specificity,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "positive_rate": sum(predictions) / len(predictions),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def write_costs(rows: list[dict]) -> dict:
    """Static WRITE diagnostics only. Baselines do not replay later graph states."""
    n = len(rows)
    missed_mass = sum(abs(r["delta_target"]) for r in rows
                      if r["label"] and not r["prediction"])
    missed = missed_mass / n
    extra = sum(abs(r["delta_target"]) for r in rows
                if not r["label"] and r["prediction"]) / n
    keep_all = sum(abs(r["delta_target"]) for r in rows if not r["label"]) / n
    positive = sum(r["delta_target"] for r in rows if r["delta_target"] > 0)
    critical = [r for r in rows if r["delta_target"] >= CRITICAL_DELTA]
    kept = sum(r["prediction"] for r in critical)
    mixed_missed = sum(r["delta_target"] for r in rows if r["label"]
                       and OPERATION_NAMES[r["operation"]] == "WRITE_CUE"
                       and not r["prediction"]) / n
    mixed_extra = sum(abs(r["delta_target"]) for r in rows if not r["label"]
                      and (r["prediction"] or OPERATION_NAMES[r["operation"]] == "WRITE_CONTENT")) / n
    ratios = (1, 2, 3, 5, 10)
    return {
        "count": n,
        "false_drop_regret": missed, "false_keep_regret": extra,
        "positive_utility_total": positive,
        "positive_utility_retention": 1 - missed_mass / positive if positive else None,
        "critical_count": len(critical),
        "critical_missed": len(critical) - kept,
        "critical_recall": kept / len(critical) if critical else None,
        **{f"asymmetric_regret_{a}_1": a * missed + extra for a in ratios},
        "always_keep_regret": keep_all,
        **{f"model_cue_keep_all_content_regret_{a}_1": a * mixed_missed + mixed_extra
           for a in ratios},
        "regret_improvement_over_always_keep_3_1": (
            1 - (3 * missed + extra) / keep_all if keep_all else None
        ),
        "keep_rate": sum(r["prediction"] for r in rows) / n,
    }


def natural_metrics(rows):
    natural = [r for r in rows if r.get("pair_role") == "natural"]
    if not natural:
        return {}
    metrics = write_costs(natural)
    metrics["by_operation"] = {}
    for op in sorted({r["operation"] for r in natural}):
        group = [r for r in natural if r["operation"] == op]
        metrics["by_operation"][OPERATION_NAMES[op]] = {
            **write_costs(group),
            **classification_metrics([r["label"] for r in group],
                                     [r["prediction"] for r in group]),
        }
    return metrics


def summarize_predictions(rows: list[dict], factor_names: Sequence[str]) -> dict:
    metrics = classification_metrics(
        [row["label"] for row in rows], [row["prediction"] for row in rows]
    )
    metrics["delta_mae"] = sum(
        abs(row["delta_prediction"] - row["delta_target"]) for row in rows
    ) / len(rows)
    metrics["delta_bias"] = sum(
        row["delta_prediction"] - row["delta_target"] for row in rows
    ) / len(rows)
    total_target_magnitude = sum(abs(row["delta_target"]) for row in rows)
    total_decision_regret = sum(
        abs(row["delta_target"])
        for row in rows
        if row["prediction"] != row["label"]
    )
    metrics["decision_regret"] = total_decision_regret / len(rows)
    metrics.update(write_costs(rows))
    metrics["natural"] = natural_metrics(rows)
    metrics["normalized_decision_regret"] = (
        total_decision_regret / total_target_magnitude
        if total_target_magnitude else 0.0
    )
    metrics["critical_positive_recall"] = {}
    for threshold in (0.10, CRITICAL_DELTA, 0.50):
        critical = [row for row in rows if row["delta_target"] >= threshold]
        metrics["critical_positive_recall"][f"delta_gte_{threshold:.2f}"] = {
            "count": len(critical),
            "recall": (
                sum(row["prediction"] == 1 for row in critical) / len(critical)
                if critical else 0.0
            ),
        }
    metrics["factor_mae"] = sum(
        abs(prediction - target)
        for row in rows
        for prediction, target in zip(row["factor_predictions"], row["factor_targets"])
    ) / (len(rows) * len(factor_names))
    metrics["relation_state_accuracy"] = sum(
        row["relation_state_prediction"] == row["relation_state_target"]
        for row in rows
    ) / len(rows)
    state_names = {value: key for key, value in RELATION_STATE_IDS.items()}
    metrics["by_relation_state"] = {}
    for target in sorted({row["relation_state_target"] for row in rows}):
        selected = [row for row in rows if row["relation_state_target"] == target]
        metrics["by_relation_state"][state_names[target]] = {
            "count": len(selected),
            "natural": natural_metrics(selected),
            "recall": sum(
                row["relation_state_prediction"] == target for row in selected
            ) / len(selected),
        }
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
        operation_metrics.update(write_costs(selected))
        operation_metrics["delta_mae"] = sum(
            abs(row["delta_prediction"] - row["delta_target"]) for row in selected
        ) / len(selected)
        metrics["by_operation"][OPERATION_NAMES[operation]] = operation_metrics
    metrics["by_state_variant"] = {}
    for state_variant in sorted({row.get("state_variant", "unknown") for row in rows}):
        selected = [
            row for row in rows
            if row.get("state_variant", "unknown") == state_variant
        ]
        state_metrics = classification_metrics(
            [row["label"] for row in selected],
            [row["prediction"] for row in selected],
        )
        state_metrics["count"] = len(selected)
        state_metrics["delta_mae"] = sum(
            abs(row["delta_prediction"] - row["delta_target"])
            for row in selected
        ) / len(selected)
        metrics["by_state_variant"][state_variant] = state_metrics
    metrics["by_sample"] = {}
    for sample_id in sorted({row.get("sample_id", "unknown") for row in rows}):
        selected = [
            row for row in rows if row.get("sample_id", "unknown") == sample_id
        ]
        sample_metrics = classification_metrics(
            [row["label"] for row in selected],
            [row["prediction"] for row in selected],
        )
        sample_metrics.update(write_costs(selected))
        sample_metrics["natural"] = natural_metrics(selected)
        sample_metrics["delta_mae"] = sum(
            abs(row["delta_prediction"] - row["delta_target"])
            for row in selected
        ) / len(selected)
        sample_metrics["decision_regret"] = sum(
            abs(row["delta_target"])
            for row in selected
            if row["prediction"] != row["label"]
        ) / len(selected)
        metrics["by_sample"][sample_id] = sample_metrics

    pairs = {}
    for row in rows:
        pair_id = row.get("pair_id")
        pair_role = row.get("pair_role")
        if pair_id is not None and pair_role in {"natural", "counterfactual"}:
            pairs.setdefault(pair_id, {})[pair_role] = row
    complete_pairs = [
        pair for pair in pairs.values()
        if "natural" in pair and "counterfactual" in pair
    ]
    if complete_pairs:
        target_changes = [
            pair["counterfactual"]["delta_target"]
            - pair["natural"]["delta_target"]
            for pair in complete_pairs
        ]
        predicted_changes = [
            pair["counterfactual"]["delta_prediction"]
            - pair["natural"]["delta_prediction"]
            for pair in complete_pairs
        ]
        nonzero = [
            index for index, change in enumerate(target_changes)
            if abs(change) > 1e-8
        ]
        flip_pairs = [
            pair for pair in complete_pairs
            if pair["natural"]["label"] != pair["counterfactual"]["label"]
        ]
        directions = {}
        for label, name in ((1, "keep_to_drop"), (0, "drop_to_keep")):
            selected = [p for p in flip_pairs if p["natural"]["label"] == label]
            correct = sum(all(r["prediction"] == r["label"] for r in p.values())
                          for p in selected)
            directions[name] = {"count": len(selected), "correct": correct,
                                "accuracy": correct / len(selected) if selected else None}
            if name == "drop_to_keep":
                recovered = sum(p["counterfactual"]["prediction"] for p in selected)
                critical = [p["counterfactual"] for p in selected
                            if p["counterfactual"]["delta_target"] >= CRITICAL_DELTA]
                critical_kept = sum(r["prediction"] for r in critical)
                directions[name].update({
                    "recovered": recovered,
                    "recovery_recall": recovered / len(selected) if selected else None,
                    "critical_count": len(critical),
                    "critical_recovered": critical_kept,
                    "critical_recovery_recall": critical_kept / len(critical) if critical else None,
                })
        unchanged = [p for p, change in zip(complete_pairs, target_changes)
                     if abs(change) <= 1e-8]
        metrics["pair_response"] = {
            **directions,
            "macro_flip_accuracy": (
                sum(d["accuracy"] for d in directions.values()) / 2
                if all(d["count"] for d in directions.values()) else None
            ),
            "unchanged_count": len(unchanged),
            "unchanged_false_flip_rate": (
                sum(p["natural"]["prediction"] != p["counterfactual"]["prediction"]
                    for p in unchanged) / len(unchanged) if unchanged else None
            ),
            "count": len(complete_pairs),
            "delta_change_mae": sum(
                abs(predicted - target)
                for predicted, target in zip(predicted_changes, target_changes)
            ) / len(complete_pairs),
            "direction_accuracy": (
                sum(
                    predicted_changes[index] * target_changes[index] > 0
                    for index in nonzero
                ) / len(nonzero)
                if nonzero else 0.0
            ),
            "target_sign_flip_count": len(flip_pairs),
            "predicted_sign_flip_rate_on_target_flips": (
                sum(
                    pair["natural"]["prediction"]
                    != pair["counterfactual"]["prediction"]
                    for pair in flip_pairs
                ) / len(flip_pairs)
                if flip_pairs else 0.0
            ),
            "sign_flip_pair_accuracy": (
                sum(
                    pair["natural"]["prediction"] == pair["natural"]["label"]
                    and pair["counterfactual"]["prediction"]
                    == pair["counterfactual"]["label"]
                    for pair in flip_pairs
                ) / len(flip_pairs)
                if flip_pairs else 0.0
            ),
        }
    metrics["counts"] = dict(Counter(
        f"{OPERATION_NAMES[row['operation']]}:{row['label']}" for row in rows
    ))
    metrics["write_assessment"] = write_assessment(metrics)
    return metrics
