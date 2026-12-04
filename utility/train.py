import argparse
import random
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from utility.model import SetUtilityModel


def forward_record(model, record, device):
    return model(
        torch.as_tensor(record["candidate"], device=device).unsqueeze(0),
        torch.as_tensor(record["selected"], device=device).unsqueeze(0),
        torch.as_tensor(record["context"], device=device).unsqueeze(0),
        torch.tensor([record["operation"]], dtype=torch.long, device=device),
    )


def operation_pos_weights(records, device):
    weights = {}
    for operation in sorted({record["operation"] for record in records}):
        labels = [record["label"] for record in records if record["operation"] == operation]
        positives = sum(labels)
        negatives = len(labels) - positives
        if positives == 0 or negatives == 0:
            raise ValueError(
                f"Operation {operation} needs both positive and negative training "
                f"examples, got positives={positives} negatives={negatives}"
            )
        weights[operation] = torch.tensor(
            [negatives / positives], dtype=torch.float32, device=device
        )
    return weights


def retrieval_group_id(record):
    if record["operation"] != 1:
        return None
    if record.get("group_id"):
        return record["group_id"]
    parts = record["case_id"].split(":")
    retrieve_index = parts.index("RETRIEVE")
    if retrieve_index == 0:
        # Older general-LoCoMo records do not encode the selection stage and
        # therefore cannot safely be grouped: their selected sets differ.
        return None
    if len(parts) <= retrieve_index + 2:
        raise ValueError(f"Malformed RETRIEVE case_id: {record['case_id']}")
    return ":".join(parts[:retrieve_index + 3])


def retrieval_groups(records):
    grouped = {}
    ungrouped = []
    for record in records:
        group_id = retrieval_group_id(record)
        if group_id is None:
            ungrouped.append([record])
        else:
            grouped.setdefault(group_id, []).append(record)
    return list(grouped.values()) + ungrouped


def forward_retrieval_group(model, group, device):
    candidates = torch.cat([
        torch.as_tensor(record["candidate"], device=device) for record in group
    ]).unsqueeze(0)
    first = group[0]
    return model.score_candidates(
        candidates,
        torch.as_tensor(first["selected"], device=device).unsqueeze(0),
        torch.as_tensor(first["context"], device=device).unsqueeze(0),
        torch.ones(1, dtype=torch.long, device=device),
    ).squeeze(0)


def retrieval_group_loss(model, group, device, pos_weight, rank_weight):
    logits = forward_retrieval_group(model, group, device)
    labels = torch.tensor(
        [record["label"] for record in group], dtype=torch.float32, device=device
    )
    pointwise = F.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=pos_weight
    )
    positive_mask = labels.bool()
    positive_count = int(positive_mask.sum().item())
    negative_count = len(group) - positive_count
    if (
        rank_weight == 0
        or len(group) < 2
        or positive_count == 0
        or negative_count == 0
    ):
        return pointwise, pointwise.detach(), None
    # Multiple remaining gold candidates can all be valid next selections.
    # Minimize the negative log of their combined softmax probability mass.
    ranking = (
        torch.logsumexp(logits, dim=0)
        - torch.logsumexp(logits[positive_mask], dim=0)
    )
    return pointwise + rank_weight * ranking, pointwise.detach(), ranking.detach()


def repeated_shuffle(items, length):
    result = []
    while len(result) < length:
        cycle = list(items)
        random.shuffle(cycle)
        result.extend(cycle)
    return result[:length]


def classification_metrics(rows):
    tp = sum(row["label"] == 1 and row["prediction"] == 1 for row in rows)
    tn = sum(row["label"] == 0 and row["prediction"] == 0 for row in rows)
    fp = sum(row["label"] == 0 and row["prediction"] == 1 for row in rows)
    fn = sum(row["label"] == 1 and row["prediction"] == 0 for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    positive_scores = [row["probability"] for row in rows if row["label"] == 1]
    negative_scores = [row["probability"] for row in rows if row["label"] == 0]
    auc = sum(
        positive > negative or 0.5 * (positive == negative)
        for positive in positive_scores
        for negative in negative_scores
    ) / (len(positive_scores) * len(negative_scores))
    return {
        "accuracy": (tp + tn) / len(rows),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "positive_rate": (tp + fp) / len(rows),
        "auc": auc,
        "probability_min": min(row["probability"] for row in rows),
        "probability_max": max(row["probability"] for row in rows),
        "probability_mean": sum(row["probability"] for row in rows) / len(rows),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def best_balanced_threshold(rows):
    positives = sum(row["label"] == 1 for row in rows)
    negatives = len(rows) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Threshold selection requires both positive and negative labels")
    candidates = [0.0] + sorted({row["probability"] for row in rows}) + [1.000001]
    best_threshold = 0.5
    best_key = (-1.0, float("-inf"))
    for threshold in candidates:
        true_positives = sum(
            row["label"] == 1 and row["probability"] >= threshold for row in rows
        )
        true_negatives = sum(
            row["label"] == 0 and row["probability"] < threshold for row in rows
        )
        balanced_accuracy = 0.5 * (
            true_positives / positives + true_negatives / negatives
        )
        key = (balanced_accuracy, -abs(threshold - 0.5))
        if key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold


def retrieval_top1_accuracy(rows):
    groups = {}
    for row in rows:
        if row["operation"] == 1 and row["group_id"] is not None:
            groups.setdefault(row["group_id"], []).append(row)
    eligible = []
    for group in groups.values():
        positives = sum(row["label"] for row in group)
        if len(group) > 1 and 0 < positives < len(group):
            eligible.append(group)
    if not eligible:
        return None
    correct = sum(
        max(group, key=lambda row: row["probability"])["label"] == 1
        for group in eligible
    )
    return correct / len(eligible)


def evaluate(model, records, device, pos_weights, threshold=0.5):
    model.eval()
    rows = []
    with torch.inference_mode():
        for record in records:
            label = torch.tensor([record["label"]], dtype=torch.float32, device=device)
            logit = forward_record(model, record, device)
            probability = torch.sigmoid(logit).item()
            rows.append({
                "loss": F.binary_cross_entropy_with_logits(logit, label).item(),
                "balanced_loss": F.binary_cross_entropy_with_logits(
                    logit, label, pos_weight=pos_weights[record["operation"]]
                ).item(),
                "label": record["label"],
                "probability": probability,
                "operation": record["operation"],
                "group_id": retrieval_group_id(record),
            })
    if threshold is None:
        threshold = best_balanced_threshold(rows)
    for row in rows:
        row["prediction"] = int(row["probability"] >= threshold)
    metrics = classification_metrics(rows)
    metrics["threshold"] = threshold
    metrics["loss"] = sum(row["loss"] for row in rows) / len(rows)
    metrics["balanced_loss"] = sum(row["balanced_loss"] for row in rows) / len(rows)
    top1 = retrieval_top1_accuracy(rows)
    if top1 is not None:
        metrics["retrieval_top1_accuracy"] = top1
    for operation, name in ((0, "write"), (1, "retrieve")):
        operation_rows = [row for row in rows if row["operation"] == operation]
        if operation_rows:
            operation_metrics = classification_metrics(operation_rows)
            for key in ("balanced_accuracy", "precision", "recall", "f1"):
                metrics[f"{name}_{key}"] = operation_metrics[key]
    return metrics


def format_metrics(metrics):
    keys = (
        "loss", "balanced_loss", "accuracy", "balanced_accuracy",
        "precision", "recall", "f1", "positive_rate",
        "auc", "threshold", "probability_min", "probability_max", "probability_mean",
        "retrieval_top1_accuracy",
    )
    return " ".join(
        f"{key}={metrics[key]:.4f}" for key in keys if key in metrics
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="checkpoints/set_utility.pt")
    parser.add_argument("--hidden_dim", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--task", choices=("joint", "retrieve"), default="joint")
    parser.add_argument("--rank_weight", type=float, default=1.0)
    parser.add_argument("--init_checkpoint")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = torch.load(args.data, weights_only=False)
    if "split" in records[0]:
        train_records = [record for record in records if record["split"] == "train"]
        validation_records = [record for record in records if record["split"] == "validation"]
        test_records = [record for record in records if record["split"] == "test"]
    else:
        samples = sorted({record["sample_id"] for record in records})
        random.shuffle(samples)
        validation_samples = set(samples[:max(1, len(samples) // 10)])
        train_records = [record for record in records if record["sample_id"] not in validation_samples]
        validation_records = [record for record in records if record["sample_id"] in validation_samples]
        test_records = validation_records

    print("labels", Counter(
        (record.get("split", "unspecified"), record["operation"], record["label"])
        for record in records
    ))
    if args.task == "retrieve":
        train_records = [record for record in train_records if record["operation"] == 1]
        validation_records = [
            record for record in validation_records if record["operation"] == 1
        ]
        test_records = [record for record in test_records if record["operation"] == 1]
    if not train_records or not validation_records or not test_records:
        raise ValueError(f"Task {args.task} has an empty train/validation/test split")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weights = operation_pos_weights(train_records, device)
    print("pos_weight " + " ".join(
        f"{('WRITE', 'RETRIEVE')[operation]}={weight.item():.4f}"
        for operation, weight in pos_weights.items()
    ))

    write_records = [record for record in train_records if record["operation"] == 0]
    retrieve_records = [record for record in train_records if record["operation"] == 1]
    if not retrieve_records:
        raise ValueError("Training requires RETRIEVE records")
    if args.task == "joint" and not write_records:
        raise ValueError("Joint training requires WRITE records")
    retrieve_units = retrieval_groups(retrieve_records)
    ranked_units = sum(
        len(group) > 1
        and 0 < sum(record["label"] for record in group) < len(group)
        for group in retrieve_units
    )
    multi_positive_units = sum(
        sum(record["label"] for record in group) > 1
        for group in retrieve_units
    )
    terminal_units = sum(
        not any(record["label"] for record in group)
        for group in retrieve_units
    )
    group_schemas = Counter(
        record.get("group_schema", "legacy") for record in retrieve_records
    )
    print(
        f"training task={args.task} write_records={len(write_records)} "
        f"retrieve_records={len(retrieve_records)} retrieve_groups={len(retrieve_units)} "
        f"ranked_groups={ranked_units} multi_positive_groups={multi_positive_units} "
        f"terminal_groups={terminal_units} rank_weight={args.rank_weight:.4f} "
        f"group_schemas={dict(group_schemas)}"
    )

    input_dim = train_records[0]["candidate"].shape[1]
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model_config = dict(initial["config"])
        if model_config["input_dim"] != input_dim:
            raise ValueError(
                f"Checkpoint input_dim={model_config['input_dim']} but data input_dim={input_dim}"
            )
        if not model_config.get("normalize_inputs", False):
            raise ValueError("Refusing to fine-tune a pre-normalization checkpoint")
        model = SetUtilityModel(**model_config).to(device)
        model.load_state_dict(initial["model_state"])
        print(f"initialized model from {args.init_checkpoint}")
    else:
        model = SetUtilityModel(
            input_dim,
            args.hidden_dim,
            args.heads,
            args.dropout,
            normalize_inputs=True,
        ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_validation = (
        float("-inf"), float("-inf"), float("-inf"), float("-inf")
    )
    for epoch in range(1, args.epochs + 1):
        if args.task == "joint":
            epoch_steps = max(len(write_records), len(retrieve_units))
            epoch_writes = repeated_shuffle(write_records, epoch_steps)
            epoch_retrievals = repeated_shuffle(retrieve_units, epoch_steps)
        else:
            epoch_steps = len(retrieve_units)
            epoch_writes = [None] * epoch_steps
            epoch_retrievals = repeated_shuffle(retrieve_units, epoch_steps)
        model.train()
        optimizer.zero_grad()
        epoch_loss = 0.0
        epoch_pointwise = 0.0
        epoch_ranking = 0.0
        ranking_steps = 0
        for step, (write_record, retrieve_group) in enumerate(
            zip(epoch_writes, epoch_retrievals), start=1
        ):
            losses = []
            if write_record is not None:
                label = torch.tensor(
                    [write_record["label"]], dtype=torch.float32, device=device
                )
                write_loss = F.binary_cross_entropy_with_logits(
                    forward_record(model, write_record, device),
                    label,
                    pos_weight=pos_weights[0],
                )
                losses.append(write_loss)
            retrieve_loss, pointwise, ranking = retrieval_group_loss(
                model, retrieve_group, device, pos_weights[1], args.rank_weight
            )
            losses.append(retrieve_loss)
            loss = torch.stack(losses).mean()
            epoch_loss += loss.item()
            epoch_pointwise += pointwise.item()
            if ranking is not None:
                epoch_ranking += ranking.item()
                ranking_steps += 1
            (loss / args.accumulate).backward()
            if step % args.accumulate == 0 or step == epoch_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        validation = evaluate(
            model, validation_records, device, pos_weights, threshold=None
        )
        print(
            f"epoch={epoch} train_loss={epoch_loss / epoch_steps:.4f} "
            f"retrieve_bce={epoch_pointwise / epoch_steps:.4f} "
            f"retrieve_rank={epoch_ranking / max(1, ranking_steps):.4f} "
            + format_metrics(validation)
        )
        selection_key = (
            validation.get("retrieval_top1_accuracy", float("-inf")),
            validation["auc"],
            validation["balanced_accuracy"],
            -validation["balanced_loss"],
        )
        if selection_key > best_validation:
            best_validation = selection_key
            torch.save({
                "config": model.checkpoint_config(),
                "model_state": model.state_dict(),
                "validation": validation,
                "threshold": validation["threshold"],
                "training": {
                    "task": args.task,
                    "rank_weight": args.rank_weight,
                    "init_checkpoint": args.init_checkpoint,
                    "group_schemas": dict(group_schemas),
                },
            }, output)

    checkpoint = torch.load(output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test = evaluate(
        model, test_records, device, pos_weights,
        threshold=checkpoint.get("threshold", 0.5),
    )
    print("test " + format_metrics(test))


if __name__ == "__main__":
    main()
