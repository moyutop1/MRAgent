import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from utility.model import SetUtilityModel
from utility.retrieval_metrics import (
    best_group_threshold,
    grouped_retrieval_metrics,
)
from utility.retrieval_groups import oversample_nonterminal_groups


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


def retrieval_group_loss(
    model, group, device, rank_weight, hard_negative_k, rank_margin,
):
    logits = forward_retrieval_group(model, group, device)
    labels = torch.tensor(
        [record["label"] for record in group], dtype=torch.float32, device=device
    )
    positive_mask = labels.bool()
    negative_mask = ~positive_mask
    positive_logits = logits[positive_mask]
    negative_logits = logits[negative_mask]
    if hard_negative_k and negative_logits.numel() > hard_negative_k:
        hard_negatives = torch.topk(negative_logits, hard_negative_k).values
    else:
        hard_negatives = negative_logits

    class_losses = []
    if positive_logits.numel():
        class_losses.append(F.softplus(-positive_logits).mean())
    if hard_negatives.numel():
        class_losses.append(F.softplus(hard_negatives).mean())
    pointwise = torch.stack(class_losses).mean()
    if (
        rank_weight == 0
        or positive_logits.numel() == 0
        or hard_negatives.numel() == 0
    ):
        return pointwise, pointwise.detach(), None
    # Every remaining gold candidate must outrank the hardest current
    # negatives. Unlike a summed positive softmax mass, this cannot be solved
    # by assigning all probability to only one easy positive.
    ranking = F.softplus(
        rank_margin
        - positive_logits.unsqueeze(1)
        + hard_negatives.unsqueeze(0)
    ).mean()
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


def evaluate(model, records, device, threshold=0.5, return_rows=False):
    model.eval()
    rows = []
    with torch.inference_mode():
        retrieval_records = [record for record in records if record["operation"] == 1]
        for group in retrieval_groups(retrieval_records):
            logits = forward_retrieval_group(model, group, device)
            labels = torch.tensor(
                [record["label"] for record in group],
                dtype=torch.float32, device=device,
            )
            losses = F.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            probabilities = torch.sigmoid(logits)
            for record, loss, probability in zip(group, losses, probabilities):
                rows.append({
                    "loss": loss.item(),
                    "label": record["label"],
                    "probability": probability.item(),
                    "operation": record["operation"],
                    "group_id": retrieval_group_id(record),
                    "terminal_group": bool(record.get("terminal_group", False)),
                    "case_id": record.get("case_id"),
                })
        for record in (record for record in records if record["operation"] != 1):
            label = torch.tensor(
                [record["label"]], dtype=torch.float32, device=device
            )
            logit = forward_record(model, record, device)
            rows.append({
                "loss": F.binary_cross_entropy_with_logits(logit, label).item(),
                "label": record["label"],
                "probability": torch.sigmoid(logit).item(),
                "operation": record["operation"],
                "group_id": None,
                "terminal_group": False,
                "case_id": record.get("case_id"),
            })
    if threshold is None:
        threshold = best_group_threshold(rows)
        if threshold is None:
            threshold = best_balanced_threshold(rows)
    for row in rows:
        row["prediction"] = int(row["probability"] >= threshold)
    metrics = classification_metrics(rows)
    metrics["threshold"] = threshold
    metrics["loss"] = sum(row["loss"] for row in rows) / len(rows)
    positive_losses = [row["loss"] for row in rows if row["label"] == 1]
    negative_losses = [row["loss"] for row in rows if row["label"] == 0]
    if positive_losses and negative_losses:
        metrics["balanced_loss"] = 0.5 * (
            sum(positive_losses) / len(positive_losses)
            + sum(negative_losses) / len(negative_losses)
        )
    metrics.update(grouped_retrieval_metrics(rows, threshold))
    for operation, name in ((0, "write"), (1, "retrieve")):
        operation_rows = [row for row in rows if row["operation"] == operation]
        if operation_rows:
            operation_metrics = classification_metrics(operation_rows)
            for key in ("balanced_accuracy", "precision", "recall", "f1"):
                metrics[f"{name}_{key}"] = operation_metrics[key]
    if return_rows:
        return metrics, rows
    return metrics


def format_metrics(metrics):
    keys = (
        "loss", "balanced_loss", "accuracy", "balanced_accuracy",
        "precision", "recall", "f1", "positive_rate",
        "auc", "threshold", "probability_min", "probability_max", "probability_mean",
        "retrieval_top1_accuracy", "retrieval_nonterminal_accuracy",
        "retrieval_terminal_accuracy", "retrieval_group_balanced_accuracy",
        "retrieval_group_accuracy",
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
    parser.add_argument("--hard_negative_k", type=int, default=32)
    parser.add_argument("--rank_margin", type=float, default=1.0)
    parser.add_argument(
        "--nonterminal_repeat", type=int, default=1,
        help=(
            "Repeat positive-bearing retrieval groups this many times per "
            "epoch; terminal all-negative groups remain once."
        ),
    )
    parser.add_argument("--init_checkpoint")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.hard_negative_k < 0:
        raise ValueError("--hard_negative_k must be non-negative")
    if args.rank_margin < 0:
        raise ValueError("--rank_margin must be non-negative")
    if args.nonterminal_repeat < 1:
        raise ValueError("--nonterminal_repeat must be at least 1")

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

    write_records = [record for record in train_records if record["operation"] == 0]
    retrieve_records = [record for record in train_records if record["operation"] == 1]
    if not retrieve_records:
        raise ValueError("Training requires RETRIEVE records")
    if args.task == "joint" and not write_records:
        raise ValueError("Joint training requires WRITE records")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weights = operation_pos_weights(write_records, device) if write_records else {}
    if pos_weights:
        print("applied_pos_weight " + " ".join(
            f"{('WRITE', 'RETRIEVE')[operation]}={weight.item():.4f}"
            for operation, weight in pos_weights.items()
        ))
    retrieve_positives = sum(record["label"] for record in retrieve_records)
    print(
        "retrieval_record_ratio "
        f"positives={retrieve_positives} "
        f"negatives={len(retrieve_records) - retrieve_positives} "
        "global_pos_weight=disabled"
    )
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
    epoch_retrieve_units = oversample_nonterminal_groups(
        retrieve_units, args.nonterminal_repeat
    )
    group_schemas = Counter(
        record.get("group_schema", "legacy") for record in retrieve_records
    )
    print(
        f"training task={args.task} write_records={len(write_records)} "
        f"retrieve_records={len(retrieve_records)} retrieve_groups={len(retrieve_units)} "
        f"ranked_groups={ranked_units} multi_positive_groups={multi_positive_units} "
        f"terminal_groups={terminal_units} rank_weight={args.rank_weight:.4f} "
        f"hard_negative_k={args.hard_negative_k} "
        f"rank_margin={args.rank_margin:.4f} "
        f"nonterminal_repeat={args.nonterminal_repeat} "
        f"epoch_retrieve_groups={len(epoch_retrieve_units)} "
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
    history_path = output.with_suffix(output.suffix + ".history.jsonl")
    history_path.write_text("", encoding="utf-8")
    history = []
    best_validation = (
        float("-inf"), float("-inf"), float("-inf"), float("-inf")
    )
    for epoch in range(1, args.epochs + 1):
        if args.task == "joint":
            epoch_steps = max(len(write_records), len(epoch_retrieve_units))
            epoch_writes = repeated_shuffle(write_records, epoch_steps)
            epoch_retrievals = repeated_shuffle(
                epoch_retrieve_units, epoch_steps
            )
        else:
            epoch_steps = len(epoch_retrieve_units)
            epoch_writes = [None] * epoch_steps
            epoch_retrievals = repeated_shuffle(
                epoch_retrieve_units, epoch_steps
            )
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
                model, retrieve_group, device, args.rank_weight,
                args.hard_negative_k, args.rank_margin,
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
        validation = evaluate(model, validation_records, device, threshold=None)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": epoch_loss / epoch_steps,
            "retrieve_bce": epoch_pointwise / epoch_steps,
            "retrieve_rank": epoch_ranking / max(1, ranking_steps),
            "validation": validation,
        }
        history.append(epoch_summary)
        with history_path.open("a", encoding="utf-8") as history_output:
            history_output.write(
                json.dumps(epoch_summary, ensure_ascii=False) + "\n"
            )
        print(
            f"epoch={epoch} train_loss={epoch_loss / epoch_steps:.4f} "
            f"retrieve_bce={epoch_pointwise / epoch_steps:.4f} "
            f"retrieve_rank={epoch_ranking / max(1, ranking_steps):.4f} "
            + format_metrics(validation)
        )
        selection_key = (
            validation.get("retrieval_top1_accuracy", float("-inf")),
            validation.get(
                "retrieval_group_balanced_accuracy", float("-inf")
            ),
            validation["auc"],
            validation["balanced_accuracy"],
        )
        if selection_key > best_validation:
            best_validation = selection_key
            torch.save({
                "config": model.checkpoint_config(),
                "model_state": model.state_dict(),
                "validation": validation,
                "threshold": validation["threshold"],
                "epoch": epoch,
                "training": {
                    "task": args.task,
                    "rank_weight": args.rank_weight,
                    "hard_negative_k": args.hard_negative_k,
                    "rank_margin": args.rank_margin,
                    "nonterminal_repeat": args.nonterminal_repeat,
                    "init_checkpoint": args.init_checkpoint,
                    "group_schemas": dict(group_schemas),
                },
            }, output)

    checkpoint = torch.load(output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    validation, validation_rows = evaluate(
        model, validation_records, device,
        threshold=checkpoint.get("threshold", 0.5), return_rows=True,
    )
    test, test_rows = evaluate(
        model, test_records, device,
        threshold=checkpoint.get("threshold", 0.5), return_rows=True,
    )
    print("test " + format_metrics(test))

    metrics_path = output.with_suffix(output.suffix + ".metrics.json")
    metrics_path.write_text(json.dumps({
        "checkpoint": str(output),
        "best_epoch": checkpoint.get("epoch"),
        "training": checkpoint.get("training", {}),
        "validation": validation,
        "test": test,
        "history": history,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    predictions_path = output.with_suffix(output.suffix + ".predictions.jsonl")
    with predictions_path.open("w", encoding="utf-8") as predictions_output:
        for split, rows in (("validation", validation_rows), ("test", test_rows)):
            for row in rows:
                predictions_output.write(json.dumps({
                    **row,
                    "split": split,
                }, ensure_ascii=False) + "\n")
    print(f"history: {history_path}")
    print(f"metrics: {metrics_path}")
    print(f"predictions: {predictions_path}")


if __name__ == "__main__":
    main()
