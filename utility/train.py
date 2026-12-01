import argparse
import math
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
    for operation in (0, 1):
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


def evaluate(model, records, device, pos_weights):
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
                "prediction": int(probability >= 0.5),
                "probability": probability,
                "operation": record["operation"],
            })
    metrics = classification_metrics(rows)
    metrics["loss"] = sum(row["loss"] for row in rows) / len(rows)
    metrics["balanced_loss"] = sum(row["balanced_loss"] for row in rows) / len(rows)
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
        "auc", "probability_min", "probability_max", "probability_mean",
    )
    return " ".join(f"{key}={metrics[key]:.4f}" for key in keys)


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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weights = operation_pos_weights(train_records, device)
    print("labels", Counter(
        (record.get("split", "unspecified"), record["operation"], record["label"])
        for record in records
    ))
    print(
        f"pos_weight WRITE={pos_weights[0].item():.4f} "
        f"RETRIEVE={pos_weights[1].item():.4f}"
    )

    write_records = [record for record in train_records if record["operation"] == 0]
    retrieve_records = [record for record in train_records if record["operation"] == 1]
    write_repeats = math.ceil(len(retrieve_records) / len(write_records))
    train_records = retrieve_records + write_records * write_repeats

    model = SetUtilityModel(
        train_records[0]["candidate"].shape[1],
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
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_records)
        model.train()
        optimizer.zero_grad()
        epoch_loss = 0.0
        for step, record in enumerate(train_records, start=1):
            label = torch.tensor([record["label"]], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(
                forward_record(model, record, device),
                label,
                pos_weight=pos_weights[record["operation"]],
            )
            epoch_loss += loss.item()
            (loss / args.accumulate).backward()
            if step % args.accumulate == 0 or step == len(train_records):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        validation = evaluate(model, validation_records, device, pos_weights)
        print(
            f"epoch={epoch} train_balanced_loss={epoch_loss / len(train_records):.4f} "
            + format_metrics(validation)
        )
        if validation["balanced_loss"] < best_loss:
            best_loss = validation["balanced_loss"]
            torch.save({
                "config": model.checkpoint_config(),
                "model_state": model.state_dict(),
                "validation": validation,
            }, output)

    checkpoint = torch.load(output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test = evaluate(model, test_records, device, pos_weights)
    print("test " + format_metrics(test))


if __name__ == "__main__":
    main()
