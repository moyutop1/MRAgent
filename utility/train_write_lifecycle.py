"""Train the shared multi-task lifecycle WRITE utility model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.write_lifecycle_model import LifecycleUtilityModel
from utility.write_lifecycle_training import (
    IndexedLifecycleDataset,
    collate_lifecycle,
    forward_batch,
    lifecycle_loss,
    move_batch,
    summarize_predictions,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, factor_names) -> tuple[dict, list[dict]]:
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            case_ids = batch["case_id"]
            batch = move_batch(batch, device)
            outputs = forward_batch(model, batch)
            factor_predictions = outputs["factor_scores"].cpu().tolist()
            factor_targets = batch["factor_targets"].cpu().tolist()
            deltas = outputs["delta_utility"].cpu().tolist()
            delta_targets = batch["delta_target"].cpu().tolist()
            operations = batch["operation"].cpu().tolist()
            labels = batch["label"].long().cpu().tolist()
            for values in zip(
                case_ids, operations, labels, deltas, delta_targets,
                factor_predictions, factor_targets,
            ):
                case_id, operation, label, delta, delta_target, factors, targets = values
                rows.append({
                    "case_id": case_id,
                    "operation": operation,
                    "label": label,
                    "prediction": int(delta > 0),
                    "delta_prediction": delta,
                    "delta_target": delta_target,
                    "factor_predictions": factors,
                    "factor_targets": targets,
                })
    return summarize_predictions(rows, factor_names), rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train shared Cue/Tag+Content lifecycle utility."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--classification-weight", type=float, default=1.0)
    parser.add_argument("--delta-weight", type=float, default=1.0)
    parser.add_argument("--factor-weight", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    seed_everything(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(args.data, map_location="cpu", weights_only=False)
    dataset = IndexedLifecycleDataset(bundle)
    if any(record.get("split") != "train" for record in bundle["records"]):
        raise ValueError("this all-train command requires every record split=train")
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
        generator=torch.Generator().manual_seed(args.seed),
    )
    evaluation_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
    )
    model = LifecycleUtilityModel(
        input_dim=dataset.input_dim,
        factor_count=len(bundle["factor_names"]),
        hidden_dim=args.hidden_dim,
        num_heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    if any("operation_embedding" in name for name, _ in model.named_parameters()):
        raise RuntimeError("lifecycle model must not contain an operation embedding")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history_path = output.with_suffix(output.suffix + ".history.jsonl")
    history_path.write_text("", encoding="utf-8")
    best_loss = float("inf")
    print(
        f"device={device} records={len(dataset)} input_dim={dataset.input_dim} "
        f"embedding={bundle['embedding_provider']}/{bundle['embedding_model']} "
        f"weight_config={bundle['weight_config']}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "classification": 0.0, "delta": 0.0, "factors": 0.0}
        examples = 0
        for batch in train_loader:
            batch_size = len(batch["case_id"])
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = forward_batch(model, batch)
            loss, components = lifecycle_loss(
                outputs, batch,
                args.classification_weight,
                args.delta_weight,
                args.factor_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            totals["loss"] += float(loss.detach()) * batch_size
            for name, value in components.items():
                totals[name] += value * batch_size
            examples += batch_size
        train_metrics, prediction_rows = evaluate(
            model, evaluation_loader, device, bundle["factor_names"]
        )
        summary = {
            "epoch": epoch,
            "loss": {key: value / examples for key, value in totals.items()},
            "train_metrics": train_metrics,
        }
        with history_path.open("a", encoding="utf-8") as target:
            target.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(
            f"epoch={epoch} loss={summary['loss']['loss']:.4f} "
            f"classification={summary['loss']['classification']:.4f} "
            f"delta={summary['loss']['delta']:.4f} "
            f"factors={summary['loss']['factors']:.4f} "
            f"accuracy={train_metrics['accuracy']:.4f} "
            f"balanced_accuracy={train_metrics['balanced_accuracy']:.4f} "
            f"delta_mae={train_metrics['delta_mae']:.4f} "
            f"factor_mae={train_metrics['factor_mae']:.4f}"
        )
        if summary["loss"]["loss"] < best_loss:
            best_loss = summary["loss"]["loss"]
            torch.save({
                "schema_version": "write-lifecycle-checkpoint-v1",
                "config": model.checkpoint_config(),
                "model_state": model.state_dict(),
                "epoch": epoch,
                "train_loss": best_loss,
                "train_metrics": train_metrics,
                "factor_names": bundle["factor_names"],
                "operation_ids": bundle["operation_ids"],
                "embedding_provider": bundle["embedding_provider"],
                "embedding_model": bundle["embedding_model"],
                "weight_config": bundle["weight_config"],
                "loss_weights": {
                    "classification": args.classification_weight,
                    "delta": args.delta_weight,
                    "factors": args.factor_weight,
                },
                "decision_rule": "KEEP iff delta_utility > 0",
                "operation_routing": "parameter-free structured routing; shared parameters",
            }, output)
            if args.save_predictions:
                predictions_path = output.with_suffix(output.suffix + ".predictions.jsonl")
                with predictions_path.open("w", encoding="utf-8") as target:
                    for row in prediction_rows:
                        target.write(json.dumps(row, ensure_ascii=False) + "\n")

    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    metrics_path = output.with_suffix(output.suffix + ".metrics.json")
    metrics_path.write_text(json.dumps({
        "checkpoint": str(output),
        "best_epoch_by_training_loss": checkpoint["epoch"],
        "train_loss": checkpoint["train_loss"],
        "train_metrics": checkpoint["train_metrics"],
        "no_validation_or_test_by_request": True,
        "history": str(history_path),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"checkpoint: {output}")
    print(f"history: {history_path}")
    print(f"metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
