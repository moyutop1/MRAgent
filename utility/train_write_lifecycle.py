"""Train the shared multi-task lifecycle WRITE utility model."""

from __future__ import annotations

import argparse
import json
import math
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
    PairBatchSampler,
    collate_lifecycle,
    compute_relation_class_weights,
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
            group_ids = batch["group_id"]
            sample_ids = batch["sample_id"]
            state_variants = batch["state_variant"]
            pair_ids = batch["pair_id"]
            pair_roles = batch["pair_role"]
            batch = move_batch(batch, device)
            outputs = forward_batch(model, batch)
            factor_predictions = outputs["factor_scores"].cpu().tolist()
            factor_targets = batch["factor_targets"].cpu().tolist()
            relation_predictions = outputs["relation_logits"].argmax(dim=1).cpu().tolist()
            relation_targets = batch["relation_state_target"].cpu().tolist()
            deltas = outputs["delta_utility"].cpu().tolist()
            delta_targets = batch["delta_target"].cpu().tolist()
            operations = batch["operation"].cpu().tolist()
            labels = batch["label"].long().cpu().tolist()
            for values in zip(
                case_ids, group_ids, sample_ids, state_variants,
                pair_ids, pair_roles, operations, labels, deltas, delta_targets,
                factor_predictions, factor_targets,
                relation_predictions, relation_targets,
            ):
                (
                    case_id, group_id, sample_id, state_variant,
                    pair_id, pair_role, operation, label, delta, delta_target,
                    factors, targets, relation_prediction, relation_target,
                ) = values
                rows.append({
                    "case_id": case_id,
                    "group_id": group_id,
                    "sample_id": sample_id,
                    "state_variant": state_variant,
                    "pair_id": pair_id,
                    "pair_role": pair_role,
                    "operation": operation,
                    "label": label,
                    "prediction": int(delta > 0),
                    "delta_prediction": delta,
                    "delta_target": delta_target,
                    "factor_predictions": factors,
                    "factor_targets": targets,
                    "relation_state_prediction": relation_prediction,
                    "relation_state_target": relation_target,
                })
    return summarize_predictions(rows, factor_names), rows


def development_selection_key(metrics: dict) -> tuple:
    """Prefer gate passage, then a fixed utility-quality composite."""
    critical = metrics["critical_positive_recall"]["delta_gte_0.30"]["recall"]
    eligible_states = [
        values["balanced_accuracy"]
        for values in metrics["by_state_variant"].values()
        if values["tp"] + values["fn"] > 0
        and values["tn"] + values["fp"] > 0
    ]
    minimum_state_ba = min(eligible_states, default=0.0)
    gates_pass = (
        metrics["balanced_accuracy"] >= 0.85
        and metrics["delta_mae"] <= 0.12
        and critical >= 0.95
    )
    pair_flip = metrics.get("pair_response", {}).get(
        "predicted_sign_flip_rate_on_target_flips", 0.0
    )
    composite = (
        0.30 * min(metrics["balanced_accuracy"] / 0.85, 1.0)
        + 0.35 * min(critical / 0.95, 1.0)
        + 0.20 * min(0.12 / max(metrics["delta_mae"], 1e-8), 1.0)
        + 0.15 * pair_flip
    )
    return (
        int(gates_pass),
        composite,
        critical,
        metrics["balanced_accuracy"],
        -metrics["delta_mae"],
        pair_flip,
        minimum_state_ba,
    )


def validate_development_bundle(train_bundle: dict, development_bundle: dict) -> None:
    development_splits = {
        record.get("split") for record in development_bundle["records"]
    }
    if development_splits not in ({"validation"}, {"test"}):
        raise ValueError(
            "development-data must contain one pure validation split "
            f"(legacy split=test is also accepted); found {development_splits}"
        )
    train_samples = {record["sample_id"] for record in train_bundle["records"]}
    development_samples = {
        record["sample_id"] for record in development_bundle["records"]
    }
    overlap = train_samples & development_samples
    if overlap:
        raise ValueError(f"training/development conversation leakage: {sorted(overlap)}")
    for field in (
        "embedding_provider", "embedding_model", "input_dim", "factor_names",
        "operation_ids", "structural_feature_names", "structural_dim",
        "field_role_ids", "field_role_dim", "state_encoding", "alignment_version",
    ):
        if train_bundle.get(field) != development_bundle.get(field):
            raise ValueError(f"training/development {field} mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train shared Cue/Tag+Content lifecycle utility."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--development-data",
        help=(
            "Optional strict split=validation bundle evaluated after every epoch. "
            "It never contributes gradients and saves .best_development.pt."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--comparison", choices=("none", "field", "token"), default="none")
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--sign-weight", type=float, default=1.0)
    parser.add_argument("--delta-weight", type=float, default=2.0)
    parser.add_argument("--factor-weight", type=float, default=1.0)
    parser.add_argument("--relation-weight", type=float, default=0.15)
    parser.add_argument("--pair-weight", type=float, default=1.0)
    parser.add_argument("--pair-direction-weight", type=float, default=0.5)
    parser.add_argument("--pair-flip-weight", type=float, default=1.0)
    parser.add_argument("--flip-loss", choices=("difference", "endpoint"), default="difference")
    parser.add_argument("--flip-ratio", type=int,
                        help="Target maximum KEEP->DROP / DROP->KEEP train pair ratio")
    parser.add_argument("--pair-margin", type=float, default=0.05)
    parser.add_argument("--sign-margin", type=float, default=0.10)
    parser.add_argument("--uncertainty-band", type=float, default=0.10)
    parser.add_argument(
        "--regression-beta", type=float, default=0.30,
        help="Huber transition for delta and paired delta-change regression",
    )
    parser.add_argument("--factor-regression-beta", type=float, default=0.15)
    parser.add_argument("--critical-max-weight", type=float, default=3.0)
    parser.add_argument(
        "--counterfactual-pointwise-weight", type=float, default=0.5,
        help=(
            "Pointwise loss multiplier for synthetic counterfactual rows; "
            "paired state-change losses remain fully weighted"
        ),
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="cosine"
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("epochs and batch-size must be positive")
    if (
        args.sign_margin < 0 or args.pair_margin < 0
        or args.uncertainty_band <= 0 or args.pair_direction_weight < 0
        or args.regression_beta <= 0 or args.factor_regression_beta <= 0
        or args.pair_flip_weight < 0 or args.critical_max_weight < 1
        or not 0 < args.counterfactual_pointwise_weight <= 1
    ):
        raise ValueError(
            "margins must be non-negative; uncertainty-band and "
            "regression betas must be positive; loss weights must be valid"
        )
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("warmup-ratio must be in [0, 1)")
    if not 0.0 < args.min_lr_ratio <= 1.0:
        raise ValueError("min-lr-ratio must be in (0, 1]")
    seed_everything(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(args.data, map_location="cpu", weights_only=False)
    dataset = IndexedLifecycleDataset(bundle)
    if (args.comparison == "token") != (dataset.alignment is not None):
        raise ValueError("use token-aligned PT only with --comparison token")
    if any(record.get("split") != "train" for record in bundle["records"]):
        raise ValueError("this all-train command requires every record split=train")
    pair_sampler = PairBatchSampler(
        bundle["records"], args.batch_size, seed=args.seed, flip_ratio=args.flip_ratio
    )
    if pair_sampler.sampling:
        print("train_flip_sampling", pair_sampler.sampling, flush=True)
    train_loader = DataLoader(
        dataset,
        batch_sampler=pair_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
    )
    evaluation_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
    )
    development_loader = None
    if args.development_data:
        development_bundle = torch.load(
            args.development_data, map_location="cpu", weights_only=False
        )
        validate_development_bundle(bundle, development_bundle)
        development_dataset = IndexedLifecycleDataset(development_bundle)
        development_loader = DataLoader(
            development_dataset,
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
        structural_dim=dataset.structural_dim,
        relation_state_count=len(bundle["relation_state_ids"]),
        comparison=args.comparison,
    ).to(device)
    if any("operation_embedding" in name for name, _ in model.named_parameters()):
        raise RuntimeError("lifecycle model must not contain an operation embedding")
    relation_class_weights = compute_relation_class_weights(
        bundle["records"], len(bundle["relation_state_ids"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_multiplier(step: int) -> float:
        if args.lr_schedule == "constant":
            return 1.0
        if warmup_steps and step < warmup_steps:
            return max(1, step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history_path = output.with_suffix(output.suffix + ".history.jsonl")
    last_path = output.with_name(output.stem + ".last" + output.suffix)
    delta_path = output.with_name(output.stem + ".best_delta" + output.suffix)
    development_path = output.with_name(
        output.stem + ".best_development" + output.suffix
    )
    history_path.write_text("", encoding="utf-8")
    best_delta = float("inf")
    best_development_key = None
    print(
        f"device={device} records={len(dataset)} input_dim={dataset.input_dim} "
        f"embedding={bundle['embedding_provider']}/{bundle['embedding_model']} "
        f"weight_config={bundle['weight_config']} "
        f"relation_class_weights={relation_class_weights.cpu().tolist()}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {
            "loss": 0.0, "sign": 0.0, "delta": 0.0,
            "factors": 0.0, "pair": 0.0, "pair_regression": 0.0,
            "relation": 0.0,
            "pair_direction": 0.0, "pair_flip": 0.0, "pairs": 0.0,
        }
        examples = 0
        for batch in train_loader:
            batch_size = len(batch["case_id"])
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = forward_batch(model, batch)
            loss, components = lifecycle_loss(
                outputs, batch,
                sign_weight=args.sign_weight,
                delta_weight=args.delta_weight,
                factor_weight=args.factor_weight,
                relation_weight=args.relation_weight,
                pair_weight=args.pair_weight,
                pair_direction_weight=args.pair_direction_weight,
                pair_margin=args.pair_margin,
                sign_margin=args.sign_margin,
                uncertainty_band=args.uncertainty_band,
                regression_beta=args.regression_beta,
                factor_regression_beta=args.factor_regression_beta,
                critical_max_weight=args.critical_max_weight,
                counterfactual_pointwise_weight=(
                    args.counterfactual_pointwise_weight
                ),
                pair_flip_weight=args.pair_flip_weight,
                flip_loss=args.flip_loss,
                relation_class_weights=relation_class_weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            totals["loss"] += float(loss.detach()) * batch_size
            for name, value in components.items():
                totals[name] += value * batch_size
            examples += batch_size
        train_metrics, prediction_rows = evaluate(
            model, evaluation_loader, device, bundle["factor_names"]
        )
        development_metrics = None
        if development_loader is not None:
            development_metrics, _ = evaluate(
                model, development_loader, device, bundle["factor_names"]
            )
        development_key = (
            development_selection_key(development_metrics)
            if development_metrics is not None else None
        )
        summary = {
            "flip_sampling": pair_sampler.sampling,
            "flip_loss": args.flip_loss,
            "epoch": epoch,
            "loss": {key: value / examples for key, value in totals.items()},
            "train_metrics": train_metrics,
            "development_metrics": development_metrics,
            "development_selection_composite": (
                development_key[1] if development_key is not None else None
            ),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        with history_path.open("a", encoding="utf-8") as target:
            target.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(
            f"epoch={epoch} loss={summary['loss']['loss']:.4f} "
            f"sign={summary['loss']['sign']:.4f} "
            f"delta={summary['loss']['delta']:.4f} "
            f"factors={summary['loss']['factors']:.4f} "
            f"relation={summary['loss']['relation']:.4f} "
            f"pair={summary['loss']['pair']:.4f} "
            f"accuracy={train_metrics['accuracy']:.4f} "
            f"balanced_accuracy={train_metrics['balanced_accuracy']:.4f} "
            f"delta_mae={train_metrics['delta_mae']:.4f} "
            f"factor_mae={train_metrics['factor_mae']:.4f}"
        )
        if development_metrics is not None:
            critical = development_metrics["critical_positive_recall"][
                "delta_gte_0.30"
            ]["recall"]
            print(
                f"development epoch={epoch} "
                f"balanced_accuracy={development_metrics['balanced_accuracy']:.4f} "
                f"delta_mae={development_metrics['delta_mae']:.4f} "
                f"critical_recall={critical:.4f} "
                f"selection_composite={development_key[1]:.4f}"
            )
        checkpoint = {
            "flip_sampling": pair_sampler.sampling,
            "schema_version": "write-lifecycle-checkpoint-v5",
            "config": model.checkpoint_config(),
            "model_state": model.state_dict(),
            "epoch": epoch,
            "train_loss": summary["loss"]["loss"],
            "train_metrics": train_metrics,
            "development_metrics": development_metrics,
            "development_selection_composite": (
                development_key[1] if development_key is not None else None
            ),
            "factor_names": bundle["factor_names"],
            "operation_ids": bundle["operation_ids"],
            "relation_state_ids": bundle["relation_state_ids"],
            "structural_feature_names": bundle.get("structural_feature_names", []),
            "source_schema_version": bundle.get("source_schema_version"),
            "embedding_provider": bundle["embedding_provider"],
            "embedding_model": bundle["embedding_model"],
            "training_sample_ids": sorted({
                record["sample_id"] for record in bundle["records"]
            }),
            "weight_config": bundle["weight_config"],
            "loss_weights": {
                "sign": args.sign_weight,
                "delta": args.delta_weight,
                "factors": args.factor_weight,
                "relation": args.relation_weight,
                "pair": args.pair_weight,
                "pair_direction": args.pair_direction_weight,
                "pair_flip": args.pair_flip_weight,
                "flip_loss": args.flip_loss,
                "pair_margin": args.pair_margin,
                "sign_margin": args.sign_margin,
                "uncertainty_band": args.uncertainty_band,
                "regression_beta": args.regression_beta,
                "factor_regression_beta": args.factor_regression_beta,
                "factor_emphasis": {
                    "marginal_gain": 2.0,
                    "non_redundancy": 2.0,
                    "cost_efficiency": 2.0,
                },
                "critical_delta": 0.30,
                "critical_max_weight": args.critical_max_weight,
                "counterfactual_pointwise_weight": (
                    args.counterfactual_pointwise_weight
                ),
                "relation_class_weights": relation_class_weights.cpu().tolist(),
                "pair_change_scale": 0.30,
                "pair_change_min_weight": 0.25,
                "pair_change_max_weight": 3.0,
            },
            "optimization": {
                "lr": args.lr,
                "lr_schedule": args.lr_schedule,
                "warmup_ratio": args.warmup_ratio,
                "min_lr_ratio": args.min_lr_ratio,
            },
            "decision_rule": "KEEP iff delta_utility > 0",
            "operation_routing": "parameter-free structured routing; shared parameters",
            "state_encoding": bundle.get("state_encoding"),
            "field_role_ids": bundle.get("field_role_ids"),
        }
        torch.save(checkpoint, last_path)
        if epoch == 12 and args.comparison != "none":
            torch.save(checkpoint, output.with_suffix(".epoch12.pt"))
        delta_selection_metrics = development_metrics or train_metrics
        if delta_selection_metrics["delta_mae"] < best_delta:
            best_delta = delta_selection_metrics["delta_mae"]
            torch.save(checkpoint, delta_path)
        if development_metrics is not None:
            if best_development_key is None or development_key > best_development_key:
                best_development_key = development_key
                torch.save(checkpoint, development_path)
        if args.save_predictions:
            predictions_path = output.with_suffix(output.suffix + ".predictions.jsonl")
            with predictions_path.open("w", encoding="utf-8") as target:
                for row in prediction_rows:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")

    best_development = (
        torch.load(development_path, map_location="cpu", weights_only=False)
        if development_loader is not None else None
    )
    best_development_metrics = (
        best_development.get("development_metrics")
        if best_development is not None else None
    )
    development_gate_pass = (
        bool(development_selection_key(best_development_metrics)[0])
        if best_development_metrics is not None else None
    )
    selected_checkpoint = best_development or torch.load(
        last_path, map_location="cpu", weights_only=False
    )
    selected_path = development_path if best_development is not None else last_path
    metrics_path = output.with_suffix(output.suffix + ".metrics.json")
    metrics_path.write_text(json.dumps({
        "flip_sampling": pair_sampler.sampling,
        "flip_loss": args.flip_loss,
        "checkpoint": str(selected_path),
        "selected_epoch": selected_checkpoint["epoch"],
        "train_loss": selected_checkpoint["train_loss"],
        "train_metrics": selected_checkpoint["train_metrics"],
        "development_metrics": selected_checkpoint.get("development_metrics"),
        "best_delta_checkpoint": str(delta_path),
        "best_development_checkpoint": (
            str(development_path) if best_development is not None else None
        ),
        "best_development_epoch": (
            best_development.get("epoch") if best_development is not None else None
        ),
        "best_development_metrics": best_development_metrics,
        "best_development_selection_composite": (
            best_development.get("development_selection_composite")
            if best_development is not None else None
        ),
        "development_gate_pass": development_gate_pass,
        "no_validation_or_test_by_request": development_loader is None,
        "development_is_evaluation_only": development_loader is not None,
        "history": str(history_path),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"selected_checkpoint: {selected_path}")
    print(f"best_delta_checkpoint: {delta_path}")
    print(f"last_checkpoint: {last_path}")
    if development_loader is not None:
        print(f"best_development_checkpoint: {development_path}")
        print(
            "development_gate_pass="
            f"{str(development_gate_pass).lower()} "
            f"epoch={best_development.get('epoch')}"
        )
    print(f"history: {history_path}")
    print(f"metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
