"""Evaluate one or more WRITE lifecycle checkpoints on held-out conversations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.export_write_lifecycle_predictions import validate_compatibility
from utility.train_write_lifecycle import evaluate
from utility.write_lifecycle_model import LifecycleUtilityModel
from utility.write_lifecycle_training import IndexedLifecycleDataset, collate_lifecycle


def validate_evaluation_scope(
    bundle: dict,
    declared_training_samples: set[str],
    expected_test_samples: set[str],
) -> set[str]:
    records = bundle.get("records") or []
    if not records:
        raise ValueError("evaluation bundle contains no records")
    splits = {record.get("split") for record in records}
    if splits != {"test"}:
        raise ValueError(
            f"cross-conversation evaluation requires only split=test; found {splits}"
        )
    actual_test_samples = {record.get("sample_id") for record in records}
    if actual_test_samples != expected_test_samples:
        raise ValueError(
            f"evaluation samples {sorted(actual_test_samples)} do not match "
            f"expected {sorted(expected_test_samples)}"
        )
    overlap = declared_training_samples & actual_test_samples
    if overlap:
        raise ValueError(
            f"training/test conversation leakage detected: {sorted(overlap)}"
        )
    return actual_test_samples


def safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name)


def enriched_prediction_rows(rows: list[dict], bundle: dict):
    metadata = {record["case_id"]: record for record in bundle["records"]}
    for row in rows:
        record = metadata[row["case_id"]]
        yield {
            **row,
            "operation_name": record["operation_name"],
            "structural_features": record.get("structural_features", []),
            "neighbor_count": len(record.get("neighbor_indices") or []),
            "split": record["split"],
            "sample_weight": record["sample_weight"],
            "raw_sample_weight": record["raw_sample_weight"],
            "correct": row["label"] == row["prediction"],
            "delta_error": row["delta_prediction"] - row["delta_target"],
            "decision_regret": (
                abs(row["delta_target"])
                if row["label"] != row["prediction"] else 0.0
            ),
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate lifecycle WRITE checkpoints on a strict held-out "
            "conversation bundle."
        )
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--training-samples", nargs="+", required=True)
    parser.add_argument("--expected-test-samples", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    declared_training_samples = set(args.training_samples)
    expected_test_samples = set(args.expected_test_samples)
    if not declared_training_samples or not expected_test_samples:
        raise ValueError("training and expected test samples must be non-empty")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(args.data, map_location="cpu", weights_only=False)
    actual_test_samples = validate_evaluation_scope(
        bundle, declared_training_samples, expected_test_samples
    )
    dataset = IndexedLifecycleDataset(bundle)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for checkpoint_value in args.checkpoints:
        checkpoint_path = Path(checkpoint_value)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        validate_compatibility(bundle, checkpoint)
        recorded_training_samples = set(checkpoint.get("training_sample_ids") or [])
        if recorded_training_samples and recorded_training_samples != declared_training_samples:
            raise ValueError(
                f"{checkpoint_path} records training samples "
                f"{sorted(recorded_training_samples)}, but command declares "
                f"{sorted(declared_training_samples)}"
            )
        if recorded_training_samples & actual_test_samples:
            raise ValueError(
                f"{checkpoint_path} contains held-out training leakage: "
                f"{sorted(recorded_training_samples & actual_test_samples)}"
            )

        model = LifecycleUtilityModel(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
        metrics, rows = evaluate(model, loader, device, bundle["factor_names"])
        name = safe_name(checkpoint_path)
        predictions_path = output_dir / f"{name}.heldout_predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as target:
            for row in enriched_prediction_rows(rows, bundle):
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics_path = output_dir / f"{name}.heldout_metrics.json"
        payload = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_training_samples": (
                sorted(recorded_training_samples)
                if recorded_training_samples else sorted(declared_training_samples)
            ),
            "training_sample_provenance": (
                "checkpoint_metadata" if recorded_training_samples
                else "explicit_command_declaration_for_legacy_checkpoint"
            ),
            "test_samples": sorted(actual_test_samples),
            "data": str(args.data),
            "predictions": str(predictions_path),
            "records": len(rows),
            "metrics": metrics,
        }
        metrics_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summaries.append({
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "metrics_path": str(metrics_path),
            "write_assessment": metrics["write_assessment"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "negative_recall": metrics["negative_recall"],
            "delta_mae": metrics["delta_mae"],
            "factor_mae": metrics["factor_mae"],
            "decision_regret": metrics["decision_regret"],
            "normalized_decision_regret": metrics["normalized_decision_regret"],
        })
        print(
            f"checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
            f"accuracy={metrics['accuracy']:.4f} "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
            f"delta_mae={metrics['delta_mae']:.4f} "
            f"decision_regret={metrics['decision_regret']:.4f} "
            f"review_status={metrics['write_assessment']['review_status']}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    comparison_path = output_dir / "heldout_checkpoint_comparison.json"
    comparison_path.write_text(json.dumps({
        "data": str(args.data),
        "training_samples": sorted(declared_training_samples),
        "test_samples": sorted(actual_test_samples),
        "selection_warning": (
            "Ranking checkpoints on this conversation makes it a development "
            "set; do not report it as an untouched final test set."
        ),
        "checkpoints": summaries,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"comparison: {comparison_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
