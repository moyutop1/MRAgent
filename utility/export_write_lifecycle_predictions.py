"""Export per-record lifecycle predictions from an existing checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.train_write_lifecycle import evaluate
from utility.write_lifecycle_model import LifecycleUtilityModel
from utility.write_lifecycle_training import IndexedLifecycleDataset, collate_lifecycle


def validate_compatibility(bundle: dict, checkpoint: dict) -> None:
    if checkpoint.get("schema_version") != "write-lifecycle-checkpoint-v5":
        raise ValueError(
            f"unsupported checkpoint schema {checkpoint.get('schema_version')!r}; "
            "v8 relation-aware evaluation requires checkpoint v5 retraining"
        )
    config = checkpoint.get("config") or {}
    if (config.get("comparison") == "token") != ("token_alignment" in bundle):
        raise ValueError("checkpoint and bundle token alignment mismatch")
    if int(config.get("input_dim", -1)) != int(bundle["input_dim"]):
        raise ValueError(
            f"checkpoint input_dim={config.get('input_dim')} but "
            f"data input_dim={bundle['input_dim']}"
        )
    if list(checkpoint.get("factor_names") or []) != list(bundle["factor_names"]):
        raise ValueError("checkpoint and data use different factor names/order")
    if dict(checkpoint.get("operation_ids") or {}) != dict(bundle["operation_ids"]):
        raise ValueError("checkpoint and data use different operation ids")
    if dict(checkpoint.get("relation_state_ids") or {}) != dict(
        bundle.get("relation_state_ids") or {}
    ):
        raise ValueError("checkpoint and data use different relation-state ids")
    checkpoint_structural = checkpoint.get("structural_feature_names")
    if checkpoint_structural is not None and list(checkpoint_structural) != list(
        bundle.get("structural_feature_names") or []
    ):
        raise ValueError("checkpoint and data use different structural features")
    if checkpoint.get("state_encoding") != bundle.get("state_encoding"):
        raise ValueError("checkpoint and data use different state encodings")
    if dict(checkpoint.get("field_role_ids") or {}) != dict(
        bundle.get("field_role_ids") or {}
    ):
        raise ValueError("checkpoint and data use different field-role ids")
    for field in ("embedding_provider", "embedding_model"):
        if checkpoint.get(field) != bundle.get(field):
            raise ValueError(
                f"checkpoint {field}={checkpoint.get(field)!r} but "
                f"data {field}={bundle.get(field)!r}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export lifecycle predictions without retraining."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics-output")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(args.data, map_location="cpu", weights_only=False)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    validate_compatibility(bundle, checkpoint)
    dataset = IndexedLifecycleDataset(bundle)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_lifecycle,
    )
    model = LifecycleUtilityModel(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    metrics, rows = evaluate(
        model, loader, device, bundle["factor_names"]
    )
    metadata = {record["case_id"]: record for record in bundle["records"]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for row in rows:
            record = metadata[row["case_id"]]
            enriched = {
                **row,
                "operation_name": record["operation_name"],
                "group_id": record["group_id"],
                "sample_id": record["sample_id"],
                "state_variant": record["state_variant"],
                "pair_id": record.get("pair_id"),
                "pair_role": record.get("pair_role"),
                "structural_features": record.get("structural_features", []),
                "neighbor_count": len(record.get("neighbor_indices") or []),
                "split": record["split"],
                "sample_weight": record["sample_weight"],
                "raw_sample_weight": record["raw_sample_weight"],
                "correct": row["label"] == row["prediction"],
                "delta_error": row["delta_prediction"] - row["delta_target"],
            }
            target.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    metrics_output = (
        Path(args.metrics_output)
        if args.metrics_output
        else output.with_suffix(output.suffix + ".metrics.json")
    )
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "data": str(args.data),
        "predictions": str(output),
        "records": len(rows),
        "metrics": metrics,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"device={device} checkpoint_epoch={checkpoint.get('epoch')} "
        f"records={len(rows)} accuracy={metrics['accuracy']:.4f} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
        f"delta_mae={metrics['delta_mae']:.4f} "
        f"factor_mae={metrics['factor_mae']:.4f} "
        f"review_status={metrics['write_assessment']['review_status']}"
    )
    print(f"predictions: {output}")
    print(f"metrics: {metrics_output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
