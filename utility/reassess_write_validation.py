"""Apply the current WRITE policy to an existing v9 validation run without retraining."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from utility.write_lifecycle_data import FACTOR_NAMES
from utility.write_lifecycle_policy import POLICY, development_selection_key, write_assessment
from utility.write_lifecycle_training import summarize_predictions


def replay(history, rows, exported_epoch):
    if not rows or any(r.get("split") != "validation" for r in rows):
        raise ValueError("only validation predictions can be replayed")
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate validation case IDs")
    exported = summarize_predictions(rows, FACTOR_NAMES)
    reference = exported["natural"]
    entries = []
    epochs = set()
    for record in history:
        epoch = record["epoch"]
        if epoch in epochs:
            raise ValueError("duplicate history epoch")
        epochs.add(epoch)
        metrics = record["development_metrics"]
        natural = metrics["natural"]
        if (metrics["counts"] != exported["counts"]
                or metrics["by_sample"].keys() != exported["by_sample"].keys()
                or natural["count"] != reference["count"]
                or not math.isclose(natural["always_keep_regret"], reference["always_keep_regret"])):
            raise ValueError(f"validation population mismatch at epoch {epoch}")
        # Old histories stored mean missed mass. Its denominator and the
        # total positive target mass are fixed across validation epochs.
        total = reference["positive_utility_total"]
        natural["positive_utility_retention"] = (
            1 - natural["false_drop_regret"] * natural["count"] / total if total else None
        )
        for sample, stats in metrics["by_sample"].items():
            group = stats["natural"]
            ops = group["by_operation"]
            fixed = exported["by_sample"][sample]["natural"]["by_operation"]
            if ops.keys() != fixed.keys() or any(
                ops[k][field] != fixed[k][field]
                for k in ops for field in ("count", "critical_count", "always_keep_regret")
            ):
                raise ValueError(f"inconsistent validation targets for {sample} at epoch {epoch}")
            count = sum(v["critical_count"] for v in ops.values())
            kept = sum(round(v["critical_count"] * (v["critical_recall"] or 0))
                       for v in ops.values())
            group["critical_recall"] = kept / count if count else None
        assessment = write_assessment(metrics)
        key = development_selection_key(metrics)
        if epoch == exported_epoch:
            for name in ("balanced_accuracy", "delta_mae", "decision_regret"):
                if not math.isclose(metrics[name], exported[name], abs_tol=1e-6):
                    raise ValueError(f"exported {name} differs from epoch {epoch}")
        entries.append((key, {
            "epoch": epoch, "development_gate_pass": assessment["numeric_pass"],
            "p0": assessment["p0"], "blockers": assessment["blockers"],
        }))
    if exported_epoch not in epochs:
        raise ValueError("exported epoch absent from history")
    winner = max(entries, key=lambda entry: (entry[0], -entry[1]["epoch"]))[1]
    return {
        "policy": POLICY, "selected_epoch": winner["epoch"],
        "development_gate_pass": winner["development_gate_pass"],
        "epochs": [item for _, item in entries],
        "exported_epoch": exported_epoch, "exported_metrics": exported,
        "selected_matches_export": winner["epoch"] == exported_epoch,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    folder = parser.parse_args().run_dir
    metadata = json.loads((folder / "validation_metrics.json").read_text(encoding="utf-8"))
    with (folder / "model.pt.history.jsonl").open(encoding="utf-8") as history, \
            (folder / "validation_predictions.jsonl").open(encoding="utf-8") as predictions:
        report = replay(map(json.loads, history), list(map(json.loads, predictions)),
                        metadata["checkpoint_epoch"])
    output = folder / "write_retention_v1.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("selected_epoch", report["selected_epoch"], "development_gate_pass",
          report["development_gate_pass"], "exported_epoch", report["exported_epoch"])
    print("Detailed metrics cover only the exported epoch. Manual review required.", output)


if __name__ == "__main__":
    main()
