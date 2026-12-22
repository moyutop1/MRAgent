"""Train and export v8 B/C comparisons without touching the original checkout."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def profile(rows):
    natural = [r for r in rows if r["pair_role"] == "natural" and r["operation"] == 1]
    pos = np.array([r["label"] for r in natural], dtype=bool)
    score = np.array([r["delta_prediction"] for r in natural])
    neg_scores = np.sort(score[~pos])
    if not pos.any() or not len(neg_scores):
        raise ValueError("expected both classes of natural WRITE_CONTENT")
    ranks = sum(np.searchsorted(neg_scores, score[pos], side=s) for s in ("left", "right"))
    critical = [r["prediction"] for r in rows if r["delta_target"] >= .30]
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    flips = [all(r["prediction"] == r["label"] for r in pair.values())
             for pair in pairs.values() if len({r["label"] for r in pair.values()}) == 2]
    return {
        "natural_content_ba": float(((score[pos] > 0).mean() + (neg_scores <= 0).mean()) / 2),
        "natural_content_auc": float(ranks.mean() / (2 * len(neg_scores))),
        "natural_content_specificity": float((neg_scores <= 0).mean()),
        "critical_recall": sum(critical) / len(critical) if critical else None,
        "correct_flip_pairs": sum(flips) / len(flips) if flips else None,
        "regret": sum(abs(r["delta_target"]) for r in rows if not r["correct"]) / len(rows),
        "delta_mae": sum(abs(r["delta_prediction"] - r["delta_target"]) for r in rows) / len(rows),
        "relation_accuracy": sum(r["relation_state_target"] == r["relation_state_prediction"]
                                 for r in rows) / len(rows),
        "relation_confusion": dict(Counter(
            f"{r['relation_state_target']}->{r['relation_state_prediction']}" for r in rows
        )),
    }


def run(module, *args):
    command = [sys.executable, "-u", "-m", "utility." + module, *map(str, args)]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Original v8 repo")
    parser.add_argument("--arms", nargs="+", choices=["B", "C"], default=["B", "C"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--token-batch-size", type=int, default=64)
    args = parser.parse_args()
    root = args.root.resolve()
    base = root / "data/utility/write_lifecycle"
    output = root / "result/utility/write_bc_v8"
    output.mkdir(parents=True, exist_ok=True)
    data = {s: base / f"locomo_mixed_{s}_v8_fieldwise_bge_small.pt"
            for s in ("train", "validation")}
    for path in data.values():
        if not path.is_file():
            parser.error(f"missing v8 input: {path}")
    expected = None

    def report(path):
        nonlocal expected
        with path.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        labels = {r["case_id"]: (r["delta_target"], r["relation_state_target"]) for r in rows}
        if len(labels) != len(rows) or (expected is not None and expected != labels):
            raise ValueError("validation case IDs or targets differ between experiments")
        expected = labels
        summary = {"overall": profile(rows)}
        for sample in sorted({r["sample_id"] for r in rows}):
            summary[sample] = profile([r for r in rows if r["sample_id"] == sample])
        print(path, {k: v for k, v in summary["overall"].items() if k != "relation_confusion"})
        return summary

    baseline = output.parent / "write_lifecycle_diagnosis_v8/validation_predictions.jsonl"
    if baseline.is_file():
        (output / "A_reference.json").write_text(json.dumps(report(baseline), indent=2))
    for arm in args.arms:
        inputs = dict(data)
        if arm == "C":
            for split, path in data.items():
                dest = output / f"token_{split}.pt"
                # Avoid reusing stale features when a v8 bundle has changed.
                if not dest.exists() or dest.stat().st_mtime_ns <= path.stat().st_mtime_ns:
                    run("write_token_alignment", "--data", path, "--output", dest,
                        "--batch-size", args.token_batch_size, "--device", args.device)
                inputs[split] = dest
        for seed in args.seeds:
            folder = output / f"{arm}_seed{seed}"
            folder.mkdir(exist_ok=True)
            summary = folder / "summary.json"
            if summary.exists():
                report(folder / "best_development_predictions.jsonl")
                print(f"Already complete: {summary}")
                continue
            run("train_write_lifecycle", "--data", inputs["train"],
                "--development-data", inputs["validation"], "--output", folder / "model.pt",
                "--comparison", {"B": "field", "C": "token"}[arm],
                "--epochs", 16, "--batch-size", 64, "--hidden-dim", 384, "--heads", 6,
                "--seed", seed, "--device", args.device)
            results = {}
            for tag in ("best_development", "epoch12"):
                pred = folder / f"{tag}_predictions.jsonl"
                metrics = folder / f"{tag}_metrics.json"
                run("export_write_lifecycle_predictions", "--data", inputs["validation"],
                    "--checkpoint", folder / f"model.{tag}.pt", "--output", pred,
                    "--metrics-output", metrics, "--device", args.device)
                results[tag] = report(pred)
                metadata = json.loads(metrics.read_text(encoding="utf-8"))
                results[tag]["epoch"] = metadata["checkpoint_epoch"]
                results[tag]["ba"] = metadata["metrics"]["balanced_accuracy"]
            summary.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
