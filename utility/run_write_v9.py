"""Run the reviewed-speaker WRITE experiment on AutoDL. Never score test here."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/utility/write_lifecycle"
GROUPS = DATA / "locomo_mixed_groups_v9.jsonl.gz"
SHA256 = "ec8dd113041ac1d1bf49d76840c5a9b76d0ff01453b4447465b206b093163185"
JUDGED = DATA / "locomo_mixed_judged_v9_deepseek.jsonl"
FINAL = DATA / "locomo_mixed_final_v9.jsonl"
BGE = Path("/root/autodl-tmp/huggingface-cache/hub/models--BAAI--bge-small-en-v1.5")
BUNDLES = {s: DATA / f"locomo_mixed_{s}_v9_fieldwise_bge_small.pt"
           for s in ("train", "validation", "test")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("all", "judge", "encode", "train"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--variants", nargs="+", choices=("control", "endpoint", "full"),
                        default=["full"])
    parser.add_argument("--dry-run", action="store_true", help="Check release and print commands")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if hashlib.sha256(GROUPS.read_bytes()).hexdigest() != SHA256:
        parser.error("v9 prepared release checksum mismatch, check the Git checkout")

    def run(module, *params):
        cmd = [sys.executable, "-u", "-m", "utility." + module, *map(str, params)]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)

    if args.stage in ("all", "encode") and not args.dry_run:
        revision = (BGE / "refs/main").read_text().strip()
        snapshot = BGE / "snapshots" / revision
        if not revision or not (snapshot / "config.json").is_file():
            parser.error(f"Missing local BGE-small snapshot at {snapshot}")
        os.environ.update(EMBEDDING_PROVIDER="local", LOCAL_EMBEDDING_MODEL=str(snapshot),
                          LOCAL_EMBEDDING_DEVICE="cuda", LOCAL_EMBEDDING_BATCH_SIZE="128")
        print("BGE snapshot", snapshot, flush=True)
    if args.stage in ("all", "judge"):
        previous = DATA / "locomo_mixed_judged_v6_deepseek.jsonl"
        seed_from = ["--seed-from", previous] if previous.is_file() and not JUDGED.exists() else []
        run("rejudge_write_lifecycle_pairs", "--input", GROUPS, "--output", JUDGED,
            "--provider", "deepseek", "--model", "deepseek-chat",
            "--workers", args.workers, "--continue-on-error", *seed_from)
    if args.stage in ("all", "encode"):
        run("build_write_lifecycle_data", "finalize", "--input", JUDGED,
            "--prepared-input", GROUPS, "--output", FINAL,
            "--split-manifest", "utility/locomo_write_lifecycle_split_v6.json",
            "--balance-mode", "operation-label")
        for split, dest in BUNDLES.items():
            run("encode_write_lifecycle_data", "--input", FINAL, "--split", split,
                "--output", dest, "--batch-size", 128,
                "--cache", DATA / "locomo_mixed_v9_fieldwise_bge_small.embeddings.pt")
    if args.stage in ("all", "train"):
        for variant in args.variants:
            for seed in args.seeds:
                folder = ROOT / "result/utility/write_v9" / f"B_{variant}_seed{seed}"
                run("train_write_lifecycle", "--data", BUNDLES["train"],
                    "--development-data", BUNDLES["validation"], "--output", folder / "model.pt",
                    "--comparison", "field", "--epochs", 16, "--batch-size", 64,
                    "--hidden-dim", 384, "--heads", 6, "--device", "cuda", "--seed", seed,
                    "--flip-loss", "difference" if variant == "control" else "endpoint",
                    *(["--flip-ratio", 20] if variant == "full" else []))
                run("export_write_lifecycle_predictions", "--data", BUNDLES["validation"],
                    "--checkpoint", folder / "model.best_development.pt",
                    "--output", folder / "validation_predictions.jsonl",
                    "--metrics-output", folder / "validation_metrics.json", "--device", "cuda")


if __name__ == "__main__":
    main()
