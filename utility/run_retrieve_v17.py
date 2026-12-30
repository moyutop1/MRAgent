"""Run matched RETRIEVE head experiments and pack their internal diagnostics."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from utility.retrieve_v17 import HEADS, run_name

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/utility/retrieve_v1_7"
SLICES = [f"{state}_RETRIEVE_{op}" for state in ("initial", "history")
          for op in ("EXPAND", "CONTENT")]
FILES = ("run.json", "train.log", "history.jsonl", "validation_metrics.json",
         "validation_predictions.jsonl", "epoch_predictions.jsonl")


def passed(m):
    return ((m["critical_recall"] or 0) >= .95 and (m["positive_retention"] or 0) >= .95
            and m["regret_3_to_1"] < m["admit_all_regret"])


def package(root, seed, epochs):
    rows = []
    reference = None
    for arm, mode in HEADS.items():
        folder = root / arm
        run = json.loads((folder / "run.json").read_text(encoding="utf8"))
        selected = json.loads((folder / "validation_metrics.json").read_text(encoding="utf8"))
        history = [json.loads(line) for line in
                   (folder / "history.jsonl").read_text(encoding="utf8").splitlines()]
        if (run["v17"]["utility_inputs"] != mode or run["options"]["seed"] != seed
                or run["options"]["epochs"] != epochs or selected["v17"] != arm
                or [h["epoch"] for h in history] != list(range(1, epochs + 1))
                or min(history, key=lambda h: h["selection"]["key"])["epoch"] != selected["epoch"]):
            raise ValueError(f"Incomplete or mismatched experiment: {folder}")
        signature = (run["data_sha256"], run["v17"]["history_sha256"], run["snapshot"],
                     run["v17"].get("supplement_sha256"), run["v17"].get("history_expand_group_weights"),
                     run["review"], [h["training_mix"] for h in history])
        if reference is not None and signature != reference:
            raise ValueError("Data, snapshot or training mix differs across arms")
        reference = signature
        for h in history:
            stats = h["internal_validation"]
            n_pass = sum(passed(stats[s]) for s in SLICES)
            if (n_pass == 4) != h["slice_checks_pass"]:
                raise ValueError("Inconsistent four-slice verdict")
            for s in ["overall", "history", *SLICES]:
                m = stats[s]
                rows.append(dict(
                    arm=arm, epoch=h["epoch"], selected=h["epoch"] == selected["epoch"],
                    passed_slices=n_pass, scope=s, scope_pass=passed(m),
                    **{k: m[k] for k in ("n", "positives", "false_skip",
                       "false_admit", "critical_count", "critical_missed", "critical_recall",
                       "positive_retention", "regret_3_to_1", "admit_all_regret", "mae",
                       "rank_accuracy", "relation_accuracy", "relation_sign_disagreements")},
                    admitted=m["selected"], critical_mae=m["critical"]["mae"],
                    nonpositive_mae=m["nonpositive"]["mae"]))
        print(arm, "epoch", selected["epoch"], "four slices passed:", selected["slice_checks_pass"])
    summary = root / "epoch_comparison.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    archive = root.with_suffix(".results.zip")
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(summary, summary.name)
        for arm in HEADS:
            for filename in FILES:
                z.write(root / arm / filename, f"{arm}/{filename}")
    tmp.replace(archive)
    print("Download", archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output-root", type=Path)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--equal-expand", action="store_true", help="Use the original pool at 1:1")
    schedule.add_argument("--positive-expand", action="store_true", help="Add reviewed EXPAND groups at 1:1")
    args = parser.parse_args()
    default_root = OUT.with_name(run_name(args.equal_expand, args.positive_expand))
    root = (args.output_root or default_root).resolve() / f"conv-47_seed{args.seed}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-u", "-m", "utility.train_retrieve_v1", "--arm", "rewrite",
           "--seed", str(args.seed), "--epochs", str(args.epochs), "--holdout", "conv-47"]
    if args.equal_expand:
        cmd.append("--equal-expand")
    if args.positive_expand:
        cmd.append("--positive-expand")
    if args.check_only:
        # The data and train/holdout partition are identical for all three arms.
        subprocess.run(cmd + ["--v17", "A", "--check-only"], cwd=ROOT, env=env, check=True)
        return
    if root.exists() or root.with_suffix(".results.zip").exists():
        parser.error(f"Run exists: {root}. Choose a fresh --output-root.")
    for arm in HEADS:
        folder = root / arm
        print(f"Starting v1.7 {arm}: {HEADS[arm]}", flush=True)
        # The trainer owns the empty run directory. Keep its log outside until done.
        root.mkdir(parents=True, exist_ok=True)
        log = root / f"{arm}.log"
        with log.open("x", encoding="utf8") as f, subprocess.Popen(
                cmd + ["--v17", arm, "--output", str(folder)], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            if proc.wait():
                raise SystemExit(f"{arm} failed. See {log}")
        log.replace(folder / "train.log")
    package(root, args.seed, args.epochs)


if __name__ == "__main__":
    main()
