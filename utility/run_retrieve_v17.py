"""Run matched RETRIEVE head or EXPAND miss-cost experiments and pack their diagnostics."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from utility.retrieve_v17 import HEADS, REFERENCE_SHA, SUPPLEMENT_SHA, run_name
from utility import retrieve_v110 as v110

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/utility/retrieve_v1_7"
SLICES = [f"{state}_RETRIEVE_{op}" for state in ("initial", "history")
          for op in ("EXPAND", "CONTENT")]
FILES = ("run.json", "train.log", "history.jsonl", "validation_metrics.json",
         "validation_predictions.jsonl", "epoch_predictions.jsonl")


def passed(m):
    return ((m["critical_recall"] or 0) >= .95 and (m["positive_retention"] or 0) >= .95
            and m["regret_3_to_1"] < m["admit_all_regret"])


def experiments(miss_ablation):
    if miss_ablation:
        return {"A": ("A", 1), "B": ("A", 2), "C": ("A", 3)}
    return {arm: (arm, 1) for arm in HEADS}


def unified_experiments(write_control, content_pairs=False):
    if content_pairs:
        return {"R1": ("A", 1), "P1": ("A", 1)}
    plan = {"R1": ("A", 1), "R2": ("A", 2)}
    if write_control:
        plan["W2"] = ("A", 2)
    return plan


def package(root, seed, epochs, *, miss_ablation=False, reference_replay=False, transfer=False,
            unified=False, write_control=False, content_pairs=False):
    rows = []
    reference = None
    plan = {"B": ("A", 1)} if transfer else experiments(miss_ablation)
    if unified:
        plan = unified_experiments(write_control, content_pairs)
    retrieve_sha = None
    for arm, (head, ratio) in plan.items():
        folder = root / arm
        run = json.loads((folder / "run.json").read_text(encoding="utf8"))
        selected = json.loads((folder / "validation_metrics.json").read_text(encoding="utf8"))
        history = [json.loads(line) for line in
                   (folder / "history.jsonl").read_text(encoding="utf8").splitlines()]
        if transfer:
            init = run["v18"]
            if (init["arm"] != "B" or init["mode"] != "full" or init["write_epoch"] != 6
                    or not reference_replay or run["v17"]["miss_ratio"] != 1
                    or any(h["v18"] != init for h in [selected, *history])
                    or any(h["training_mix"]["fit_rows"] != 4551 for h in history)):
                raise ValueError("Inconsistent B run")
        if unified:
            init = run["v19"]
            if (init["arm"] != arm or init["mode"] != "full" or init["miss_scope"] != "both"
                    or init["miss_ratio"] != ratio or run["v17"]["miss_ratio"] != ratio
                    or not reference_replay or init["subquery_rows"] != 87
                    or any(h["v19"] != init or h["miss_ratio"] != ratio for h in [selected, *history])
                    or any(h["training_mix"]["fit_rows"] != 4551 for h in history)):
                raise ValueError(f"Inconsistent v1.9 run: {arm}")
            if arm == "P1":
                if (init.get("content_pairs") != v110.config()
                        or any(h["content_pairs"]["states"] != v110.config()["states"]
                               or h["content_pairs"]["counts"] != v110.COUNTS for h in history)):
                    raise ValueError("Incomplete P1 supervision")
            elif "content_pairs" in init or any("content_pairs" in h for h in history):
                raise ValueError("Unexpected paired supervision on control")
            if arm != "W2":
                if retrieve_sha is not None and init["retrieve_sha256"] != retrieve_sha:
                    raise ValueError("RETRIEVE weights differ across arms")
                retrieve_sha = init["retrieve_sha256"]
            elif init["write_epoch"] != 6:
                raise ValueError("Unexpected WRITE control")
        if reference_replay:
            if (run.get("reference_replay", {}).get("inputs_sha256") != REFERENCE_SHA
                    or not selected.get("reference_replay", {}).get("diagnostic_only")
                    or any("reference_validation" not in h for h in history)):
                raise ValueError(f"Missing reference diagnostics: {folder}")
            expected = sum(h["internal_validation"]["overall"]["n"] for h in history)
            for name in ("epoch_predictions.jsonl", "reference_epoch_predictions.jsonl"):
                with (folder / name).open(encoding="utf8") as f:
                    if sum(1 for _ in f) != expected:
                        raise ValueError(f"Incomplete predictions: {folder / name}")
        if (run["v17"]["utility_inputs"] != HEADS[head] or run["options"]["seed"] != seed
                or run["options"]["epochs"] != epochs or selected["v17"] != head
                or [h["epoch"] for h in history] != list(range(1, epochs + 1))
                or min(history, key=lambda h: h["selection"]["key"])["epoch"] != selected["epoch"]):
            raise ValueError(f"Incomplete or mismatched experiment: {folder}")
        if miss_ablation and (run["v17"].get("supplement_sha256") != SUPPLEMENT_SHA
                or run["v17"].get("miss_ratio") != ratio
                or any(h.get("miss_ratio") != ratio or h.get("v17") != head
                       or h.get("supplement_sha256") != SUPPLEMENT_SHA for h in [selected, *history])):
            raise ValueError(f"Wrong EXPAND miss ablation: {folder}")
        signature = (run["data_sha256"], run["v17"]["history_sha256"], run["snapshot"],
                     run["v17"].get("supplement_sha256"), run["v17"].get("history_expand_group_weights"),
                     run["v17"].get("content_sha256"), run["v17"].get("history_content_group_weights"),
                     run.get("reference_replay"), run.get("v19", {}).get("subquery_sha256"),
                     run["review"], [h["training_mix"] for h in history])
        if reference is not None and signature != reference:
            raise ValueError("Data, snapshot or training mix differs across arms")
        reference = signature
        for h in history:
            primary = h["internal_validation"]
            if all(passed(primary[s]) for s in SLICES) != h["slice_checks_pass"]:
                raise ValueError("Inconsistent four-slice verdict")
            views = {"original": primary}
            if reference_replay:
                views["revised"] = h["reference_validation"]
            for view, s in ((v, k) for v in views for k in ["overall", "history", *SLICES]):
                stats = views[view]
                n_pass = sum(passed(stats[k]) for k in SLICES)
                m = stats[s]
                rows.append(dict(
                    arm=arm, head=head, miss_ratio=ratio, epoch=h["epoch"], selected=h["epoch"] == selected["epoch"],
                    **(dict(miss_scope="both", false_drop_rate=m["false_skip"] / m["positives"]
                            if m["positives"] else None) if unified else {}),
                    **({"view": view} if reference_replay else {}),
                    passed_slices=n_pass, scope=s, scope_pass=passed(m),
                    **{k: m[k] for k in ("n", "positives", "false_skip",
                       "false_admit", "critical_count", "critical_missed", "critical_recall",
                       "positive_retention", "regret_3_to_1", "admit_all_regret", "mae",
                       "rank_accuracy", "relation_accuracy", "relation_sign_disagreements")},
                    admitted=m["selected"], critical_mae=m["critical"]["mae"],
                    nonpositive_mae=m["nonpositive"]["mae"]))
        label = f"{arm} (head {head}, miss {ratio}:1)" if miss_ablation or unified else arm
        print(label, "epoch", selected["epoch"], "four slices passed:", selected["slice_checks_pass"])
    summary = root / "epoch_comparison.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    archive = root.with_suffix(".results.zip")
    tmp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(summary, summary.name)
        for arm in plan:
            for filename in FILES + (("reference_epoch_predictions.jsonl",) if reference_replay else ()):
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
    schedule.add_argument("--v18-b", action="store_true", help="WRITE v9 to RETRIEVE full fine-tuning only")
    schedule.add_argument("--v19", action="store_true", help="Warm-start v1.7, compare 1x/2x on both operations")
    schedule.add_argument("--v110", action="store_true", help="Matched R1 control vs P1 with CONTENT pairs")
    parser.add_argument("--retrieve-checkpoint", type=Path, help="v1.7 latent_factors model.best_internal.pt")
    parser.add_argument("--write-control", action="store_true", help="Also run WRITE v9 with 2x on both operations")
    parser.add_argument("--write-checkpoint", type=Path)
    schedule.add_argument("--equal-expand", action="store_true", help="Use the original pool at 1:1")
    schedule.add_argument("--positive-expand", action="store_true", help="Add reviewed EXPAND groups at 1:1")
    schedule.add_argument("--miss-ablation", action="store_true",
                          help="Fix head A, include reviewed EXPAND groups and compare miss ratios 1, 2, 3")
    parser.add_argument("--balanced-content", action="store_true",
                        help="Add reviewed CONTENT and balance both routes in the miss ablation")
    parser.add_argument("--reference-replay", action="store_true",
                        help="Fixed-target diagnostic on edited fit text. Select on original conv-47 only.")
    args = parser.parse_args()
    if args.write_control and not args.v19:
        parser.error("--write-control requires --v19")
    unified = args.v19 or args.v110
    if args.retrieve_checkpoint and not unified:
        parser.error("--retrieve-checkpoint requires --v19 or --v110")
    if args.write_checkpoint and not (args.v18_b or args.write_control):
        parser.error("--write-checkpoint requires --v18-b or --v19 --write-control")
    if args.v18_b or unified:
        args.balanced_content = args.reference_replay = True
    if args.reference_replay and not args.balanced_content:
        parser.error("--reference-replay requires --miss-ablation --balanced-content")
    if args.balanced_content and not (args.miss_ablation or args.v18_b or unified):
        parser.error("--balanced-content requires --miss-ablation")
    name = "retrieve_v1_7_miss" if args.miss_ablation else run_name(args.equal_expand, args.positive_expand)
    if args.balanced_content:
        name = "retrieve_v1_7_content"
    if args.reference_replay:
        name = "retrieve_v1_7_refs"
    if args.v18_b:
        name = "retrieve_v1_8"
    if args.v19:
        name = "retrieve_v1_9"
    if args.v110:
        name = "retrieve_v1_10"
    default_root = OUT.with_name(name)
    root = (args.output_root or default_root).resolve() / f"conv-47_seed{args.seed}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-u", "-m", "utility.train_retrieve_v1", "--arm", "rewrite",
           "--seed", str(args.seed), "--epochs", str(args.epochs), "--holdout", "conv-47"]
    if args.equal_expand:
        cmd.append("--equal-expand")
    if args.positive_expand or args.miss_ablation or args.v18_b or unified:
        cmd.append("--positive-expand")
    if args.balanced_content:
        cmd.append("--balanced-content")
    if args.reference_replay:
        cmd.append("--reference-replay")
    plan = experiments(args.miss_ablation)
    source = args.write_checkpoint or ROOT / "result/utility/write_v9/B_full_seed7/model.best_development.pt"
    inputs = {}
    if args.v18_b:
        cmd.extend(["--v18-write", str(source.resolve())])
        plan = {"B": ("A", 1)}
    if unified:
        plan = unified_experiments(args.write_control, args.v110)
        prior = args.retrieve_checkpoint or OUT.parent / "retrieve_v1_7_refs/conv-47_seed7/A/model.best_internal.pt"
        inputs = {arm: (["--v19-retrieve", str(prior.resolve())] if arm != "W2" else
                        ["--v19-write", str(source.resolve())]) for arm in plan}
        for flag, path in inputs.values():
            if not Path(path).is_file():
                option = "--retrieve-checkpoint" if flag == "--v19-retrieve" else "--write-checkpoint"
                parser.error(f"Missing {path}. Specify {option} with the original AutoDL .pt file.")

    def command(arm):
        head, ratio = plan[arm]
        flags = ["--content-pairs"] if arm == "P1" else []
        return cmd + inputs.get(arm, []) + flags + ["--v17", head, "--miss-ratio", str(ratio), "--output", str(root / arm)]

    if args.check_only:
        # Validate the common split once and exercise the non-default ratio guard.
        print("Experiment arms (head, miss ratio):", plan, flush=True)
        sample = "B" if args.v18_b else "C" if args.miss_ablation else "A"
        checks = (["R2", "W2"] if args.write_control else ["R2"]) if args.v19 else [sample]
        if args.v110:
            checks = ["P1"]
        for arm in checks:
            subprocess.run(command(arm) + ["--check-only"], cwd=ROOT, env=env, check=True)
        return
    if root.exists() or root.with_suffix(".results.zip").exists():
        parser.error(f"Run exists: {root}. Choose a fresh --output-root.")
    for arm, (head, ratio) in plan.items():
        folder = root / arm
        scope = "EXPAND + CONTENT" if unified else "EXPAND"
        print(f"Starting {arm}: v1.7 head {head} ({HEADS[head]}), {scope} miss {ratio}:1", flush=True)
        # The trainer owns the empty run directory. Keep its log outside until done.
        root.mkdir(parents=True, exist_ok=True)
        log = root / f"{arm}.log"
        with log.open("x", encoding="utf8") as f, subprocess.Popen(
                command(arm), cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            if proc.wait():
                raise SystemExit(f"{arm} failed. See {log}")
        log.replace(folder / "train.log")
    package(root, args.seed, args.epochs, miss_ablation=args.miss_ablation,
            reference_replay=args.reference_replay, transfer=args.v18_b, unified=unified,
            write_control=args.write_control, content_pairs=args.v110)


if __name__ == "__main__":
    main()
