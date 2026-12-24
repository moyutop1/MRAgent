"""CLI for preparing, judging, and finalizing lifecycle WRITE data.

Examples are documented in ``utility/WRITE_LIFECYCLE_DATA.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Support both documented module execution and direct script execution from the
# repository checkout on AutoDL.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.write_lifecycle_data import (
    SCHEMA_VERSION,
    attach_train_weights,
    build_judge_groups,
    expand_judged_groups,
    judge_prompt,
    load_sample_events,
    read_jsonl,
    validate_judgment,
    write_jsonl,
)


OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
).rstrip("/")


def get_openrouter_headers() -> dict[str, str] | None:
    headers = {}
    referer = os.getenv("OPENROUTER_HTTP_REFERER") or os.getenv(
        "OPENROUTER_SITE_URL"
    )
    title = os.getenv("OPENROUTER_APP_NAME", "MRAgent")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers or None


def parse_json_object(text: str) -> dict:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("judge response must be a JSON object")
    return parsed


def load_split_manifest(path: str | Path) -> dict[str, list[str]]:
    with Path(path).open(encoding="utf-8-sig") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError("split manifest must be a JSON object")
    result = {}
    for split in ("train", "validation", "test"):
        samples = value.get(f"{split}_samples", value.get(split, []))
        if not isinstance(samples, list) or any(
            not isinstance(item, str) or not item for item in samples
        ):
            raise ValueError(f"{split}_samples must be a list of sample ids")
        result[split] = samples
    if len(result["train"]) < 2 or len(result["test"]) < 2:
        raise ValueError("train and test must each contain at least two conversations")
    owners = {}
    for split, samples in result.items():
        for sample in samples:
            if sample in owners:
                raise ValueError(
                    f"conversation leakage: {sample} appears in {owners[sample]} "
                    f"and {split}"
                )
            owners[sample] = split
    return result


def command_prepare(args: argparse.Namespace) -> int:
    if args.enrich_omissions and (
        not args.split_manifest or args.natural_only or not args.output
    ):
        raise ValueError("enriched pairs require --split-manifest and explicit --output")
    reviews = None
    if args.reviewed_answers:
        reviews = json.loads(Path(args.reviewed_answers).read_text(encoding="utf-8"))
    output = args.output or (
        "data/utility/write_lifecycle/locomo_groups_reviewed.jsonl.gz"
        if reviews else
        "data/utility/write_lifecycle/locomo_groups_speaker.jsonl.gz"
        if args.include_speaker else
        "data/utility/write_lifecycle/locomo_26_41_groups_v2.jsonl.gz"
    )
    samples = args.samples
    if args.split_manifest:
        manifest = load_split_manifest(args.split_manifest)
        samples = list(dict.fromkeys(
            manifest["train"] + manifest["validation"] + manifest["test"]
        ))
    events_by_sample = {}
    for sample_id in samples:
        events_by_sample[sample_id] = load_sample_events(
            args.dataset, args.baseline_dir, sample_id,
            include_speaker=args.include_speaker,
            reviewed_answers=reviews,
        )
    groups = build_judge_groups(
        events_by_sample,
        state_limit=args.state_limit,
        include_counterfactuals=not args.natural_only,
        enrich_train_samples=manifest["train"] if args.enrich_omissions else (),
    )
    write_jsonl(output, groups)
    variants = Counter(group["state_variant"] for group in groups)
    print(f"schema: {SCHEMA_VERSION}")
    print(f"saved groups: {output}")
    print(f"samples: {dict((key, len(value)) for key, value in events_by_sample.items())}")
    print(f"groups: {len(groups)} variants={dict(variants)}")
    print(
        "projected records: "
        f"{sum(len(group['proposal']['cues']) + 1 for group in groups)}"
    )
    return 0


def make_client(provider: str, timeout: float, retries: int):
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install dependencies with: pip install -r requirements.txt") from exc
    load_dotenv()
    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key or api_key == "sk-or-v1-xxxxxxxx":
            raise RuntimeError("OPENROUTER_API_KEY is missing or still a placeholder")
        return OpenAI(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            default_headers=get_openrouter_headers(),
            timeout=timeout,
            max_retries=retries,
        )
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key or api_key == "sk-xxxxxxxx":
        raise RuntimeError("DEEPSEEK_API_KEY is missing or still a placeholder")
    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=timeout,
        max_retries=retries,
    )


def judge_one(client, group: dict, args: argparse.Namespace) -> dict:
    request = {
        "model": args.model,
        "messages": [{"role": "user", "content": judge_prompt(group)}],
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if (
        args.provider == "deepseek"
        and args.model.startswith("deepseek-v4")
        and os.getenv("DEEPSEEK_THINKING_MODE", "disabled").lower()
        == "disabled"
    ):
        request["extra_body"] = {"thinking": {"type": "disabled"}}
    last_error = None
    for attempt in range(args.validation_retries + 1):
        try:
            response = client.chat.completions.create(**request)
            raw = response.choices[0].message.content or ""
            judgment = validate_judgment(group, parse_json_object(raw))
            return {
                **group,
                "judge_provider": args.provider,
                "judge_model": args.model,
                "judgment": judgment,
            }
        except Exception as exc:  # provider and schema errors both retry here
            last_error = exc
            if attempt < args.validation_retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(
        f"{group['group_id']} failed after {args.validation_retries + 1} "
        f"attempts: {type(last_error).__name__}: {last_error}"
    )


def command_judge(args: argparse.Namespace) -> int:
    groups = read_jsonl(args.input)
    if not groups:
        raise ValueError("input contains no groups")
    group_ids = [group["group_id"] for group in groups]
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("input contains duplicate group ids")
    output = Path(args.output)
    completed = {}
    if output.exists() and not args.overwrite:
        for row in read_jsonl(output):
            validate_judgment(row, row.get("judgment"))
            if row.get("judge_model") != args.model:
                raise ValueError(
                    f"output already contains judge model "
                    f"{row.get('judge_model')!r}; requested {args.model!r}. "
                    "Use a separate output or --overwrite."
                )
            completed[row["group_id"]] = row
    elif output.exists() and args.overwrite:
        output.unlink()
    pending = [group for group in groups if group["group_id"] not in completed]
    if args.max_cases is not None:
        pending = pending[: args.max_cases]
    print(
        f"input={len(groups)} completed={len(completed)} pending_this_run={len(pending)}"
    )
    if not pending:
        return 0

    client = make_client(args.provider, args.timeout, args.provider_retries)
    output.parent.mkdir(parents=True, exist_ok=True)
    error_path = Path(str(output) + ".errors.jsonl")
    failures = 0
    with output.open("a", encoding="utf-8") as target, error_path.open(
        "a", encoding="utf-8"
    ) as errors, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(judge_one, client, group, args): group for group in pending}
        for index, future in enumerate(as_completed(futures), 1):
            group = futures[future]
            try:
                row = future.result()
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                target.flush()
            except Exception as exc:
                failures += 1
                errors.write(json.dumps({
                    "group_id": group["group_id"],
                    "error": f"{type(exc).__name__}: {exc}",
                }, ensure_ascii=False) + "\n")
                errors.flush()
                if not args.continue_on_error:
                    for item in futures:
                        item.cancel()
                    raise
            if index % args.report_every == 0 or index == len(pending):
                print(f"processed={index}/{len(pending)} failures={failures}")
    return 1 if failures else 0


def command_finalize(args: argparse.Namespace) -> int:
    groups = read_jsonl(args.input)
    if not groups:
        raise ValueError("input contains no judged groups")
    ids = [group["group_id"] for group in groups]
    if len(ids) != len(set(ids)):
        raise ValueError("judged input contains duplicate group ids")
    prepared = read_jsonl(args.prepared_input)
    prepared_ids = {group["group_id"] for group in prepared}
    judged_ids = set(ids)
    missing = prepared_ids - judged_ids
    extra = judged_ids - prepared_ids
    if missing or extra:
        raise ValueError(
            "judged groups do not exactly match prepared groups: "
            f"missing={len(missing)} extra={len(extra)}"
        )
    rows = expand_judged_groups(
        groups,
        test_sample=args.test_sample,
        validation_fraction=args.validation_fraction,
        all_train=args.all_train,
        evaluation_only=args.evaluation_only,
        split_samples=(
            load_split_manifest(args.split_manifest)
            if args.split_manifest else None
        ),
    )
    if args.evaluation_only:
        for row in rows:
            row["sample_weight"] = 1.0
        weights = {}
    else:
        weights = attach_train_weights(rows, args.balance_mode)
    write_jsonl(args.output, rows)
    print(f"saved records: {args.output}")
    print(f"groups={len(groups)} records={len(rows)}")
    for split in ("train", "validation", "test"):
        counts = Counter(
            (row["operation"], row["label"])
            for row in rows if row["split"] == split
        )
        print(f"{split}: {dict(counts)}")
    print(f"train inverse-frequency weights: {weights}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Cue and atomic Tag+Content lifecycle WRITE data."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="create unlabelled judge groups")
    prepare.add_argument("--dataset", default="data/dataset_locomo.json")
    prepare.add_argument(
        "--baseline-dir", default="data/locomo/MRAgent_baseline"
    )
    prepare_source = prepare.add_mutually_exclusive_group()
    prepare_source.add_argument(
        "--samples", nargs="+", default=["conv-26", "conv-41"]
    )
    prepare_source.add_argument(
        "--split-manifest",
        help="Load the union of disjoint whole-conversation split lists.",
    )
    prepare.add_argument("--output", help="Destination for unlabelled groups")
    prepare.add_argument("--state-limit", type=int, default=20)
    prepare.add_argument("--reviewed-answers", help="Reviewed answer-only rewrite JSON")
    prepare.add_argument(
        "--include-speaker", action="store_true",
        help="Append the original turn speaker before Cue deduplication and "
             "Top-K retrieval. Use a new output and rejudge changed pairs.",
    )
    prepare.add_argument("--natural-only", action="store_true")
    prepare.add_argument("--enrich-omissions", action="store_true",
                         help="Target plausible coverage in training conversations only")
    prepare.set_defaults(handler=command_prepare)

    judge = subparsers.add_parser("judge", help="label groups with an LLM judge")
    judge.add_argument("--input", required=True)
    judge.add_argument("--output", required=True)
    judge.add_argument("--provider", choices=("openrouter", "deepseek"), default="openrouter")
    judge.add_argument(
        "--model", default=os.getenv("OPENROUTER_JUDGE_MODEL", "openai/gpt-4o-mini")
    )
    judge.add_argument("--workers", type=int, default=8)
    judge.add_argument("--timeout", type=float, default=180.0)
    judge.add_argument("--provider-retries", type=int, default=3)
    judge.add_argument("--validation-retries", type=int, default=2)
    judge.add_argument("--max-tokens", type=int, default=3000)
    judge.add_argument("--max-cases", type=int)
    judge.add_argument("--report-every", type=int, default=25)
    judge.add_argument("--continue-on-error", action="store_true")
    judge.add_argument("--overwrite", action="store_true")
    judge.set_defaults(handler=command_judge)

    finalize = subparsers.add_parser(
        "finalize", help="expand judgments into operation-level training rows"
    )
    finalize.add_argument("--input", required=True)
    finalize.add_argument(
        "--prepared-input", required=True,
        help=(
            "Original prepare output, or a previous complete judged output used "
            "as an independent group inventory; prevents finalizing a partial "
            "judge run."
        ),
    )
    finalize.add_argument("--output", required=True)
    split = finalize.add_mutually_exclusive_group(required=True)
    split.add_argument("--test-sample")
    split.add_argument(
        "--all-train", action="store_true",
        help="Mix every sample into train; create no validation or test rows.",
    )
    split.add_argument(
        "--split-manifest",
        help=(
            "JSON with disjoint train_samples/validation_samples/test_samples; "
            "train and test must each contain at least two conversations."
        ),
    )
    split.add_argument(
        "--evaluation-only", action="store_true",
        help=(
            "Mark every row as test with unit sample weight; use for a "
            "separate held-out conversation bundle."
        ),
    )
    finalize.add_argument("--validation-fraction", type=float, default=0.2)
    finalize.add_argument(
        "--balance-mode",
        choices=("operation-label", "operation-state-label"),
        default="operation-label",
        help=(
            "Training weight cells. operation-label is the stable default; "
            "operation-state-label is retained for legacy diagnostics and can "
            "overweight very small cells."
        ),
    )
    finalize.set_defaults(handler=command_finalize)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
