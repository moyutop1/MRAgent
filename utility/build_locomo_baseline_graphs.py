"""Generate missing complete LoCoMo rewrite/keyword graph files.

This is intentionally narrower than ``run.py``: it performs no embedding,
retrieval, question answering, or utility filtering. Every source session is
rewritten, then keyword Cues are extracted, so the result can be consumed by
the WRITE lifecycle dataset builder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.get_data import get_data
from utility.write_lifecycle_data import load_sample_events


def nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8-sig") as source:
        return sum(bool(line.strip()) for line in source)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build complete rewrite+keyword graphs for LoCoMo samples."
    )
    parser.add_argument("--dataset", default="data/dataset_locomo.json")
    parser.add_argument(
        "--model", default=None,
        help="Consumed by common.config; repeated here for CLI compatibility.",
    )
    parser.add_argument(
        "--baseline-dir", default="data/locomo/MRAgent_baseline"
    )
    parser.add_argument("--samples", nargs="+", required=True)
    args = parser.parse_args()

    # Import after our CLI is parsed because common.config retains the
    # repository's legacy module-level parser.
    from agent.agent import Agent
    from common import config
    from llm.controller import LLM

    conversations, _, _, _ = get_data("locomo", args.dataset)
    baseline = Path(args.baseline_dir)
    baseline.mkdir(parents=True, exist_ok=True)
    missing = [sample for sample in args.samples if sample not in conversations]
    if missing:
        raise ValueError(f"samples absent from dataset: {missing}")

    # A baseline graph must preserve all sessions; lifecycle filtering happens
    # later at the candidate-operation level.
    original_dump = config.DUMP_CANDIDATES
    config.DUMP_CANDIDATES = True
    try:
        for sample_id in args.samples:
            rewrite = baseline / f"{sample_id}_rewrite.jsonl"
            keyword = baseline / f"{sample_id}_keyword.jsonl"
            session_count = len(conversations[sample_id])
            rewrite_count = nonempty_lines(rewrite)
            keyword_count = nonempty_lines(keyword)
            if rewrite_count > session_count or keyword_count > rewrite_count:
                raise ValueError(
                    f"{sample_id} has inconsistent partial files: "
                    f"sessions={session_count} rewrite={rewrite_count} "
                    f"keyword={keyword_count}"
                )
            agent = Agent(LLM(), None, None, utility=object())
            if rewrite_count < session_count:
                agent.rewrite_sample(
                    conversations[sample_id], str(rewrite),
                    session_id_ref=rewrite_count + 1,
                )
            if keyword_count < session_count:
                agent.extract_keyword_sample(
                    str(keyword), str(rewrite), ref_id=keyword_count
                )
            events = load_sample_events(args.dataset, baseline, sample_id)
            print(
                f"complete: {sample_id} sessions={session_count} "
                f"events={len(events)}"
            )
    finally:
        config.DUMP_CANDIDATES = original_dump
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
