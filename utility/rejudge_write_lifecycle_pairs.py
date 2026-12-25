"""Re-judge lifecycle WRITE labels with one paired, invariant-checked policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utility.build_write_lifecycle_data import make_client, parse_json_object
from utility.write_lifecycle_data import (
    CUE_RELATION_STATES,
    FACTOR_NAMES,
    cue_relation_state,
    content_relation_state,
    normalized_text,
    read_jsonl,
    validate_judgment,
)


JUDGE_POLICY_VERSION = "write-lifecycle-paired-judge-v5-observed-topk"
POLICY_INSTRUCTIONS = """You label operation-level signed marginal utility for
one unchanged WRITE proposal under two different pre-commit memory-set states.
Judge both states together so that state-dependent changes are deliberate.

The operation semantics are fixed:
- WRITE_CUE adds one Cue -> (Tag, Content) relation.
- WRITE_CONTENT commits Content with its Tag atomically and is judged independently
  of how many Cue proposals are accepted or rejected.
- KEEP iff delta_utility > 0. DROP iff delta_utility <= 0.

Mandatory invariants:
1. Grounding depends only on SOURCE and the unchanged proposal. MEMORY_STATE is
   never evidence that an unsupported proposal is grounded. The grounding score
   for each corresponding Cue and for Content must be identical across the
   two states.
2. Grounded or semantically salient is not enough for KEEP. Positive utility
   requires genuine additional set quality after storage/retrieval cost.
3. Infer relation coverage only from each supplied retrieved MEMORY_STATE. If
   an exact Cue -> (Tag, Content) relation is visible, its Cue delta must be <= 0.
4. If an exact Tag+Content pair is visible, the Content delta must be <= 0.
5. Words such as minimal, negligible, redundant, duplicate, already present,
   or adds no retrieval value imply delta <= 0. Do not encode them as +0.02 or
   +0.05 merely because the proposal is grounded.
6. A generic person-name Cue is not automatically useful. Keep it only when
   this complete new relation adds distinct retrieval access; do not use graph
   degree, edge counts, or other quantity proxies.
7. An unsupported or invented Cue must have delta <= 0 in both states.
8. State edits may change marginal_gain, non_redundancy, consistency,
   structural_coherence, cost_efficiency, and delta. They must not rewrite the
   SOURCE-grounding facts.

Use the same seven higher-is-better factors for every operation, each in [0,1]
with two-decimal precision: grounding, context_alignment, marginal_gain,
non_redundancy, set_consistency, structural_coherence, cost_efficiency.
delta_utility is in [-1,1] with two-decimal precision.

Calibration anchors:
- A first, grounded, specific retrieval Cue absent from the graph can be
  positive when it adds useful access.
- An exact duplicate Cue relation or exact duplicate Content relation is nonpositive.
- A generic Cue described as adding little value is nonpositive.
- A Cue invented by rewrite/keyword extraction but absent from SOURCE is
  nonpositive even if MEMORY_STATE contains a synthetic copy of it.
"""
POLICY_PROMPT_SHA256 = hashlib.sha256(
    POLICY_INSTRUCTIONS.encode("utf-8")
).hexdigest()


def _without_memory_ids(items: Sequence[Mapping]) -> list[dict]:
    return [
        {key: value for key, value in item.items() if key != "memory_id"}
        for item in items
    ]


def paired_public_payload(natural: Mapping, counterfactual: Mapping) -> dict:
    natural_proposal = natural["proposal"]
    counter_proposal = counterfactual["proposal"]
    common_fields = ("origin", "conversation_time", "cues", "tag", "content")
    if any(natural_proposal.get(key) != counter_proposal.get(key) for key in common_fields):
        raise ValueError(f"{natural['group_id']} pair has different proposals")
    if natural.get("source") != counterfactual.get("source"):
        raise ValueError(f"{natural['group_id']} pair has different SOURCE")
    return {
        "source": natural["source"],
        "proposal": {key: natural_proposal.get(key) for key in common_fields},
        "states": {
            "natural": {
                "memory_state": _without_memory_ids(natural.get("memory_state") or []),
            },
            "counterfactual": {
                "memory_state": _without_memory_ids(
                    counterfactual.get("memory_state") or []
                ),
            },
        },
    }


def payload_sha256(natural: Mapping, counterfactual: Mapping) -> str:
    encoded = json.dumps(
        paired_public_payload(natural, counterfactual),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def pair_prompt(natural: Mapping, counterfactual: Mapping) -> str:
    payload = json.dumps(
        paired_public_payload(natural, counterfactual), ensure_ascii=False
    )
    factor_shape = ", ".join(f'"{name}": 0.00' for name in FACTOR_NAMES)
    return f"""{POLICY_INSTRUCTIONS}

Return JSON only in this exact shape, with one Cue decision per proposal Cue in
input order for each state:
{{
  "natural": {{
    "cue_decisions": [{{"cue_index": 0, "scores": {{{factor_shape}}},
      "delta_utility": 0.00, "reason": "one short sentence"}}],
    "content_decision": {{"scores": {{{factor_shape}}},
      "delta_utility": 0.00, "reason": "one short sentence"}}
  }},
  "counterfactual": {{
    "cue_decisions": [{{"cue_index": 0, "scores": {{{factor_shape}}},
      "delta_utility": 0.00, "reason": "one short sentence"}}],
    "content_decision": {{"scores": {{{factor_shape}}},
      "delta_utility": 0.00, "reason": "one short sentence"}}
  }}
}}

INPUT:
{payload}
"""


def _contains_exact_content(group: Mapping) -> bool:
    proposal = group["proposal"]
    state, _ = content_relation_state(
        proposal.get("tag"), proposal.get("content"),
        group.get("memory_state") or [],
    )
    return state == "TAG_CONTENT_MATCH_IN_TOPK"


_NONPOSITIVE_REASON_PATTERNS = tuple(
    re.compile(pattern) for pattern in (
        r"\b(?:minimal|negligible) (?:additional |new |marginal )?(?:value|gain|utility)",
        r"\b(?:is|are|seems?|remains?) (?:largely |fully )?(?:redundant|duplicative)\b",
        r"\bexact duplicate\b",
        r"\badds? (?:essentially )?no (?:additional |new |marginal |retrieval )?(?:value|gain|utility|access)\b",
        r"\bno (?:additional |new |marginal |retrieval )+(?:value|gain|utility|access)\b",
    )
)

_NEGATED_EXACT_DUPLICATE_PATTERN = re.compile(
    r"\b(?:no|without|not|isn't|is not|wasn't|was not|aren't|are not)\s+"
    r"(?:an?\s+)?exact duplicate\b"
)


def _reason_denies_marginal_value(reason: object) -> bool:
    normalized = " ".join(str(reason or "").casefold().split())
    # Cue-node existence is not Cue-relation duplication; exact duplication is
    # enforced from graph/state features below. Here only retain unequivocal
    # free-text contradictions. Mask only the negated phrase so a separate
    # "adds no value" or affirmative duplicate claim still triggers rejection.
    normalized = _NEGATED_EXACT_DUPLICATE_PATTERN.sub(
        "distinct proposal", normalized
    )
    return any(pattern.search(normalized) for pattern in _NONPOSITIVE_REASON_PATTERNS)


def _validate_positive_decision(decision: Mapping, field: str) -> None:
    if decision["delta_utility"] <= 0:
        return
    scores = decision["scores"]
    if (
        scores["marginal_gain"] <= 0
        or scores["non_redundancy"] <= 0
        or scores["cost_efficiency"] <= 0
    ):
        raise ValueError(f"{field} positive delta contradicts zero utility factor")
    if _reason_denies_marginal_value(decision.get("reason")):
        raise ValueError(
            f"{field} positive delta contradicts its reason: "
            f"{decision.get('reason')!r}"
        )


def validate_paired_judgment(
    natural: Mapping,
    counterfactual: Mapping,
    value: Mapping,
) -> dict[str, dict]:
    if set(value) != {"natural", "counterfactual"}:
        raise ValueError("paired response must contain natural and counterfactual")
    result = {
        "natural": validate_judgment(natural, value["natural"]),
        "counterfactual": validate_judgment(
            counterfactual, value["counterfactual"]
        ),
    }
    natural_cues = result["natural"]["cue_decisions"]
    counter_cues = result["counterfactual"]["cue_decisions"]
    for index, (left, right) in enumerate(zip(natural_cues, counter_cues)):
        if left["scores"]["grounding"] != right["scores"]["grounding"]:
            raise ValueError(f"Cue {index} grounding changed across memory states")
    if (
        result["natural"]["content_decision"]["scores"]["grounding"]
        != result["counterfactual"]["content_decision"]["scores"]["grounding"]
    ):
        raise ValueError("Content grounding changed across memory states")

    for role, group in (("natural", natural), ("counterfactual", counterfactual)):
        proposal = group["proposal"]
        for index, (cue, decision) in enumerate(zip(
            proposal.get("cues") or [], result[role]["cue_decisions"]
        )):
            relation_state, _ = cue_relation_state(
                cue, proposal.get("tag"), proposal.get("content"),
                group.get("memory_state") or [],
            )
            if relation_state not in CUE_RELATION_STATES:
                raise ValueError(
                    f"{role} Cue {index} has invalid relation state "
                    f"{relation_state!r}"
                )
            exact_relation = relation_state == "CUE_TAG_CONTENT_MATCH_IN_TOPK"
            if exact_relation and decision["delta_utility"] > 0:
                raise ValueError(
                    f"{role} Cue {index} gives positive delta to an exact relation"
                )
            _validate_positive_decision(decision, f"{role} Cue {index}")
        content = result[role]["content_decision"]
        if _contains_exact_content(group) and content["delta_utility"] > 0:
            raise ValueError(
                f"{role} Content gives positive delta to an exact duplicate"
            )
        _validate_positive_decision(content, f"{role} Content")
    return result


def build_pairs(groups: Sequence[Mapping]) -> list[tuple[dict, dict]]:
    by_memory = {}
    for group in groups:
        memory_id = group["proposal"]["memory_id"]
        state_variant = group.get("state_variant")
        if state_variant == "natural":
            role = "natural"
        elif state_variant in {
            "exact_coverage",
            "covering_omission",
            "cue_tag_saturation",
            "hard_distractor",
            "content_retag",
            "content_cross_pair",
        }:
            role = "counterfactual"
        else:
            raise ValueError(
                f"{memory_id} has unsupported state_variant {state_variant!r}"
            )
        roles = by_memory.setdefault(memory_id, {})
        if role in roles:
            raise ValueError(f"{memory_id} has duplicate {role} groups")
        roles[role] = dict(group)
    pairs = []
    for memory_id, roles in by_memory.items():
        if set(roles) != {"natural", "counterfactual"}:
            raise ValueError(f"{memory_id} does not have one complete state pair")
        pairs.append((roles["natural"], roles["counterfactual"]))
    return pairs


def rejudge_pair(client, natural: dict, counterfactual: dict, args) -> tuple[dict, dict]:
    initial_prompt = pair_prompt(natural, counterfactual)
    request = {
        "model": args.model,
        "messages": [{"role": "user", "content": initial_prompt}],
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for attempt in range(args.validation_retries + 1):
        raw = ""
        try:
            response = client.chat.completions.create(**request)
            raw = response.choices[0].message.content or ""
            judgments = validate_paired_judgment(
                natural, counterfactual, parse_json_object(raw)
            )
            fingerprint = payload_sha256(natural, counterfactual)
            common = {
                "judge_provider": args.provider,
                "judge_model": args.model,
                "judge_policy_version": JUDGE_POLICY_VERSION,
                "judge_prompt_sha256": POLICY_PROMPT_SHA256,
                "pair_payload_sha256": fingerprint,
            }
            return (
                {**natural, **common, "judgment": judgments["natural"]},
                {
                    **counterfactual,
                    **common,
                    "judgment": judgments["counterfactual"],
                },
            )
        except Exception as exc:
            last_error = exc
            if attempt < args.validation_retries:
                # Identical retries are ineffective for deterministic schema or
                # invariant failures. Give the Judge its rejected JSON and the
                # exact validator feedback, while keeping the original policy
                # and requiring a complete replacement object.
                if raw:
                    request["messages"] = [
                        {"role": "user", "content": initial_prompt},
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON failed validation. Correct "
                                "only the inconsistent scores, deltas, or reasons "
                                "needed to satisfy the original policy. Return "
                                "the complete replacement JSON object only.\n"
                                f"Validator error: {type(exc).__name__}: {exc}"
                            ),
                        },
                    ]
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(
        f"{natural['proposal']['memory_id']} failed after "
        f"{args.validation_retries + 1} attempts: "
        f"{type(last_error).__name__}: {last_error}"
    )


def _validated_completed(output: Path, pairs: Sequence[tuple[dict, dict]], args) -> dict:
    if not output.exists() or args.overwrite:
        return {}
    pair_lookup = {
        natural["proposal"]["memory_id"]: (natural, counter)
        for natural, counter in pairs
    }
    rows = read_jsonl(output)
    by_memory = {}
    for row in rows:
        memory_id = row["proposal"]["memory_id"]
        if memory_id not in pair_lookup:
            raise ValueError(f"output contains unknown pair {memory_id}")
        if (
            row.get("judge_provider") != args.provider
            or row.get("judge_model") != args.model
        ):
            raise ValueError(f"{memory_id} output provider/model does not match")
        if row.get("judge_policy_version") != JUDGE_POLICY_VERSION:
            raise ValueError(f"{memory_id} output policy version does not match")
        if row.get("judge_prompt_sha256") != POLICY_PROMPT_SHA256:
            raise ValueError(f"{memory_id} output prompt fingerprint does not match")
        natural, counter = pair_lookup[memory_id]
        if row.get("pair_payload_sha256") != payload_sha256(natural, counter):
            raise ValueError(f"{memory_id} output payload fingerprint does not match")
        role = "natural" if row["state_variant"] == "natural" else "counterfactual"
        if role in by_memory.setdefault(memory_id, {}):
            raise ValueError(f"output contains duplicate {memory_id} {role}")
        by_memory[memory_id][role] = row

    # A process interruption can leave one of two lines. Rewrite only complete
    # pairs so the next request produces a mutually consistent pair again.
    complete = {
        memory_id: roles
        for memory_id, roles in by_memory.items()
        if set(roles) == {"natural", "counterfactual"}
    }
    if len(complete) != len(by_memory):
        with output.open("w", encoding="utf-8") as target:
            for roles in complete.values():
                target.write(json.dumps(roles["natural"], ensure_ascii=False) + "\n")
                target.write(
                    json.dumps(roles["counterfactual"], ensure_ascii=False) + "\n"
                )
    for memory_id, roles in complete.items():
        natural, counter = pair_lookup[memory_id]
        validate_paired_judgment(
            natural,
            counter,
            {
                "natural": roles["natural"]["judgment"],
                "counterfactual": roles["counterfactual"]["judgment"],
            },
        )
    return complete


def seed_unchanged_pairs(
    output: Path,
    pairs: Sequence[tuple[dict, dict]],
    seed_from: Path | None,
    args,
) -> int:
    """Reuse old judgments only when their complete public payload is identical."""
    if seed_from is None or output.exists():
        return 0
    old_pairs = build_pairs(read_jsonl(seed_from))
    old_by_memory = {
        natural["proposal"]["memory_id"]: (natural, counter)
        for natural, counter in old_pairs
    }
    reusable_rows = []
    for natural, counter in pairs:
        memory_id = natural["proposal"]["memory_id"]
        old_pair = old_by_memory.get(memory_id)
        if old_pair is None:
            continue
        old_natural, old_counter = old_pair
        old_rows = (old_natural, old_counter)
        if any(
            row.get("judge_provider") != args.provider
            or row.get("judge_model") != args.model
            or row.get("judge_policy_version") != JUDGE_POLICY_VERSION
            or row.get("judge_prompt_sha256") != POLICY_PROMPT_SHA256
            for row in old_rows
        ):
            continue
        fingerprint = payload_sha256(natural, counter)
        if any(
            row.get("pair_payload_sha256") != fingerprint
            for row in old_rows
        ):
            continue
        judgments = validate_paired_judgment(
            natural,
            counter,
            {
                "natural": old_natural["judgment"],
                "counterfactual": old_counter["judgment"],
            },
        )
        common = {
            "judge_provider": args.provider,
            "judge_model": args.model,
            "judge_policy_version": JUDGE_POLICY_VERSION,
            "judge_prompt_sha256": POLICY_PROMPT_SHA256,
            "pair_payload_sha256": fingerprint,
        }
        reusable_rows.extend((
            {**natural, **common, "judgment": judgments["natural"]},
            {
                **counter,
                **common,
                "judgment": judgments["counterfactual"],
            },
        ))
    if reusable_rows:
        with output.open("w", encoding="utf-8") as target:
            for row in reusable_rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(reusable_rows) // 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-judge natural/counterfactual WRITE groups in paired requests."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--seed-from",
        help=(
            "Previous complete paired-judge output. Judgments are copied only "
            "when provider/model/policy and the full public payload hash match."
        ),
    )
    parser.add_argument("--provider", choices=("openrouter", "deepseek"), default="deepseek")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--provider-retries", type=int, default=3)
    parser.add_argument("--validation-retries", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (
        args.workers < 1
        or args.report_every < 1
        or args.max_tokens < 1
        or args.provider_retries < 0
        or args.validation_retries < 0
        or (args.max_pairs is not None and args.max_pairs < 1)
    ):
        raise ValueError(
            "workers/report-every/max-tokens/max-pairs must be positive and "
            "retries non-negative"
        )

    groups = read_jsonl(args.input)
    if not groups:
        raise ValueError("input contains no groups")
    pairs = build_pairs(groups)
    output = Path(args.output)
    if Path(args.input).resolve() == output.resolve():
        raise ValueError("input and output must be different files")
    seed_from = Path(args.seed_from) if args.seed_from else None
    if seed_from is not None and seed_from.resolve() == output.resolve():
        raise ValueError("seed-from and output must be different files")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and output.exists():
        output.unlink()
    seeded = seed_unchanged_pairs(output, pairs, seed_from, args)
    completed = _validated_completed(output, pairs, args)
    pending = [
        pair for pair in pairs
        if pair[0]["proposal"]["memory_id"] not in completed
    ]
    if args.max_pairs is not None:
        pending = pending[:args.max_pairs]
    print(
        f"policy={JUDGE_POLICY_VERSION} prompt_sha256={POLICY_PROMPT_SHA256} "
        f"pairs={len(pairs)} seeded={seeded} completed={len(completed)} "
        f"pending_this_run={len(pending)}"
    )
    if not pending:
        return 0

    client = make_client(args.provider, args.timeout, args.provider_retries)
    error_path = Path(str(output) + ".errors.jsonl")
    failures = 0
    with output.open("a", encoding="utf-8") as target, error_path.open(
        "a", encoding="utf-8"
    ) as errors, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(rejudge_pair, client, natural, counter, args): (natural, counter)
            for natural, counter in pending
        }
        for index, future in enumerate(as_completed(futures), 1):
            natural, _ = futures[future]
            try:
                natural_row, counter_row = future.result()
                target.write(json.dumps(natural_row, ensure_ascii=False) + "\n")
                target.write(json.dumps(counter_row, ensure_ascii=False) + "\n")
                target.flush()
            except Exception as exc:
                failures += 1
                errors.write(json.dumps({
                    "memory_id": natural["proposal"]["memory_id"],
                    "error": f"{type(exc).__name__}: {exc}",
                }, ensure_ascii=False) + "\n")
                errors.flush()
                if not args.continue_on_error:
                    for item in futures:
                        item.cancel()
                    raise
            if index % args.report_every == 0 or index == len(pending):
                print(f"processed_pairs={index}/{len(pending)} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
