"""Build and validate operation-level WRITE lifecycle examples.

This module intentionally does not reuse ``write_decision_data.py``.  The old
builder consumes already-labelled whole-WRITE decisions.  Here, a judge scores
every proposed Cue link and the atomic Tag+Content proposal as independent
candidate operations against the same pre-commit state.
"""

from __future__ import annotations

import hashlib
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SCHEMA_VERSION = "write-lifecycle-v3"
LEGACY_SCHEMA_VERSIONS = {"write-lifecycle-v2"}
CUE_RELATION_STATES = (
    "CUE_ABSENT",
    "CUE_PRESENT_TAG_ABSENT",
    "CUE_TAG_PRESENT_NEW_CONTENT",
    "EXACT_CUE_TAG_CONTENT",
)
TAG_CONTENT_RELATION_STATES = (
    "TAG_ABSENT",
    "TAG_PRESENT_NEW_CONTENT",
    "EXACT_TAG_CONTENT",
)
FACTOR_NAMES = (
    "grounding",
    "context_alignment",
    "marginal_gain",
    "non_redundancy",
    "set_consistency",
    "structural_coherence",
    "cost_efficiency",
)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+", re.UNICODE)
ORIGIN_RE = re.compile(r"D\d+:\d+")
SOURCE_CONTEXT_RADIUS = 2


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    source = (
        gzip.open(path, "rt", encoding="utf-8-sig")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8-sig")
    )
    with source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path | str, rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = (
        gzip.open(path, "wt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("w", encoding="utf-8")
    )
    with target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalized_text(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


def tokens(value: object) -> set[str]:
    return {token.casefold() for token in TOKEN_RE.findall(str(value or ""))}


def stable_fraction(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def deduplicate_cues(values: Sequence[object]) -> list[str]:
    result = []
    seen = set()
    for value in values:
        cue = " ".join(str(value or "").split())
        key = cue.casefold()
        if cue and key not in seen:
            result.append(cue)
            seen.add(key)
    return result


def _sample_number(sample_id: str) -> int:
    try:
        return int(sample_id.removeprefix("conv-"))
    except ValueError as exc:
        raise ValueError(f"Invalid sample id {sample_id!r}; expected conv-N") from exc


def resolve_baseline_file(
    baseline_dir: Path | str, sample_id: str, kind: str
) -> Path:
    """Resolve the repository's mixed .json/.jsonl baseline filenames."""
    baseline_dir = Path(baseline_dir)
    number = _sample_number(sample_id)
    matches = []
    for stem in (sample_id, f"conv-{number}", f"conv{number}"):
        for suffix in (".jsonl", ".json"):
            candidate = baseline_dir / f"{stem}_{kind}{suffix}"
            if candidate.exists():
                matches.append(candidate)
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {kind} file for {sample_id} in "
            f"{baseline_dir}, found {[str(path) for path in matches]}"
        )
    return matches[0]


def load_raw_samples(dataset_path: Path | str) -> dict[str, dict]:
    with Path(dataset_path).open(encoding="utf-8-sig") as source:
        rows = json.load(source)
    samples = {row["sample_id"]: row for row in rows}
    if len(samples) != len(rows):
        raise ValueError("dataset contains duplicate sample_id values")
    return samples


def raw_turn_map(sample: Mapping) -> dict[str, dict]:
    result = {}
    for key, value in sample["conversation"].items():
        if not re.fullmatch(r"session_\d+", key):
            continue
        for index, turn in enumerate(value):
            turn_id = turn["dia_id"]
            if turn_id in result:
                raise ValueError(f"duplicate raw dialogue id {turn_id}")
            source = {
                "origin": turn_id,
                "speaker": turn.get("speaker"),
                "text": turn.get("text"),
                # Rewrites can resolve pronouns from nearby turns.  A small
                # source window lets the judge verify that grounding without
                # exposing later sessions or the whole conversation.
                "context": [
                    {
                        "origin": item["dia_id"],
                        "speaker": item.get("speaker"),
                        "text": item.get("text"),
                    }
                    for item in value[
                        max(0, index - SOURCE_CONTEXT_RADIUS):
                        index + SOURCE_CONTEXT_RADIUS + 1
                    ]
                ],
            }
            image_caption = " ".join(
                str(turn.get("blip_caption") or "").split()
            )
            if image_caption:
                # The image is part of the original LoCoMo turn.  Preserve its
                # supplied caption as source evidence instead of forcing the
                # evaluator to infer visual content from rewrite output alone.
                source["image_caption"] = image_caption
            result[turn_id] = source
    return result


def load_sample_events(
    dataset_path: Path | str,
    baseline_dir: Path | str,
    sample_id: str,
) -> list[dict]:
    """Load and strictly align rewrite, keyword, and original LoCoMo rows."""
    raw_samples = load_raw_samples(dataset_path)
    if sample_id not in raw_samples:
        raise ValueError(f"{sample_id} is not present in {dataset_path}")
    turns = raw_turn_map(raw_samples[sample_id])
    rewrite_path = resolve_baseline_file(baseline_dir, sample_id, "rewrite")
    keyword_path = resolve_baseline_file(baseline_dir, sample_id, "keyword")
    rewrites = read_jsonl(rewrite_path)
    keywords = read_jsonl(keyword_path)
    if len(rewrites) != len(keywords):
        raise ValueError(
            f"{sample_id} session count differs: rewrite={len(rewrites)} "
            f"keyword={len(keywords)}"
        )

    result = []
    seen_ids = set()
    for session_index, (rewrite_row, keyword_row) in enumerate(
        zip(rewrites, keywords), 1
    ):
        if len(rewrite_row) != 1:
            raise ValueError(
                f"{sample_id} rewrite row {session_index} must have one session"
            )
        session_id, session = next(iter(rewrite_row.items()))
        expected_session = f"session_{session_index}"
        if session_id != expected_session:
            raise ValueError(
                f"{sample_id} expected {expected_session}, found {session_id}"
            )
        rewrite_events = session.get("sentence") or []
        keyword_events = keyword_row.get("sentence") or []
        keyword_by_id = {}
        for row in keyword_events:
            event_id = row.get("sentence_id")
            if event_id in keyword_by_id:
                raise ValueError(f"{sample_id} duplicate keyword id {event_id}")
            keyword_by_id[event_id] = row
        rewrite_ids = {event.get("id") for event in rewrite_events}
        if rewrite_ids != set(keyword_by_id):
            raise ValueError(
                f"{sample_id} {session_id} rewrite/keyword ids differ: "
                f"missing={sorted(rewrite_ids - set(keyword_by_id))[:5]} "
                f"orphan={sorted(set(keyword_by_id) - rewrite_ids)[:5]}"
            )

        for event_index, event in enumerate(rewrite_events):
            local_id = event.get("id")
            if local_id in seen_ids:
                raise ValueError(f"{sample_id} duplicate rewrite id {local_id}")
            seen_ids.add(local_id)
            origins = ORIGIN_RE.findall(str(event.get("origin") or ""))
            if len(origins) != 1 or origins[0] not in turns:
                raise ValueError(
                    f"{sample_id} {local_id} must resolve to one raw origin; "
                    f"found {origins}"
                )
            if not str(event.get("text") or "").strip():
                raise ValueError(f"{sample_id} {local_id} has empty content")
            if not str(event.get("tag") or "").strip():
                raise ValueError(f"{sample_id} {local_id} has empty tag")
            cues = deduplicate_cues(
                keyword_by_id[local_id].get("keyword") or []
            )
            content = " ".join(str(event["text"]).split())
            tag = " ".join(str(event["tag"]).split())
            result.append({
                "memory_id": f"{sample_id}:{local_id}",
                "sample_id": sample_id,
                "session_id": session_id,
                "session_index": session_index,
                "event_index": event_index,
                "local_id": local_id,
                "origin": origins[0],
                "conversation_time": event.get("time")
                or session.get("conversation_time"),
                "source": turns[origins[0]],
                "cue_candidates": cues,
                "tag": tag,
                "content": content,
                "topics": event.get("topic") or [],
                # Private cached features make the O(n^2) offline hard-negative
                # search cheap.  public_memory_item deliberately excludes them.
                "_normalized_cues": {
                    normalized_text(value) for value in cues
                },
                "_normalized_tag": normalized_text(tag),
                "_content_tokens": tokens(content),
            })
    return result


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def relevance_score(candidate: Mapping, memory: Mapping, distance: int) -> float:
    candidate_cues = candidate.get("_normalized_cues") or {
        normalized_text(value)
        for value in candidate.get("cue_candidates", candidate.get("cues", []))
    }
    memory_cues = memory.get("_normalized_cues") or {
        normalized_text(value)
        for value in memory.get("cue_candidates", memory.get("cues", []))
    }
    cue_overlap = len(candidate_cues & memory_cues)
    candidate_tag = candidate.get("_normalized_tag") or normalized_text(
        candidate.get("tag")
    )
    memory_tag = memory.get("_normalized_tag") or normalized_text(memory.get("tag"))
    tag_equal = candidate_tag == memory_tag
    candidate_tokens = candidate.get("_content_tokens") or tokens(
        candidate.get("content")
    )
    memory_tokens = memory.get("_content_tokens") or tokens(memory.get("content"))
    lexical = _jaccard(candidate_tokens, memory_tokens)
    return 4.0 * cue_overlap + 3.0 * float(tag_equal) + 2.0 * lexical + 1.0 / (
        1.0 + max(distance, 0)
    )


def public_memory_item(event: Mapping) -> dict:
    return {
        "memory_id": event["memory_id"],
        "cues": list(event.get("cue_candidates") or []),
        "tag": event["tag"],
        "content": event["content"],
        "origin": event["origin"],
        "conversation_time": event.get("conversation_time"),
    }


def item_cues(item: Mapping) -> list[str]:
    return list(item.get("cue_candidates") or item.get("cues") or [])


def cue_relation_state(
    cue: object,
    tag: object,
    content: object,
    full_state: Sequence[Mapping],
) -> tuple[str, list[str]]:
    """Return exact Cue--Tag--Content topology and same-relation contents."""
    cue_key = normalized_text(cue)
    tag_key = normalized_text(tag)
    content_key = normalized_text(content)
    matching_cue = [
        item for item in full_state
        if cue_key in {normalized_text(value) for value in item_cues(item)}
    ]
    if not matching_cue:
        return "CUE_ABSENT", []
    matching_tag = [
        item for item in matching_cue
        if normalized_text(item.get("tag")) == tag_key
    ]
    if not matching_tag:
        return "CUE_PRESENT_TAG_ABSENT", []
    relation_contents = list(dict.fromkeys(
        " ".join(str(item.get("content") or "").split())
        for item in matching_tag
        if str(item.get("content") or "").strip()
    ))
    if any(normalized_text(value) == content_key for value in relation_contents):
        return "EXACT_CUE_TAG_CONTENT", relation_contents
    return "CUE_TAG_PRESENT_NEW_CONTENT", relation_contents


def tag_content_relation_state(
    tag: object,
    content: object,
    full_state: Sequence[Mapping],
) -> tuple[str, list[str]]:
    """Return exact Tag--Content topology independently of Cue decisions."""
    tag_key = normalized_text(tag)
    content_key = normalized_text(content)
    matching_tag = [
        item for item in full_state
        if normalized_text(item.get("tag")) == tag_key
    ]
    if not matching_tag:
        return "TAG_ABSENT", []
    relation_contents = list(dict.fromkeys(
        " ".join(str(item.get("content") or "").split())
        for item in matching_tag
        if str(item.get("content") or "").strip()
    ))
    if any(normalized_text(value) == content_key for value in relation_contents):
        return "EXACT_TAG_CONTENT", relation_contents
    return "TAG_PRESENT_NEW_CONTENT", relation_contents


def cue_relation_state_from_features(features: Mapping) -> str:
    """Read v3 atomic state or deterministically migrate legacy graph facts."""
    state = str(features.get("relation_state") or "")
    if state in CUE_RELATION_STATES:
        return state
    cue_exists = bool(
        features.get("cue_exact_exists")
        or features.get("cue_tag_exact_exists")
    )
    if not cue_exists:
        return "CUE_ABSENT"
    if not features.get("cue_tag_exact_exists"):
        return "CUE_PRESENT_TAG_ABSENT"
    if float(features.get("cue_tag_content_max_similarity") or 0.0) >= 0.999999:
        return "EXACT_CUE_TAG_CONTENT"
    return "CUE_TAG_PRESENT_NEW_CONTENT"


def cue_graph_features(candidate: Mapping, full_state: Sequence[Mapping]) -> list[dict]:
    """Exact pre-commit graph facts for each proposed Cue.

    Semantic Top-K neighbors are derived later from the visible state with the
    configured embedding model.  Exact existence and Cue+Tag relations must not
    depend on an approximate embedding lookup.
    """
    features = []
    for cue in candidate.get("cue_candidates") or candidate.get("cues") or []:
        relation_state, relation_contents = cue_relation_state(
            cue,
            candidate.get("tag"),
            candidate.get("content"),
            full_state,
        )
        features.append({
            "cue": cue,
            "relation_state": relation_state,
            "relation_content_candidates": relation_contents,
        })
    return features


def select_local_state(
    candidate: Mapping, prior_events: Sequence[Mapping], limit: int
) -> list[dict]:
    if limit <= 0:
        raise ValueError("state limit must be positive")
    ranked = sorted(
        enumerate(prior_events),
        key=lambda pair: (
            relevance_score(candidate, pair[1], len(prior_events) - pair[0]),
            pair[0],
        ),
        reverse=True,
    )[:limit]
    # Restore chronological order after candidate-specific top-k selection.
    return [public_memory_item(prior_events[index]) for index, _ in sorted(ranked)]


def _hard_decoy(
    candidate: Mapping,
    all_events: Sequence[Mapping],
    excluded_ids: set[str],
) -> dict | None:
    eligible = [
        event for event in all_events
        if event["memory_id"] != candidate["memory_id"]
        and event["memory_id"] not in excluded_ids
        and normalized_text(event["content"])
        != normalized_text(candidate["content"])
    ]
    if not eligible:
        return None
    best = max(
        enumerate(eligible),
        key=lambda pair: (
            relevance_score(candidate, pair[1], 0),
            -pair[0],
        ),
    )[1]
    return public_memory_item(best)


def choose_counterfactual_type(memory_id: str) -> str:
    """Choose one controlled state edit for each natural proposal."""
    value = stable_fraction(memory_id)
    if value < 0.40:
        return "exact_coverage"
    if value < 0.70:
        return "covering_omission"
    if value < 0.90:
        return "cue_tag_saturation"
    return "hard_distractor"


def _synthetic_item(candidate: Mapping, variant: str, content: str | None = None) -> dict:
    return {
        "memory_id": f"synthetic:{variant}:{candidate['memory_id']}",
        "cues": list(candidate.get("cue_candidates") or []),
        "tag": candidate["tag"],
        "content": content if content is not None else candidate["content"],
        "origin": candidate["origin"],
        "conversation_time": candidate.get("conversation_time"),
    }


def perturb_state(
    variant: str,
    candidate: Mapping,
    natural_state: Sequence[Mapping],
    all_events: Sequence[Mapping],
) -> tuple[list[dict], dict]:
    state = [dict(item) for item in natural_state]
    metadata: dict[str, object] = {"requested_variant": variant}
    excluded = {item["memory_id"] for item in state}
    decoy = _hard_decoy(candidate, all_events, excluded)

    if variant == "exact_coverage":
        inserted = _synthetic_item(candidate, variant)
        state.append(inserted)
        metadata["inserted_memory_id"] = inserted["memory_id"]
        metadata["inserted_item"] = inserted
        metadata["structural_insert"] = True
    elif variant == "covering_omission" and state:
        candidate_cues = {normalized_text(value) for value in candidate.get("cue_candidates") or []}
        eligible = []
        for index, item in enumerate(state):
            shared_cue = bool(candidate_cues & {normalized_text(value) for value in item_cues(item)})
            same_tag = normalized_text(candidate.get("tag")) == normalized_text(item.get("tag"))
            content_similarity = _jaccard(tokens(candidate.get("content")), tokens(item.get("content")))
            if content_similarity >= 0.35 or (shared_cue and same_tag):
                eligible.append((
                    relevance_score(candidate, item, len(state) - index), index
                ))
        if eligible:
            _, remove_index = max(eligible)
            removed = state.pop(remove_index)
            metadata["removed_memory_id"] = removed["memory_id"]
        else:
            variant = "exact_coverage"
            inserted = _synthetic_item(candidate, variant)
            state.append(inserted)
            metadata["inserted_memory_id"] = inserted["memory_id"]
            metadata["inserted_item"] = inserted
            metadata["structural_insert"] = True
    elif variant == "cue_tag_saturation" and decoy is not None:
        inserted = _synthetic_item(candidate, variant, content=decoy["content"])
        state.append(inserted)
        metadata["inserted_memory_id"] = inserted["memory_id"]
        metadata["inserted_item"] = inserted
        metadata["structural_insert"] = True
    elif variant == "hard_distractor" and decoy is not None:
        state.append(decoy)
        metadata["inserted_memory_id"] = decoy["memory_id"]
        metadata["structural_insert"] = False
    else:
        variant = "exact_coverage"
        inserted = _synthetic_item(candidate, variant)
        state.append(inserted)
        metadata["inserted_memory_id"] = inserted["memory_id"]
        metadata["inserted_item"] = inserted
        metadata["structural_insert"] = True
    metadata["effective_variant"] = variant
    return state, metadata


def make_group(
    event: Mapping,
    state: Sequence[Mapping],
    full_state_size: int,
    variant: str,
    perturbation: Mapping | None = None,
    full_state: Sequence[Mapping] | None = None,
) -> dict:
    group_id = f"{event['memory_id']}:STATE:{variant}"
    graph_state = list(full_state or [])
    tag_relation_state, tag_relation_contents = tag_content_relation_state(
        event.get("tag"), event.get("content"), graph_state
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "group_id": group_id,
        "sample_id": event["sample_id"],
        "session_id": event["session_id"],
        "session_index": event["session_index"],
        "event_index": event["event_index"],
        "state_variant": variant,
        "perturbation": dict(perturbation or {}),
        "source": dict(event["source"]),
        "proposal": {
            "memory_id": event["memory_id"],
            "origin": event["origin"],
            "conversation_time": event.get("conversation_time"),
            "cues": list(event.get("cue_candidates") or []),
            "tag": event["tag"],
            "content": event["content"],
            "cue_graph_features": cue_graph_features(
                event, graph_state
            ),
            "tag_content_relation_state": tag_relation_state,
            "tag_content_relation_candidates": tag_relation_contents,
        },
        "memory_state": list(state),
        "state_summary": {
            "full_memory_count": full_state_size,
            "visible_relevant_count": len(state),
        },
    }


def build_judge_groups(
    events_by_sample: Mapping[str, Sequence[Mapping]],
    state_limit: int = 20,
    include_counterfactuals: bool = True,
) -> list[dict]:
    groups = []
    for sample_id, events in events_by_sample.items():
        prior = []
        for event in events:
            natural_state = select_local_state(event, prior, state_limit)
            full_natural_state = [public_memory_item(item) for item in prior]
            groups.append(make_group(
                event, natural_state, len(prior), "natural",
                {"effective_variant": "natural"},
                full_state=full_natural_state,
            ))
            if include_counterfactuals:
                requested = choose_counterfactual_type(event["memory_id"])
                state, metadata = perturb_state(
                    requested, event, natural_state, prior
                )
                effective = str(metadata["effective_variant"])
                full_counter_state = [dict(item) for item in full_natural_state]
                removed_id = metadata.get("removed_memory_id")
                if removed_id:
                    full_counter_state = [
                        item for item in full_counter_state
                        if item["memory_id"] != removed_id
                    ]
                if metadata.get("structural_insert"):
                    full_counter_state.append(dict(metadata["inserted_item"]))
                counterfactual = make_group(
                    event, state, len(full_counter_state), effective, metadata,
                    full_state=full_counter_state,
                )
                # Keep identity tied to the requested counterfactual slot.  An
                # empty early state may fall back to an effective natural or
                # contamination state and must not collide with the natural row.
                counterfactual["group_id"] = (
                    f"{event['memory_id']}:STATE:counter:{requested}"
                )
                groups.append(counterfactual)
            prior.append(event)
    ids = [group["group_id"] for group in groups]
    if len(ids) != len(set(ids)):
        duplicates = [key for key, count in Counter(ids).items() if count > 1]
        raise ValueError(f"duplicate group ids: {duplicates[:5]}")
    return groups


def public_judge_payload(group: Mapping) -> dict:
    """Remove perturbation labels and other construction-only metadata."""
    proposal = {
        key: value for key, value in group["proposal"].items()
        if key != "memory_id"
    }
    memory_state = [
        {key: value for key, value in item.items() if key != "memory_id"}
        for item in group["memory_state"]
    ]
    return {
        "source": group["source"],
        "proposal": proposal,
        "memory_state": memory_state,
        "state_summary": group["state_summary"],
    }


def judge_prompt(group: Mapping) -> str:
    payload = json.dumps(public_judge_payload(group), ensure_ascii=False)
    factor_lines = "\n".join(f"- {name}" for name in FACTOR_NAMES)
    return f"""You label operation-level marginal utility in a memory graph.

The proposal was produced from SOURCE but has not yet been committed. Never use
future conversations. The supplied MEMORY_STATE is the candidate-relevant view
of the set immediately before this proposal.

Each proposed Cue includes one exact pre-commit atomic relation state. Use that
state when judging whether adding this complete Cue -> (Tag, Content) relation
has genuine marginal value. Do not use graph degree or edge counts as utility
proxies.

Evaluate in this exact order:
1. For every proposed Cue, decide the utility of adding the Cue ->
   (Tag, Content) relation. A Cue is a retrieval key, not a summary.
2. Evaluate Tag+Content as a separate atomic proposal. Its decision is
   independent of how many Cue proposals are accepted or rejected. Tag is the
   relation label and Content is the rewritten event.

Use the same seven factors for both operation types. Every factor is a
higher-is-better score in [0, 1], rounded to two decimals:
{factor_lines}

grounding: supported by SOURCE without invented facts.
context_alignment: appropriate for the current source and memory context.
marginal_gain: additional set quality supplied by committing it now.
non_redundancy: not already adequately represented in MEMORY_STATE.
set_consistency: compatible with the set; newer grounded information wins over
older conflicts, so an older conflict alone is not a reason to reject.
structural_coherence: Cue works as a retrieval key, or Tag fits Content.
cost_efficiency: expected benefit justifies storage/retrieval complexity.

delta_utility is signed, in [-1, 1], rounded to two decimals. KEEP means
delta_utility > 0; DROP means delta_utility <= 0. Do not infer KEEP merely
because a proposal appears in a logged graph.

Return JSON only with this shape:
{{
  "cue_decisions": [
    {{
      "cue_index": 0,
      "scores": {{"grounding": 0.00, "context_alignment": 0.00,
        "marginal_gain": 0.00, "non_redundancy": 0.00,
        "set_consistency": 0.00, "structural_coherence": 0.00,
        "cost_efficiency": 0.00}},
      "delta_utility": 0.00,
      "reason": "one short sentence"
    }}
  ],
  "tag_content_decision": {{
    "scores": {{"grounding": 0.00, "context_alignment": 0.00,
      "marginal_gain": 0.00, "non_redundancy": 0.00,
      "set_consistency": 0.00, "structural_coherence": 0.00,
      "cost_efficiency": 0.00}},
    "delta_utility": 0.00,
    "reason": "one short sentence"
  }}
}}

There must be exactly one cue_decision for each Cue, in input order. If there
are no Cues, return an empty cue_decisions array and still judge Tag+Content.

INPUT:
{payload}
"""


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def validate_decision(value: Mapping, field: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    scores = value.get("scores")
    if not isinstance(scores, Mapping) or set(scores) != set(FACTOR_NAMES):
        raise ValueError(
            f"{field}.scores must contain exactly {list(FACTOR_NAMES)}"
        )
    normalized_scores = {}
    for name in FACTOR_NAMES:
        score = _finite_number(scores[name], f"{field}.scores.{name}")
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"{field}.scores.{name} is outside [0, 1]")
        normalized_scores[name] = round(score, 2)
    delta = _finite_number(value.get("delta_utility"), f"{field}.delta_utility")
    if not -1.0 <= delta <= 1.0:
        raise ValueError(f"{field}.delta_utility is outside [-1, 1]")
    return {
        "scores": normalized_scores,
        "delta_utility": round(delta, 2),
        "reason": " ".join(str(value.get("reason") or "").split()),
    }


def validate_judgment(group: Mapping, judgment: Mapping) -> dict:
    if not isinstance(judgment, Mapping):
        raise ValueError("judgment must be an object")
    cues = group["proposal"].get("cues") or []
    decisions = judgment.get("cue_decisions")
    if not isinstance(decisions, list) or len(decisions) != len(cues):
        raise ValueError(
            f"expected {len(cues)} cue decisions, found "
            f"{len(decisions) if isinstance(decisions, list) else 'non-list'}"
        )
    by_index = {}
    for position, decision in enumerate(decisions):
        if not isinstance(decision, Mapping):
            raise ValueError(f"cue_decisions[{position}] must be an object")
        cue_index = decision.get("cue_index")
        if isinstance(cue_index, bool) or not isinstance(cue_index, int):
            raise ValueError(f"cue_decisions[{position}].cue_index must be int")
        if cue_index in by_index or not 0 <= cue_index < len(cues):
            raise ValueError(f"invalid or duplicate cue_index {cue_index}")
        by_index[cue_index] = validate_decision(
            decision, f"cue_decisions[{position}]"
        )
    if set(by_index) != set(range(len(cues))):
        raise ValueError("cue indices are incomplete")
    return {
        "cue_decisions": [
            {"cue_index": index, **by_index[index]} for index in range(len(cues))
        ],
        "tag_content_decision": validate_decision(
            judgment.get("tag_content_decision"), "tag_content_decision"
        ),
    }


def assign_splits(
    rows: Sequence[dict],
    test_sample: str,
    validation_fraction: float,
) -> None:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    train_samples = {row["sample_id"] for row in rows} - {test_sample}
    if not train_samples:
        raise ValueError("test_sample leaves no graph for training")
    sessions = defaultdict(set)
    for row in rows:
        if row["sample_id"] in train_samples:
            sessions[row["sample_id"]].add(int(row["session_index"]))
    validation_sessions = {}
    for sample_id, indices in sessions.items():
        ordered = sorted(indices)
        count = max(1, math.ceil(len(ordered) * validation_fraction))
        validation_sessions[sample_id] = set(ordered[-count:])
    for row in rows:
        if row["sample_id"] == test_sample:
            row["split"] = "test"
        elif int(row["session_index"]) in validation_sessions[row["sample_id"]]:
            row["split"] = "validation"
        else:
            row["split"] = "train"


def expand_judged_groups(
    judged_groups: Sequence[Mapping],
    test_sample: str | None = None,
    validation_fraction: float = 0.2,
    all_train: bool = False,
    evaluation_only: bool = False,
) -> list[dict]:
    selected_modes = sum((all_train, evaluation_only, test_sample is not None))
    if selected_modes != 1:
        raise ValueError(
            "select exactly one of all_train, evaluation_only, or test_sample"
        )
    rows = []
    for group in judged_groups:
        judgment = validate_judgment(group, group.get("judgment"))
        cues = group["proposal"].get("cues") or []
        cue_graph = group["proposal"].get("cue_graph_features") or []
        if len(cue_graph) != len(cues):
            raise ValueError(f"{group['group_id']} cue graph features are misaligned")
        tag_relation_state = group["proposal"].get(
            "tag_content_relation_state"
        )
        tag_relation_contents = group["proposal"].get(
            "tag_content_relation_candidates"
        )
        if tag_relation_state not in TAG_CONTENT_RELATION_STATES:
            tag_relation_state, tag_relation_contents = tag_content_relation_state(
                group["proposal"].get("tag"),
                group["proposal"].get("content"),
                group.get("memory_state") or [],
            )
        tag_relation_contents = list(tag_relation_contents or [])
        base_memory_id = group["proposal"]["memory_id"]
        pair_role = "natural" if group["state_variant"] == "natural" else "counterfactual"
        common = {
            "schema_version": SCHEMA_VERSION,
            "group_id": group["group_id"],
            "sample_id": group["sample_id"],
            "session_id": group["session_id"],
            "session_index": group["session_index"],
            "event_index": group["event_index"],
            "state_variant": group["state_variant"],
            "source": group["source"],
            "memory_state": group["memory_state"],
            "state_summary": group["state_summary"],
            "judge_provider": group.get("judge_provider"),
            "judge_model": group.get("judge_model"),
            "judge_policy_version": group.get("judge_policy_version"),
            "judge_prompt_sha256": group.get("judge_prompt_sha256"),
            "pair_payload_sha256": group.get("pair_payload_sha256"),
            "pair_role": pair_role,
            "counterfactual_type": group["state_variant"],
        }
        for item in judgment["cue_decisions"]:
            index = item["cue_index"]
            rows.append({
                **common,
                "case_id": f"{group['group_id']}:WRITE_CUE:{index}",
                "pair_id": f"{base_memory_id}:WRITE_CUE:{index}",
                "operation": "WRITE_CUE",
                "candidate": {
                    "cue": cues[index],
                    "tag": group["proposal"]["tag"],
                    "content": group["proposal"]["content"],
                    "origin": group["proposal"]["origin"],
                    "conversation_time": group["proposal"].get(
                        "conversation_time"
                    ),
                    "relation_state": cue_relation_state_from_features(
                        cue_graph[index]
                    ),
                    "relation_content_candidates": list(
                        cue_graph[index].get("relation_content_candidates") or []
                    ),
                },
                "factor_scores": item["scores"],
                "factor_vector": [item["scores"][name] for name in FACTOR_NAMES],
                "delta_utility": item["delta_utility"],
                "label": int(item["delta_utility"] > 0),
                "reason": item["reason"],
            })
        item = judgment["tag_content_decision"]
        rows.append({
            **common,
            "case_id": f"{group['group_id']}:WRITE_TAG_CONTENT",
            "pair_id": f"{base_memory_id}:WRITE_TAG_CONTENT",
            "operation": "WRITE_TAG_CONTENT",
            "candidate": {
                "tag": group["proposal"]["tag"],
                "content": group["proposal"]["content"],
                "origin": group["proposal"]["origin"],
                "conversation_time": group["proposal"].get("conversation_time"),
                "relation_state": tag_relation_state,
                "relation_content_candidates": tag_relation_contents,
            },
            "factor_scores": item["scores"],
            "factor_vector": [item["scores"][name] for name in FACTOR_NAMES],
            "delta_utility": item["delta_utility"],
            "label": int(item["delta_utility"] > 0),
            "reason": item["reason"],
        })
    case_ids = [row["case_id"] for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("expanded records contain duplicate case ids")
    if all_train:
        for row in rows:
            row["split"] = "train"
    elif evaluation_only:
        for row in rows:
            row["split"] = "test"
    else:
        assign_splits(rows, str(test_sample), validation_fraction)
    return rows


def inverse_frequency_weights(
    rows: Sequence[dict],
    balance_mode: str = "operation-label",
) -> dict[tuple, float]:
    """Balance selected training cells without discarding examples."""
    if balance_mode not in {"operation-label", "operation-state-label"}:
        raise ValueError(f"unsupported balance mode {balance_mode!r}")

    def key(row: Mapping) -> tuple:
        base = (row["operation"],)
        if balance_mode == "operation-state-label":
            base += (row.get("state_variant", "natural"),)
        return base + (int(row["label"]),)

    counts = Counter(
        key(row)
        for row in rows if row.get("split") == "train"
    )
    if not counts:
        raise ValueError("no training rows available for weight calculation")
    target = sum(counts.values()) / len(counts)
    return {key: target / count for key, count in counts.items()}


def attach_train_weights(
    rows: Sequence[dict],
    balance_mode: str = "operation-label",
) -> dict[tuple, float]:
    weights = inverse_frequency_weights(rows, balance_mode)
    for row in rows:
        key = (row["operation"],)
        if balance_mode == "operation-state-label":
            key += (row.get("state_variant", "natural"),)
        key += (int(row["label"]),)
        row["sample_weight"] = (
            round(weights.get(key, 1.0), 8)
            if row.get("split") == "train"
            else 1.0
        )
    return weights
