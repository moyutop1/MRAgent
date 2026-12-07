import re
from collections import defaultdict


ATOMIC_ORIGIN_RE = re.compile(r"D\d+:\d+")
MALFORMED_ORIGIN_RE = re.compile(r"D:(\d+):(\d+)")


def parse_origins(value):
    """Return atomic provenance IDs while preserving composite evidence."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    origins = []
    for item in values:
        text = MALFORMED_ORIGIN_RE.sub(r"D\1:\2", str(item))
        origins.extend(ATOMIC_ORIGIN_RE.findall(text))
    return list(dict.fromkeys(origins))


def evidence_units(evidence):
    units = []
    invalid = []
    for index, raw_value in enumerate(evidence or []):
        origins = parse_origins(raw_value)
        if not origins:
            invalid.append(str(raw_value))
            continue
        units.append({
            "unit_id": f"gold:{index}",
            "raw": str(raw_value),
            "origins": origins,
        })
    return units, invalid


def candidate_origins(candidate):
    return parse_origins(candidate.get("origins") or candidate.get("origin"))


def _unique_nonempty(values):
    return list(dict.fromkeys(
        str(value).strip() for value in values if str(value or "").strip()
    ))


def bundle_candidates(candidates):
    """Merge nodes with identical provenance without dropping source detail."""
    grouped = defaultdict(list)
    for candidate in candidates:
        origins = tuple(candidate_origins(candidate))
        if origins:
            grouped[origins].append(candidate)

    bundles = []
    for origins, nodes in grouped.items():
        contents = _unique_nonempty(node.get("content") for node in nodes)
        raw_contents = _unique_nonempty(node.get("raw_content") for node in nodes)
        routes = []
        seen_routes = set()
        for node in nodes:
            for route in node.get("routes") or [node.get("route")]:
                if not route:
                    continue
                marker = repr(sorted(route.items()))
                if marker not in seen_routes:
                    routes.append(route)
                    seen_routes.add(marker)
        bundles.append({
            "bundle_id": "origin:" + "+".join(origins),
            "node_id": "origin:" + "+".join(origins),
            "node_type": "origin_bundle",
            "origin": "; ".join(origins),
            "origins": list(origins),
            "node_ids": _unique_nonempty(node.get("node_id") for node in nodes),
            "node_types": _unique_nonempty(node.get("node_type") for node in nodes),
            "contents": contents,
            "raw_contents": raw_contents,
            "content": " ".join(contents),
            "raw_content": " ".join(raw_contents),
            "event_times": _unique_nonempty(node.get("event_time") for node in nodes),
            "conversation_times": _unique_nonempty(
                node.get("conversation_time") for node in nodes
            ),
            "routes": routes,
            "oracle_injected": False,
        })
    return bundles


def enrich_bundles_with_raw_sources(bundles, raw_records):
    """Attach the canonical source turns so a positive cannot lose answer detail."""
    for bundle in bundles:
        canonical = [
            raw_records[origin]["raw_content"]
            for origin in bundle.get("origins") or []
            if origin in raw_records
        ]
        raw_contents = _unique_nonempty(
            canonical + list(bundle.get("raw_contents") or [])
        )
        bundle["raw_contents"] = raw_contents
        bundle["raw_content"] = " ".join(raw_contents)
        if not bundle.get("content"):
            bundle["content"] = bundle["raw_content"]
    return bundles


def raw_origin_records(sample):
    records = {}
    conversation = sample.get("conversation") or {}
    for key, turns in conversation.items():
        match = re.fullmatch(r"session_(\d+)", key)
        if not match or not isinstance(turns, list):
            continue
        conversation_time = conversation.get(f"{key}_date_time")
        for turn in turns:
            origin = str(turn.get("dia_id") or "").strip()
            if not ATOMIC_ORIGIN_RE.fullmatch(origin):
                continue
            text = str(turn.get("text") or "").strip()
            caption = str(turn.get("blip_caption") or "").strip()
            if caption:
                text = f"{text} Shared image: {caption}"
            speaker = str(turn.get("speaker") or "UNKNOWN").strip()
            records[origin] = {
                "origin": origin,
                "raw_content": f"{speaker}: {text}",
                "conversation_time": conversation_time,
            }
    return records


def inject_missing_gold_bundles(bundles, gold_origins, raw_records):
    covered = {
        origin for bundle in bundles for origin in bundle.get("origins") or []
    }
    injected = []
    for origin in gold_origins:
        if origin in covered:
            continue
        raw = raw_records.get(origin)
        if not raw:
            continue
        bundle = {
            "bundle_id": f"origin:{origin}",
            "node_id": f"origin:{origin}",
            "node_type": "oracle_raw_evidence",
            "origin": origin,
            "origins": [origin],
            "node_ids": [f"{origin}:oracle-raw"],
            "node_types": ["oracle_raw_evidence"],
            "contents": [raw["raw_content"]],
            "raw_contents": [raw["raw_content"]],
            "content": raw["raw_content"],
            "raw_content": raw["raw_content"],
            "event_times": [],
            "conversation_times": _unique_nonempty([
                raw.get("conversation_time")
            ]),
            "routes": [{"type": "oracle_gold_injection"}],
            "oracle_injected": True,
        }
        bundles.append(bundle)
        injected.append(bundle)
        covered.add(origin)
    return injected


def bundle_text(bundle):
    rewritten = " | ".join(bundle.get("contents") or [])
    source = " | ".join(bundle.get("raw_contents") or [])
    return (
        f"origins: {', '.join(bundle.get('origins') or [])}; "
        f"rewritten facts: {rewritten or 'none'}; raw source: {source or 'none'}"
    )


def bundle_display(bundle, max_chars=1600):
    content = str(bundle.get("content") or "")
    raw_content = str(bundle.get("raw_content") or "")
    return {
        "bundle_id": bundle["bundle_id"],
        "origins": bundle.get("origins") or [],
        "content": content[:max_chars],
        "raw_content": raw_content[:max_chars],
        "oracle_injected": bool(bundle.get("oracle_injected")),
    }
