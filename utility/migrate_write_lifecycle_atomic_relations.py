"""Migrate finalized WRITE JSONL to independent atomic relation features."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Mapping

from utility.write_lifecycle_data import (
    CUE_RELATION_STATES,
    SCHEMA_VERSION,
    TAG_CONTENT_RELATION_STATES,
    cue_relation_state,
    cue_relation_state_from_features,
    tag_content_relation_state,
)


def migrate_row(row: Mapping) -> dict:
    migrated = dict(row)
    candidate = dict(row.get("candidate") or {})
    memory_state = row.get("memory_state") or []
    operation = row.get("operation")
    base = {
        key: candidate.get(key)
        for key in ("tag", "content", "origin", "conversation_time")
    }
    if operation == "WRITE_CUE":
        base["cue"] = candidate.get("cue")
        relation_state = candidate.get("relation_state")
        relation_contents = candidate.get("relation_content_candidates")
        if relation_state not in CUE_RELATION_STATES:
            legacy = candidate.get("graph_features") or {}
            if legacy:
                relation_state = cue_relation_state_from_features(legacy)
            else:
                relation_state, relation_contents = cue_relation_state(
                    candidate.get("cue"), candidate.get("tag"),
                    candidate.get("content"), memory_state,
                )
        _, visible_contents = cue_relation_state(
            candidate.get("cue"), candidate.get("tag"),
            candidate.get("content"), memory_state,
        )
        relation_contents = list(relation_contents or visible_contents)
        if relation_state == "EXACT_CUE_TAG_CONTENT" and not relation_contents:
            relation_contents = [str(candidate.get("content") or "")]
    elif operation == "WRITE_TAG_CONTENT":
        relation_state = candidate.get("relation_state")
        relation_contents = candidate.get("relation_content_candidates")
        if relation_state not in TAG_CONTENT_RELATION_STATES:
            relation_state, relation_contents = tag_content_relation_state(
                candidate.get("tag"), candidate.get("content"), memory_state
            )
            if candidate.get("tag_content_exact_exists"):
                relation_state = "EXACT_TAG_CONTENT"
        relation_contents = list(relation_contents or [])
        if relation_state == "EXACT_TAG_CONTENT" and not relation_contents:
            relation_contents = [str(candidate.get("content") or "")]
    else:
        raise ValueError(f"unsupported operation {operation!r}")

    base["relation_state"] = relation_state
    base["relation_content_candidates"] = list(dict.fromkeys(
        " ".join(str(value or "").split())
        for value in relation_contents
        if str(value or "").strip()
    ))
    migrated["schema_version"] = SCHEMA_VERSION
    migrated["candidate"] = base
    return migrated


def migrate_file(path: Path) -> tuple[int, int]:
    temporary = path.with_name(path.name + ".atomic-migration.tmp")
    if temporary.exists():
        raise ValueError(f"temporary migration file already exists: {temporary}")
    rows = 0
    changed = 0
    try:
        with path.open(encoding="utf-8-sig") as source, temporary.open(
            "w", encoding="utf-8"
        ) as target:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    migrated = migrate_row(row)
                except Exception as exc:
                    raise ValueError(
                        f"{path}:{line_number}: {type(exc).__name__}: {exc}"
                    ) from exc
                rows += 1
                changed += int(migrated != row)
                target.write(json.dumps(migrated, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return rows, changed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate finalized WRITE JSONL files in place to atomic relations."
    )
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.paths:
        rows, changed = migrate_file(path)
        print(f"migrated: {path} rows={rows} changed={changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
