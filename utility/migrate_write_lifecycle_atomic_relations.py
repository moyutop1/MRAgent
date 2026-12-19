"""Migrate finalized WRITE JSONL to independent atomic relation features."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Mapping

from utility.write_lifecycle_data import (
    SCHEMA_VERSION,
    cue_relation_state,
    content_relation_state,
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
        relation_state, _ = cue_relation_state(
            candidate.get("cue"), candidate.get("tag"),
            candidate.get("content"), memory_state,
        )
    elif operation in {"WRITE_CONTENT", "WRITE_TAG_CONTENT"}:
        relation_state, _ = content_relation_state(
            candidate.get("tag"), candidate.get("content"), memory_state
        )
        migrated["operation"] = "WRITE_CONTENT"
        if migrated.get("case_id"):
            migrated["case_id"] = str(migrated["case_id"]).replace(
                "WRITE_TAG_CONTENT", "WRITE_CONTENT"
            )
        if migrated.get("pair_id"):
            migrated["pair_id"] = str(migrated["pair_id"]).replace(
                "WRITE_TAG_CONTENT", "WRITE_CONTENT"
            )
    else:
        raise ValueError(f"unsupported operation {operation!r}")

    migrated["schema_version"] = SCHEMA_VERSION
    migrated["candidate"] = base
    migrated["auxiliary_targets"] = {"relation_state": relation_state}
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
