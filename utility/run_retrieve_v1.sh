#!/usr/bin/env bash
# Run from the Git checkout. v1.4 and v1.5 also use the local review index.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHON=${PYTHON:-/root/miniconda3/envs/mra/bin/python}
SEED=${SEED:-7}
BATCH_SIZE=${BATCH_SIZE:-60}
EMBED_BATCH_SIZE=${EMBED_BATCH_SIZE:-128}
HOLDOUT=${HOLDOUT:-conv-47}
ARM=${1:-baseline}
EXTRA=()
case "$ARM" in
  A|B|C|v15)
    if [[ "$ARM" == v15 ]]; then
      ROOT=result/utility/retrieve_v1_5
      EXTRA=(--v15)
    else
      ROOT="result/utility/retrieve_v1_4_$ARM"
      EXTRA=(--v14 "$ARM")
    fi
    ARM=rewrite
    if [[ "$HOLDOUT" != conv-47 ]]; then
      echo "v1.4/v1.5 require HOLDOUT=conv-47" >&2
      exit 2
    fi ;;
  baseline) ROOT=result/utility/retrieve_v1_1 ;;
  history|resample|rewrite)
    ROOT="result/utility/retrieve_v1_2_1_$ARM"
    if [[ "$ARM" == rewrite ]]; then
      ROOT=result/utility/retrieve_v1_3_rewrite
    fi
    if [[ "$HOLDOUT" != conv-47 ]]; then
      echo "Balanced arms require HOLDOUT=conv-47" >&2
      exit 2
    fi ;;
  *) echo "Expected baseline, history, resample, rewrite, A, B, C or v15" >&2; exit 2 ;;
esac
if [[ "$HOLDOUT" == none && -z "${EPOCHS:-}" ]]; then
  echo "Set EPOCHS to the frozen epoch for the full-data refit" >&2
  exit 2
fi
EPOCHS=${EPOCHS:-16}
NAME="${HOLDOUT}_seed${SEED}"
OUT="$ROOT/$NAME"
mkdir -p "$ROOT"
if [[ -e "$OUT" ]]; then
  echo "Run already exists at $OUT. Use a fresh folder." >&2
  exit 2
fi
"$PYTHON" -u - <<'PY'
import torch
from utility.audit_retrieve_recall import SNAPSHOT
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable in this Python environment")
if not (SNAPSHOT / "config.json").is_file():
    raise SystemExit(f"Missing BGE snapshot {SNAPSHOT}")
print("GPU", torch.cuda.get_device_name(0), "BGE", SNAPSHOT)
PY
"$PYTHON" -u -m utility.train_retrieve_v1 \
  --arm "$ARM" "${EXTRA[@]}" --seed "$SEED" --epochs "$EPOCHS" --holdout "$HOLDOUT" --output "$OUT" \
  --batch-size "$BATCH_SIZE" --embed-batch-size "$EMBED_BATCH_SIZE" \
  --hidden-dim 384 --heads 6 --lr 0.0001 2>&1 | tee "$ROOT/$NAME.log"
"$PYTHON" - "$OUT" "$ROOT/$NAME.log" <<'PY'
import json, sys, zipfile
from pathlib import Path
out, log = map(Path, sys.argv[1:])
archive = out.with_suffix(".results.zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for f in [log, *sorted(out.glob("*.json*"))]:
        z.write(f, f.name)
if (out/"validation_metrics.json").exists():
    metrics = json.loads((out/"validation_metrics.json").read_text())
    print("Best internal epoch", metrics["epoch"])
    if metrics.get("v15"):
        print("Four slices passed", metrics["slice_checks_pass"],
              "consecutive passes (up to 3)", metrics["selection"]["consecutive_passes"])
print("Download", archive)
print("Keep checkpoint on AutoDL in", out)
PY
