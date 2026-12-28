#!/usr/bin/env bash
# Run from the Git checkout. Only the labeled data file is transferred separately.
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
  A|B|C)
    ROOT="result/utility/retrieve_v1_4_$ARM"
    EXTRA=(--v14 "$ARM")
    ARM=rewrite
    if [[ "$HOLDOUT" != conv-47 ]]; then
      echo "v1.4 requires HOLDOUT=conv-47" >&2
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
  *) echo "Expected baseline, history, resample, rewrite, A, B or C" >&2; exit 2 ;;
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
    print("Best internal epoch", json.loads((out/"validation_metrics.json").read_text())["epoch"])
print("Download", archive)
print("Keep checkpoint on AutoDL in", out)
PY
