#!/usr/bin/env bash
# Emit the interop reference run: computed metrics over Inv-Man-Intake's FRTIB C Fund returns.
# Usage: bash scripts/emit_reference_run.sh <out>
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: bash scripts/emit_reference_run.sh <out>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"
PYTHON="${PYTHON:-python}"
INPUT="$ROOT/tests/fixtures/upstream/inv-man-intake-real-documents-returns/facts.json"

mkdir -p "$OUT/inputs"
cp "$INPUT" "$OUT/inputs/returns-facts.json"
now_ms() { "$PYTHON" -c 'import time; print(time.monotonic_ns() // 1000000)'; }
START_MS="$(now_ms)"
"$PYTHON" -m trend_analysis.io.fact_set_metrics "$OUT/inputs/returns-facts.json" --out "$OUT"
END_MS="$(now_ms)"
"$PYTHON" "$ROOT/scripts/write_reference_envelope.py" "$OUT" --wall-ms "$((END_MS - START_MS))"
