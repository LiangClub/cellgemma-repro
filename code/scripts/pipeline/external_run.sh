#!/usr/bin/env bash
# External-cohort two-route evaluation: generation + decoding.
# Runs inside the `cellgemma` container from /work. Idempotent (skips finished
# files), so it is safe to re-run after an interruption.
#
# Order of operations is deliberate:
#   1. gse343205 (129 samples, M=1)  ~1.6 h at 45 s/file
#   2. gse207422 (24 samples, M=1)   ~18 min  (extra check, do not skip)
#   3. external_eval for both cohorts, both routes, --n-shuffle 200
# scRNA is deliberately NOT generated (see docs/96a §5: 0 pre-treatment samples
# with a positive label => nothing to evaluate).
set -euo pipefail
cd /work
export PYTHONPATH=/work/code

OUT=runs/final/external
LOG=$OUT/run.log
mkdir -p "$OUT"

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== external run start; marker=$(test -f runs/final/gen_b_hold/_DONE && echo yes || echo NO) ==="

# --- guard: never start while the B track is still writing -------------------
if [ ! -f runs/final/gen_b_hold/_DONE ]; then
  say "REFUSING to start: runs/final/gen_b_hold/_DONE is missing (B track still running)."
  exit 3
fi
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
if [ "${UTIL:-100}" -gt 5 ] 2>/dev/null; then
  say "REFUSING to start: GPU util ${UTIL}% -- something else is still using the GPU."
  exit 4
fi

# --- 1+2: generation ---------------------------------------------------------
for COHORT in gse343205 gse207422; do
  say "--- gen $COHORT (M=1) ---"
  python code/scripts/pipeline/external_gen.py \
    --cohort "$COHORT" \
    --out "$OUT/$COHORT" \
    --samples 1 \
    --max-new-tokens 8192 \
    --batch 4 \
    --seed 0 2>&1 | tee -a "$LOG"
  say "--- gen $COHORT done: $(ls "$OUT/$COHORT" | wc -l) files ---"
done

# --- 3: decoding -------------------------------------------------------------
for COHORT in gse343205 gse207422; do
  say "--- eval $COHORT (R1 all official decoders + R2 final_a) ---"
  python code/scripts/pipeline/external_eval.py \
    --cohort "$COHORT" \
    --gen-dir "$OUT/$COHORT" \
    --r1-dirs model/decoders \
    --r2-dirs model/decoders_local/final_a \
    --r1-primary k562 \
    --n-shuffle 200 \
    --xbase-modes prior_add,sample \
    --report-unclamped \
    --out-r1 "reports/route1_external_${COHORT}.json" \
    --out-r2 "reports/route2_external_${COHORT}.json" 2>&1 | tee -a "$LOG"
done

say "=== external run complete ==="
