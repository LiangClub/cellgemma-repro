#!/usr/bin/env bash
# External-cohort two-route evaluation: generation + decoding (GPU step).
# Runs inside the `cellgemma` container from /work. Idempotent (external_gen skips
# already-finished files), so it is safe to re-run after an interruption.
#
# 2026-12-08 20:55 lead ruling: only GSE207422 (24 samples, M=1, ~1 h at 2.5 min/file)
# is approved once the B track finishes; GSE343205 (129 samples, ~5.4 h) is NOT run
# because the CPU side already shows a significantly negative result for that cohort.
#   COHORTS=gse207422        <- default
#   COHORTS="gse207422 gse343205"   <- only with a fresh, explicit approval from lead
# scRNA is never generated (docs/96a §5: 2 pre-treatment samples, 0 MPR positives).
set -euo pipefail
cd /work
export PYTHONPATH=/work/code

COHORTS=${COHORTS:-gse207422}
OUT=runs/final/external
LOG=$OUT/run.log
mkdir -p "$OUT"

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== external run start; cohorts=[$COHORTS]; marker=$(test -f runs/final/gen_b_hold/_DONE && echo yes || echo NO) ==="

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

# --- 1: generation -----------------------------------------------------------
for COHORT in $COHORTS; do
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

# --- 2: decoding -------------------------------------------------------------
for COHORT in $COHORTS; do
  say "--- eval $COHORT (R1 all official decoders + R2 final_a) ---"
  # --pairs must be the 82-condition file: cohort_hold15.npz + the default patient
  # exclusion leaves 0 conditions and silently makes prior_add == sample.
  python code/scripts/pipeline/external_eval.py \
    --cohort "$COHORT" \
    --gen-dir "$OUT/$COHORT" \
    --pairs datasets/atlas-zuominglei/pairs/cohort_pairs.npz \
    --exclude-patients P12,P13,P16 \
    --r1-dirs model/decoders \
    --r2-dirs model/decoders_local/final_a \
    --r1-primary k562 \
    --n-shuffle 200 \
    --xbase-modes prior_add,sample \
    --report-unclamped \
    --out-r1 "reports/route1_external_${COHORT}.json" \
    --out-r2 "reports/route2_external_${COHORT}.json" \
    --out-cross "reports/cross_external_${COHORT}.json" 2>&1 | tee -a "$LOG"
done

say "=== external run complete: $(ls reports/route1_external_*.json 2>/dev/null | tr '\n' ' ') ==="
