#!/bin/bash
# Full generations at 1024 with whole-object (off) and tiled (auto) decoders; one report.json per run with
# per-stage and per-phase (decode_shape, decode_tex, remesh) GPU peaks.
# usage: measure.sh OUTDIR IMAGEDIR [launcher args...]   e.g. measure.sh out imgs /workspace/bin/capped.py
OUT=$1; IMG=$2; shift 2
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"
for img in ${IMAGES:-bonsai bowl_durankulak birdcage}; do
  for mode in ${MODES:-auto off}; do
    o="$OUT/$img-$mode"; mkdir -p "$o"
    start=$(date +%s)
    TRELLIS_DECODE_TILES=$mode python "$@" "$REPO/generate.py" "$IMG/$img.jpg" "$o/output.glb" --pipeline 1024 \
      --seed 42 --report "$o/report.json" > "$o/gen.log" 2>&1
    echo "$img $mode rc=$? $(( $(date +%s) - start ))s" | tee -a "$OUT/summary.txt"
  done
done
