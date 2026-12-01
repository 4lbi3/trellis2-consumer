#!/bin/bash
# Staged mode on one device (written for the Radeon 780M on Linux and the 6 GB RTX 3060 Laptop under WSL2):
#   1. normal mode vs staged TRELLIS.2 (background -> shape -> native texture): GLBs byte-identical;
#   2. the texture stage on an external mesh (trellis2_mesh): time, device peak, RSS;
#   3. optional: photo reprojection with face landmarks on that result (needs tools/setup_landmarks.sh).
#
#   bash tests/stages/check_device.sh IMAGE OUT_DIR [MESH.glb MESH_IMAGE] [--landmarks]
#
# IMAGE: any object photo for step 1 (512, 200k faces, texture 1024). MESH.glb + MESH_IMAGE: an external mesh and
# the photo it was made from for step 2 (200k faces, texture 2048, latent 1024). OUT_DIR/summary.txt has the results.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE="$1"; OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; MESH="${3:-}"; MESH_IMAGE="${4:-}"; LM="${5:-}"
cd "$REPO" && source env.sh > /dev/null
python tests/stages/native_equivalence.py "$IMAGE" "$OUT/equivalence_512" --pipeline 512 > "$OUT/equivalence_512.log" 2>&1
echo "equivalence 512: $(tail -1 "$OUT/equivalence_512.log")" | tee "$OUT/summary.txt"
if [ -n "$MESH" ]; then
  echo "external $MESH_IMAGE $MESH" > "$OUT/cases.txt"
  extra=(); [ "$LM" = "--landmarks" ] && extra=(--reproject --landmarks)
  python tests/stages/run_cases.py "$OUT/cases.txt" "$OUT/external" "${extra[@]}" > "$OUT/external.log" 2>&1
  echo "external mesh: $(grep '^{' "$OUT/external.log" | tail -1)" | tee -a "$OUT/summary.txt"
fi
