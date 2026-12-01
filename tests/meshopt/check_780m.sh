#!/bin/bash
# Branch meshopt-lowbudget on an AMD GPU (written for the Radeon 780M): one low-budget export, and a 200k export
# that must be byte-identical to the same export made by the main checkout.
#
#   bash tests/meshopt/check_780m.sh MAIN_CHECKOUT IMAGE OUT_DIR [PIPELINE]
#
# Both checkouts must be set up (setup.sh). Generation runs once (this checkout, up to the VAE decoders,
# tests/tiling/dump_latents.py); the decoded mesh is cached next to the latents, so every export below starts
# from exactly the same input. Each export runs with the Python environment of its own checkout.
#   1. main checkout, 200k                    -> main_200k.glb
#   2. this checkout, 200k (auto = CuMesh)     -> branch_200k.glb   (md5 must equal 1.)
#   3. this checkout, 20k, auto (= meshopt)    -> branch_20k_meshopt.glb
#   4. this checkout, 20k, CuMesh forced       -> branch_20k_cumesh.glb (the same budget as before this branch)
# OUT_DIR/*.json: time, GPU peaks and RAM per stage, GLB md5. Summary in OUT_DIR/summary.txt.
set -u
BR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAIN="$(cd "$1" && pwd)"; IMAGE="$2"; OUT="$3"; PIPE="${4:-512}"
mkdir -p "$OUT"
run() {  # checkout, args...
  local ck="$1"; shift
  ( cd "$ck" && source env.sh > /dev/null && "$ck/.venv/bin/python" "$@" )
}
LAT="$OUT/latents_$PIPE.pt"
[ -f "$LAT" ] || run "$BR" tests/tiling/dump_latents.py "$IMAGE" "$LAT" --pipeline "$PIPE" --seed 42 > "$OUT/dump.log" 2>&1 \
  || { echo "dump_latents failed (see $OUT/dump.log)"; exit 1; }
run "$MAIN" tests/memory/export_check.py "$LAT" "$OUT" --label main_200k --decimation 200000 > "$OUT/main_200k.log" 2>&1
run "$BR" tests/memory/export_check.py "$LAT" "$OUT" --label branch_200k --decimation 200000 > "$OUT/branch_200k.log" 2>&1
run "$BR" tests/memory/export_check.py "$LAT" "$OUT" --label branch_20k_meshopt --decimation 20000 > "$OUT/branch_20k_meshopt.log" 2>&1
run "$BR" tests/memory/export_check.py "$LAT" "$OUT" --label branch_20k_cumesh --decimation 20000 --simplifier cumesh > "$OUT/branch_20k_cumesh.log" 2>&1
"$BR/.venv/bin/python" - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
r = {n: json.loads((out / f"{n}.json").read_text()) for n in ("main_200k", "branch_200k", "branch_20k_meshopt", "branch_20k_cumesh")
     if (out / f"{n}.json").exists()}
for n, x in r.items():
    st = next((s for s in x["stages"] if s["stage"] == "export_glb"), {})
    print(f"{n:20s} ok={x['ok']} {x['seconds']:6.1f} s  GPU peak {st.get('peak_alloc_gib')} GiB  "
          f"RAM {st.get('max_rss_gib')} GiB  md5 {x['glb_md5']}")
md5 = [r.get(n, {}).get("glb_md5") for n in ("main_200k", "branch_200k")]
same = md5[0] is not None and md5[0] == md5[1]
print("200k byte-identical to main:", "YES" if same else "NO")
PY
