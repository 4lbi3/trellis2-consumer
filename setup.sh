#!/usr/bin/env bash
# Rebuilds the TRELLIS.2 environment for AMD GPUs from scratch (ROCm from pip, no sudo).
# Idempotent: safe to re-run; skips what is already done.
#
# Usage:  GPU_ARCH=gfx1103 ./setup.sh
# Needs: git, uv (https://docs.astral.sh/uv/), gcc/g++, access to /dev/kfd and /dev/dri (render group).
# Then:  source env.sh && python download_models.py --pipelines 512   (DINOv3 needs `hf auth login`)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ARCH="${GPU_ARCH:-gfx1103}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
ROCM_INDEX="https://stable.repo.amd.com/rocm/whl-next/"
TORCH_PIN="2.15.0+rocm10.2.0"
TORCHVISION_PIN="0.29.2+rocm10.2.0"
ROCM_PIN="10.2.0"
SRC="$ROOT/third_party"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

# Pinned sources: name | url | commit | patch prefix
SOURCES=(
  "TRELLIS.2|https://github.com/microsoft/TRELLIS.2.git|75fbf0183001ed9876c8dbb35de6b68552ee08bd|trellis2-"
  "CuMesh|https://github.com/JeffreyXiang/CuMesh.git|12289e1062f0603f2f0d0771b02e1395d247f26f|cumesh-"
  "FlexGEMM|https://github.com/JeffreyXiang/FlexGEMM.git|6dd94a859c26ee8246888502eada3dd8ad85532e|flexgemm-"
)
UTILS3D="git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

step() { echo; echo "==> $*"; }

step "venv Python $PYTHON_VERSION in $VENV"
[ -x "$PY" ] || uv venv -q -p "$PYTHON_VERSION" "$VENV"

step "PyTorch $TORCH_PIN + ROCm SDK $ROCM_PIN for $GPU_ARCH"
uv pip install -q -p "$PY" --index-url "$ROCM_INDEX" --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch[device-$GPU_ARCH]==$TORCH_PIN" "torchvision[device-$GPU_ARCH]==$TORCHVISION_PIN" \
  "rocm[libraries,devel,device-$GPU_ARCH]==$ROCM_PIN"
"$VENV/bin/rocm-sdk" init >/dev/null

step "Python dependencies (locked versions)"
uv pip install -q -p "$PY" -r "$ROOT/requirements-lock.txt"
uv pip install -q -p "$PY" --no-deps "$UTILS3D"   # --no-deps: keeps plyfile (GPL) out

step "sources at pinned commits + patches"
mkdir -p "$SRC"
for spec in "${SOURCES[@]}"; do
  IFS='|' read -r name url commit prefix <<< "$spec"
  dir="$SRC/$name"
  if [ ! -d "$dir/.git" ]; then
    git clone -q "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]; then
    git -C "$dir" checkout -q "$commit"
  fi
  git -C "$dir" submodule update -q --init --recursive
  for p in "$ROOT"/patches/"$prefix"*.patch; do
    if git -C "$dir" apply --reverse --check "$p" 2>/dev/null; then
      echo "   already applied: $(basename "$p")"
    else
      git -C "$dir" apply "$p" && echo "   applied: $(basename "$p")"
    fi
  done
done

step "building HIP extensions for $GPU_ARCH (a few minutes)"
# shellcheck disable=SC1091
GPU_ARCH="$GPU_ARCH" source "$ROOT/env.sh"
export GPU_ARCHS="$GPU_ARCH"
for name in CuMesh FlexGEMM TRELLIS.2/o-voxel; do
  echo "   $name"
  rm -rf "$SRC/$name/build" "$SRC/$name"/*.egg-info
  uv pip install -q -p "$PY" --no-build-isolation --reinstall --no-deps --no-cache "$SRC/$name"
done

step "import paths (nvdiffrast/BVH/streaming shims + TRELLIS.2)"
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n' "$ROOT/shims" "$SRC/TRELLIS.2" > "$SITE/trellis2_rocm.pth"

step "check"
"$PY" - <<'EOF'
import importlib.util, sys
import torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).gcnArchName)
import cumesh, flex_gemm, o_voxel, o_voxel.postprocess, utils3d
from trellis2.pipelines import Trellis2ImageTo3DPipeline
assert importlib.util.find_spec("cumesh._cubvh") is None, "cubvh must not be built"
assert cumesh.cuBVH.__name__ == "IglBVH"
bad = [m for m in ("plyfile", "easydict") if m in sys.modules]
assert not bad, f"copyleft modules loaded: {bad}"
print("OK: extensions import, cubvh absent, no copyleft module loaded")
EOF
echo
echo "Done. Next steps:"
echo "  source $ROOT/env.sh"
echo "  python $ROOT/download_models.py --pipelines 512        # add 1024 / 1024_cascade if needed"
echo "  python $ROOT/generate.py IMAGE.png OUT.glb"
echo "  python $ROOT/app.py                     # web UI on http://127.0.0.1:7860"
