#!/usr/bin/env bash
# Rebuilds the TRELLIS.2 environment from scratch, for AMD (ROCm from pip, no sudo) or NVIDIA (CUDA).
# Idempotent: safe to re-run; skips what is already done.
#
# Usage:  ./setup.sh                      (backend detected: NVIDIA if nvidia-smi works, else ROCm)
#         BACKEND=rocm GPU_ARCH=gfx1103 ./setup.sh
#         BACKEND=cuda ./setup.sh         (CUDA_HOME defaults to /usr/local/cuda; arch from nvidia-smi)
# Needs: git, uv (https://docs.astral.sh/uv/), gcc/g++.
#   ROCm: access to /dev/kfd and /dev/dri (render group).
#   CUDA: NVIDIA driver and a CUDA 12.x toolkit with nvcc (12.4 matches the pinned PyTorch build);
#         also works under WSL2.
# Then:  source env.sh && python download_models.py --pipelines 512   (DINOv3 needs `hf auth login`)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${BACKEND:-}" ]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then BACKEND=cuda; else BACKEND=rocm; fi
fi
export BACKEND
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
case "$BACKEND" in
  rocm)
    GPU_ARCH="${GPU_ARCH:-gfx1103}"
    ROCM_INDEX="https://stable.repo.amd.com/rocm/whl-next/"
    TORCH_PIN="2.15.0+rocm10.2.0"
    TORCHVISION_PIN="0.29.2+rocm10.2.0"
    ROCM_PIN="10.2.0"
    ;;
  cuda)
    # Same PyTorch/CUDA pair as upstream TRELLIS.2; nvcc of the toolkit must have the same major version
    CUDA_INDEX="https://download.pytorch.org/whl/cu124"
    TORCH_PIN="2.6.0+cu124"
    TORCHVISION_PIN="0.21.0+cu124"
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    [ -x "$CUDA_HOME/bin/nvcc" ] || { echo "nvcc not found in $CUDA_HOME/bin: install a CUDA 12.x toolkit or set CUDA_HOME" >&2; exit 1; }
    GPU_ARCH="${GPU_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')}"
    ;;
  *) echo "BACKEND must be rocm or cuda" >&2; exit 1 ;;
esac
SRC="$ROOT/third_party"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

# Pinned sources: name | url | commit | patch prefix
SOURCES=(
  "TRELLIS.2|https://github.com/microsoft/TRELLIS.2.git|75fbf0183001ed9876c8dbb35de6b68552ee08bd|trellis2-"
  "CuMesh|https://github.com/JeffreyXiang/CuMesh.git|12289e1062f0603f2f0d0771b02e1395d247f26f|cumesh-"
  "FlexGEMM|https://github.com/JeffreyXiang/FlexGEMM.git|6dd94a859c26ee8246888502eada3dd8ad85532e|flexgemm-"
  # MIT cubvh (GPU BVH for the export; its NVIDIA research-only code was replaced in PR #34, ROCm port)
  "cubvh|https://github.com/ashawkey/cubvh.git|de1badf89b54975d407c42a02a47d41fa149e486|cubvh-"
)
UTILS3D="git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

step() { echo; echo "==> $*"; }

step "venv Python $PYTHON_VERSION in $VENV"
[ -x "$PY" ] || uv venv -q -p "$PYTHON_VERSION" "$VENV"
if [ -f "$VENV/trellis2-backend" ] && [ "$(cat "$VENV/trellis2-backend")" != "$BACKEND" ]; then
  echo "$VENV was set up for $(cat "$VENV/trellis2-backend"); remove it to switch to $BACKEND" >&2; exit 1
fi
echo "$BACKEND" > "$VENV/trellis2-backend"

if [ "$BACKEND" = rocm ]; then
  step "PyTorch $TORCH_PIN + ROCm SDK $ROCM_PIN for $GPU_ARCH"
  uv pip install -q -p "$PY" --index-url "$ROCM_INDEX" --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    "torch[device-$GPU_ARCH]==$TORCH_PIN" "torchvision[device-$GPU_ARCH]==$TORCHVISION_PIN" \
    "rocm[libraries,devel,device-$GPU_ARCH]==$ROCM_PIN"
  "$VENV/bin/rocm-sdk" init >/dev/null
else
  step "PyTorch $TORCH_PIN for compute capability $GPU_ARCH (nvcc: $("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"
  uv pip install -q -p "$PY" --index-url "$CUDA_INDEX" --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match "torch==$TORCH_PIN" "torchvision==$TORCHVISION_PIN"
fi

step "Python dependencies (locked versions)"
# The lock is shared by both backends; sympy is kept at the version the pinned torch requires
LOCK="$ROOT/requirements-lock.txt"
if [ "$BACKEND" = cuda ]; then
  LOCK="$(mktemp)"; trap 'rm -f "$LOCK"' EXIT
  grep -v '^sympy==' "$ROOT/requirements-lock.txt" > "$LOCK"
fi
uv pip install -q -p "$PY" -r "$LOCK"
uv pip install -q -p "$PY" --no-deps "$UTILS3D"   # --no-deps: keeps plyfile (GPL) out

step "sources at pinned commits + patches"
mkdir -p "$SRC"
for spec in "${SOURCES[@]}"; do
  IFS='|' read -r name url commit prefix <<< "$spec"
  dir="$SRC/$name"
  if [ ! -d "$dir/.git" ]; then
    git clone -q "$url" "$dir"
  fi
  # Back to the pristine pinned commit, then every patch from scratch: re-running setup after an
  # update works even when patches changed (local edits under third_party are discarded)
  git -C "$dir" checkout -q -f --detach "$commit"
  git -C "$dir" clean -q -fd
  git -C "$dir" submodule update -q --init --recursive --force
  for p in "$ROOT"/patches/"$prefix"*.patch; do
    [ -e "$p" ] || continue
    git -C "$dir" apply "$p"   # a patch that does not apply stops the setup (set -e)
    echo "   applied: $(basename "$p")"
  done
done

step "building $BACKEND extensions for $GPU_ARCH (a few minutes)"
# shellcheck disable=SC1091
GPU_ARCH="$GPU_ARCH" source "$ROOT/env.sh"
if [ "$BACKEND" = rocm ]; then export GPU_ARCHS="$GPU_ARCH"; else export TORCH_CUDA_ARCH_LIST="$GPU_ARCH"; fi
export BUILD_TARGET="$BACKEND"
for name in CuMesh FlexGEMM TRELLIS.2/o-voxel; do
  echo "   $name"
  rm -rf "$SRC/$name/build" "$SRC/$name"/*.egg-info
  uv pip install -q -p "$PY" --no-build-isolation --reinstall --no-deps --no-cache "$SRC/$name"
done
# Optional: without it the export runs its closest-point queries on the CPU (libigl), same result, slower
echo "   cubvh"
rm -rf "$SRC/cubvh/build" "$SRC/cubvh"/*.egg-info
if ! uv pip install -q -p "$PY" --no-build-isolation --reinstall --no-deps --no-cache "$SRC/cubvh"; then
  uv pip uninstall -q -p "$PY" cubvh 2>/dev/null || true
  echo "   WARNING: cubvh did not build: the export will use libigl on the CPU (same result, slower)" >&2
fi

step "import paths (nvdiffrast/BVH/streaming shims + TRELLIS.2)"
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n' "$ROOT/shims" "$SRC/TRELLIS.2" > "$SITE/trellis2_rocm.pth"

step "check"
"$PY" "$ROOT/check_install.py"
echo
echo "Done. Next steps:"
echo "  source $ROOT/env.sh"
echo "  python $ROOT/download_models.py --pipelines 512        # add 1024 / 1024_cascade if needed"
echo "  python $ROOT/generate.py IMAGE.png OUT.glb"
echo "  python $ROOT/app.py                     # web UI on http://127.0.0.1:7860"
