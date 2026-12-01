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
#         also works under WSL2. flash-attn (the attention of the original TRELLIS.2) is installed from
#         its official prebuilt wheel; FLASH_ATTN=build compiles it instead (hours), FLASH_ATTN=0 skips it.
#         Without it generation uses PyTorch SDPA: it works, but the samples differ from the original's.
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
  # MIT meshoptimizer v1.3 (CPU simplifier of the export at low face budgets, shims/meshopt_simplify.py)
  "meshoptimizer|https://github.com/zeux/meshoptimizer.git|9e1f07b159d3cb777f1c67ed31fc11fd117986f4|meshoptimizer-"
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
if [ "${WITH_PIXAL3D:-0}" = 1 ]; then
  # opt-in model models/pixal3d: MoGe-2 camera estimation (MIT) and its geometry helpers (MIT), pure Python;
  # --no-deps: only the v2 inference path is used (no gradio, no FlexGEMM fork, no numpy pin)
  uv pip install -q -p "$PY" --no-deps \
    "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" \
    "utils3d-moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
fi

if [ "$BACKEND" = cuda ] && [ "${FLASH_ATTN:-wheel}" != 0 ]; then
  # Same version as upstream TRELLIS.2 (its setup.sh: flash-attn==2.7.3). SDPA is not bit-identical to it,
  # even with its own flash kernel, and 12 sampling steps turn that into a different sample (README).
  # Optional: if it does not install or import, generation falls back to SDPA (env.sh, ATTN_BACKEND=auto).
  FA_VER=2.7.3
  step "flash-attn $FA_VER (attention of the original TRELLIS.2; optional)"
  fa_ok=0
  if "$PY" -c "import sys, flash_attn, flash_attn_2_cuda; sys.exit(flash_attn.__version__ != '$FA_VER')" 2>/dev/null; then
    fa_ok=1   # already installed by an earlier run
  elif [ "${FLASH_ATTN:-wheel}" = build ]; then
    # nvcc build of every kernel: hours with a low MAX_JOBS, several GB of RAM per job. sm_80 code only
    # (runs on every RTX 30/40); the official wheel also has sm_90. Same source, but not the same binary
    # as the wheel the original uses: bit-identity is only verified with the wheel.
    if FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}" MAX_JOBS="${MAX_JOBS:-2}" \
         uv pip install -q -p "$PY" --no-build-isolation --no-deps --no-binary flash-attn "flash-attn==$FA_VER"; then
      fa_ok=1
    fi
  else
    # Official wheel from the flash-attention release, checked against its SHA-256
    pyv="$("$PY" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
    abi="$("$PY" -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')"
    whl="flash_attn-$FA_VER+cu12torch2.6cxx11abi$abi-$pyv-$pyv-linux_x86_64.whl"
    case "$whl" in
      "flash_attn-$FA_VER+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl") sha=944f5c6ba4ff1dd9261ddde56dac3299596b2d1e5110b2cff474fafe03cfd991 ;;
      "flash_attn-$FA_VER+cu12torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl") sha=fbd1af8a62334aa292207c5a4616af2f543ab102f23f831c5578defc13f01107 ;;
      *) sha= ;;
    esac
    if [ -z "$sha" ]; then
      echo "   no pinned wheel for $whl (Python $PYTHON_VERSION): FLASH_ATTN=build compiles it" >&2
    else
      tmp="$(mktemp -d)"
      if curl -fsSL -o "$tmp/$whl" "https://github.com/Dao-AILab/flash-attention/releases/download/v$FA_VER/${whl/+/%2B}" \
         && echo "$sha  $tmp/$whl" | sha256sum -c --quiet - \
         && uv pip install -q -p "$PY" --no-deps "$tmp/$whl"; then fa_ok=1; fi
      rm -rf "$tmp"
    fi
  fi
  # the compiled module must load against this torch (a mismatched build fails here, not mid-generation)
  if [ "$fa_ok" = 1 ] && "$PY" -c 'import flash_attn, flash_attn_2_cuda' 2>/dev/null; then
    echo "   flash-attn $FA_VER installed"
  else
    uv pip uninstall -q -p "$PY" flash-attn 2>/dev/null || true
    echo "   WARNING: flash-attn not installed: attention will use PyTorch SDPA (works, but samples differ from the original TRELLIS.2)" >&2
  fi
fi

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
# Optional: without it CuMesh also makes the final simplification at low face budgets (more gaps in thin
# parts). Plain C++ (no GPU); -ffp-contract=off: the same result on every CPU (no fused multiply-add)
echo "   meshoptimizer"
mkdir -p "$SRC/meshoptimizer/build"
if ! "${CXX:-c++}" -O3 -ffp-contract=off -std=c++11 -shared -fPIC "$SRC/meshoptimizer"/src/*.cpp \
     -o "$SRC/meshoptimizer/build/libmeshoptimizer.so"; then
  rm -f "$SRC/meshoptimizer/build/libmeshoptimizer.so"
  echo "   WARNING: meshoptimizer did not build: CuMesh will simplify at every face budget" >&2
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
