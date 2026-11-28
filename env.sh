# Build and runtime environment for TRELLIS.2 on AMD GPUs with ROCm installed from pip (no sudo).
# Usage: source env.sh        (GPU_ARCH defaults to gfx1103; e.g. GPU_ARCH=gfx1100 for an RX 7900)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TRELLIS_ROCM_ROOT="$ROOT"
source "$ROOT/.venv/bin/activate"

export GPU_ARCH="${GPU_ARCH:-gfx1103}"
export ROCM_HOME="$(rocm-sdk path --root)"
export ROCM_PATH="$ROCM_HOME" HIP_PATH="$ROCM_HOME" HIP_HOME="$ROCM_HOME" CUDA_HOME="$ROCM_HOME"
export PATH="$(rocm-sdk path --bin):$PATH"
export PYTORCH_ROCM_ARCH="$GPU_ARCH" AMDGPU_TARGETS="$GPU_ARCH" HCC_AMDGPU_TARGET="$GPU_ARCH"
export FORCE_CUDA=1
export MAX_JOBS=${MAX_JOBS:-8}

# GEMM: classic hipBLAS. hipBLASLt works (after the MES firmware fix on the 780M) but was slower on
# large matrices in our benchmarks.
export TORCH_BLAS_PREFER_HIPBLASLT=0
# Attention: PyTorch SDPA everywhere (flash_attn/xformers are CUDA-only)
export ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa SPARSE_CONV_BACKEND=flex_gemm
# AOTriton flash/efficient attention on consumer RDNA3: experimental in PyTorch but verified
# (16k tokens: 0.06 GiB instead of 16 GiB with the "math" fallback)
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
# With flash attention available there is no need to chunk queries in the sparse sdpa backend
export TRELLIS_SDPA_CHUNK_ELEMS=1099511627776

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$ROOT/cache/flex_gemm_autotune.json"
export MALLOC_ARENA_MAX=2

# Site-specific overrides (not versioned), e.g. `export HF_HOME=/data/huggingface`
if [ -f "$ROOT/env.local.sh" ]; then source "$ROOT/env.local.sh"; fi
