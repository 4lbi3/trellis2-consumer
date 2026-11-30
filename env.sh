# Build and runtime environment for TRELLIS.2 on AMD (ROCm from pip, no sudo) or NVIDIA (CUDA) GPUs.
# Usage: source env.sh        (backend recorded by setup.sh; ROCm: GPU_ARCH defaults to gfx1103,
#                              e.g. GPU_ARCH=gfx1100 for an RX 7900)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TRELLIS_ROCM_ROOT="$ROOT"
source "$ROOT/.venv/bin/activate"
if [ -z "${BACKEND:-}" ]; then
  BACKEND="$(cat "$ROOT/.venv/trellis2-backend" 2>/dev/null || echo rocm)"
fi
export BACKEND
export MAX_JOBS=${MAX_JOBS:-8}
# Attention (patches/trellis2-17): ATTN_BACKEND unset = auto: flash-attn on NVIDIA when installed, as the
# original TRELLIS.2 (same samples, bit for bit); PyTorch SDPA on ROCm or without flash-attn.
# `export ATTN_BACKEND=sdpa` forces SDPA (the sparse attention follows unless SPARSE_ATTN_BACKEND is set).
export SPARSE_CONV_BACKEND=flex_gemm

if [ "$BACKEND" = rocm ]; then
export GPU_ARCH="${GPU_ARCH:-gfx1103}"
export ROCM_HOME="$(rocm-sdk path --root)"
export ROCM_PATH="$ROCM_HOME" HIP_PATH="$ROCM_HOME" HIP_HOME="$ROCM_HOME" CUDA_HOME="$ROCM_HOME"
export PATH="$(rocm-sdk path --bin):$PATH"
export PYTORCH_ROCM_ARCH="$GPU_ARCH" AMDGPU_TARGETS="$GPU_ARCH" HCC_AMDGPU_TARGET="$GPU_ARCH"
export FORCE_CUDA=1

# GEMM: classic hipBLAS. hipBLASLt works (after the MES firmware fix on the 780M) but was slower on
# large matrices in our benchmarks.
export TORCH_BLAS_PREFER_HIPBLASLT=0
# AOTriton flash/efficient attention on consumer RDNA3: experimental in PyTorch but verified
# (16k tokens: 0.06 GiB instead of 16 GiB with the "math" fallback)
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
# With flash attention available there is no need to chunk queries in the sparse sdpa backend
export TRELLIS_SDPA_CHUNK_ELEMS=1099511627776
else
# NVIDIA without flash-attn (or ATTN_BACKEND=sdpa): SDPA uses its native flash/memory-efficient kernels
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TRELLIS_SDPA_CHUNK_ELEMS=1099511627776
# Caching allocator: grow one virtual segment instead of carving fixed blocks, so freed memory is not
# stranded as reserved-but-free (1-2.7 GiB in the 1024 decoders before the lean decoders, and slower
# sampling on WSL2 where reserved memory beyond the VRAM is paged to RAM). Allocation only, no change
# to the math. Under WSL2 engine.py caps the allocator below the VRAM and uses plain segments for the
# export (see limit_gpu_memory, plain_segments_where_paged).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$ROOT/cache/flex_gemm_autotune.json"
export MALLOC_ARENA_MAX=2

# Site-specific overrides (not versioned), e.g. `export HF_HOME=/data/huggingface`
if [ -f "$ROOT/env.local.sh" ]; then source "$ROOT/env.local.sh"; fi
