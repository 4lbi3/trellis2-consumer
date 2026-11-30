# Runtime environment for TRELLIS.2 on native Windows with an NVIDIA GPU (CUDA).
# Usage (PowerShell, dot-sourced):   . .\env.ps1
$Root = $PSScriptRoot
$env:TRELLIS_ROCM_ROOT = $Root
$env:VIRTUAL_ENV = Join-Path $Root ".venv"
$env:BACKEND = "cuda"
if (-not $env:CUDA_HOME) {
    $env:CUDA_HOME = if ($env:CUDA_PATH_V12_4) { $env:CUDA_PATH_V12_4 } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" }
}
$scripts = Join-Path $env:VIRTUAL_ENV "Scripts"
if (-not ($env:PATH -split ";" | Where-Object { $_ -eq $scripts })) {
    $env:PATH = "$scripts;$(Join-Path $env:CUDA_HOME 'bin');$env:PATH"
}
# Attention (patches/trellis2-17): ATTN_BACKEND unset = auto: flash-attn when installed (setup.ps1
# -FlashAttnWheel), as the original TRELLIS.2; otherwise PyTorch SDPA (memory-efficient/cuDNN kernels).
# $env:ATTN_BACKEND = "sdpa" forces SDPA (the sparse attention follows unless SPARSE_ATTN_BACKEND is set).
$env:SPARSE_CONV_BACKEND = "flex_gemm"
$env:TRELLIS_SDPA_CHUNK_ELEMS = "1099511627776"
# Caching allocator (allocation only, no change to the math). Expandable segments are not supported
# on Windows; engine.py caps the allocator below the VRAM (the driver would page to RAM), and with the
# cap these return cached blocks early and keep large blocks whole, so the 1024 decoders of large
# objects fit (bonsai at 1024: fails at 5.0 GiB without them, fits with them).
if (-not $env:PYTORCH_CUDA_ALLOC_CONF) { $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.8,max_split_size_mb:256" }
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $env:USERPROFILE ".cache\huggingface" }
$env:TRITON_CACHE_DIR = Join-Path $Root "cache\triton"
$env:FLEX_GEMM_AUTOTUNE_CACHE_PATH = Join-Path $Root "cache\flex_gemm_autotune.json"
$env:PYTHONUTF8 = "1"

# Site-specific overrides (not versioned), e.g. $env:HF_HOME = "D:\huggingface"
$local = Join-Path $Root "env.local.ps1"
if (Test-Path $local) { . $local }
