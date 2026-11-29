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
# Attention: PyTorch SDPA (native flash/memory-efficient kernels), no flash-attn build needed
$env:ATTN_BACKEND = "sdpa"; $env:SPARSE_ATTN_BACKEND = "sdpa"; $env:SPARSE_CONV_BACKEND = "flex_gemm"
$env:TRELLIS_SDPA_CHUNK_ELEMS = "1099511627776"
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $env:USERPROFILE ".cache\huggingface" }
$env:TRITON_CACHE_DIR = Join-Path $Root "cache\triton"
$env:FLEX_GEMM_AUTOTUNE_CACHE_PATH = Join-Path $Root "cache\flex_gemm_autotune.json"
$env:PYTHONUTF8 = "1"

# Site-specific overrides (not versioned), e.g. $env:HF_HOME = "D:\huggingface"
$local = Join-Path $Root "env.local.ps1"
if (Test-Path $local) { . $local }
