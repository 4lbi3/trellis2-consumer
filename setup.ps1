# Rebuilds the TRELLIS.2 environment on native Windows with an NVIDIA GPU (CUDA). Idempotent.
#
# Usage (PowerShell):   powershell -ExecutionPolicy Bypass -File setup.ps1 [-MaxJobs 4]
# Needs: NVIDIA driver, CUDA Toolkit 12.x with nvcc (12.4 matches the pinned PyTorch build; components
#        nvcc, cudart, thrust and the cublas/cusparse/cusolver/curand/cufft dev headers are enough),
#        Visual Studio Build Tools 2019 or 2022 with "Desktop development with C++" (CUDA 12.4 does not
#        support newer MSVC versions), git, uv (https://docs.astral.sh/uv/).
# Keep the repository in a short path (e.g. C:\trellis2): the extension builds create long file paths.
# Attention: flash-attn (the backend of the original TRELLIS.2) has no official Windows wheel, so by default
#   generation uses PyTorch SDPA (works; samples differ from the original's). -FlashAttnWheel installs a
#   flash-attn 2.7.3 wheel for torch 2.6 / cu12x / this Python that you trust (file or URL).
# Then:  . .\env.ps1; python download_models.py --pipelines 512
param(
    [string]$PythonVersion = "3.12",
    [string]$CudaHome = $(if ($env:CUDA_HOME) { $env:CUDA_HOME } elseif ($env:CUDA_PATH_V12_4) { $env:CUDA_PATH_V12_4 } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" }),
    [int]$MaxJobs = 4,
    [string]$FlashAttnWheel = ""
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$Src = Join-Path $Root "third_party"
$TorchPin = "2.6.0+cu124"
$TorchvisionPin = "0.21.0+cu124"
$CudaIndex = "https://download.pytorch.org/whl/cu124"
# Triton for Windows (MIT), needed by FlexGEMM's sparse convolution kernels; 3.2 pairs with PyTorch 2.6
$TritonPin = "triton-windows==3.2.0.post21"
$Utils3d = "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
# Opt-in model models\pixal3d (set $env:WITH_PIXAL3D = "1" before running, as WITH_PIXAL3D=1 ./setup.sh): MoGe-2 camera
# estimation (MIT) and its geometry helpers (MIT), pure Python, the same pins as setup.sh
$Moge = "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a"
$Utils3dMoge = "utils3d-moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
$Sources = @(
    @{ Name = "TRELLIS.2"; Url = "https://github.com/microsoft/TRELLIS.2.git"; Commit = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"; Prefix = "trellis2-" },
    @{ Name = "CuMesh"; Url = "https://github.com/JeffreyXiang/CuMesh.git"; Commit = "12289e1062f0603f2f0d0771b02e1395d247f26f"; Prefix = "cumesh-" },
    @{ Name = "FlexGEMM"; Url = "https://github.com/JeffreyXiang/FlexGEMM.git"; Commit = "6dd94a859c26ee8246888502eada3dd8ad85532e"; Prefix = "flexgemm-" },
    # MIT cubvh (GPU BVH for the export; its NVIDIA research-only code was replaced in PR #34)
    @{ Name = "cubvh"; Url = "https://github.com/ashawkey/cubvh.git"; Commit = "de1badf89b54975d407c42a02a47d41fa149e486"; Prefix = "cubvh-" },
    # MIT meshoptimizer v1.3 (CPU simplifier of the export at low face budgets, shims\meshopt_simplify.py)
    @{ Name = "meshoptimizer"; Url = "https://github.com/zeux/meshoptimizer.git"; Commit = "9e1f07b159d3cb777f1c67ed31fc11fd117986f4"; Prefix = "meshoptimizer-" }
)

function Step($msg) { Write-Host ""; Write-Host "==> $msg" }
# Native tools write progress to stderr: never treat that as a PowerShell error, check exit codes
function Run($exe) {
    $ErrorActionPreference = "Continue"
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $args" }
}

$Nvcc = Join-Path $CudaHome "bin\nvcc.exe"
if (-not (Test-Path $Nvcc)) { throw "nvcc not found in $CudaHome\bin: install the CUDA 12.x toolkit or pass -CudaHome" }
$Arch = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
$Vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$Vs = & $Vswhere -products * -version "[16.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath
if (-not $Vs) { throw "Visual Studio 2019/2022 Build Tools with the C++ workload not found" }
$Vcvars = Join-Path $Vs "VC\Auxiliary\Build\vcvars64.bat"

Step "venv Python $PythonVersion in $Venv"
if (-not (Test-Path $Py)) {
    # A standard venv from the real interpreter directory: uv's own venvs go through a junction
    # (cpython-3.12-windows-x86_64-none) that elevated processes refuse to traverse (os error 448)
    if (Test-Path $PythonVersion) { $Base = $PythonVersion }
    else {
        Run uv python install -q $PythonVersion
        $PyDir = (& uv python dir).Trim()
        $Base = Get-ChildItem $PyDir -Directory | Where-Object { $_.Name -like "cpython-$PythonVersion.*-windows-x86_64-none" -and -not $_.LinkType } |
            Sort-Object { [version]($_.Name -replace '^cpython-([0-9.]+)-.*$', '$1') } | Select-Object -Last 1 |
            ForEach-Object { Join-Path $_.FullName "python.exe" }
        if (-not $Base) { throw "Python $PythonVersion not found in $PyDir" }
    }
    Run $Base -m venv --without-pip $Venv
}
$BackendFile = Join-Path $Venv "trellis2-backend"
if ((Test-Path $BackendFile) -and ((Get-Content $BackendFile) -ne "cuda")) { throw "$Venv was set up for another backend; remove it first" }
Set-Content -Path $BackendFile -Value "cuda" -NoNewline

Step "PyTorch $TorchPin for compute capability $Arch ($((& $Nvcc --version | Select-String 'release').ToString().Trim()))"
Run uv pip install -q -p $Py --index-url $CudaIndex --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match "torch==$TorchPin" "torchvision==$TorchvisionPin"

Step "Python dependencies (locked versions) + $TritonPin"
$Lock = Join-Path $env:TEMP "trellis2-requirements.txt"
Get-Content (Join-Path $Root "requirements-lock.txt") | Where-Object { $_ -notmatch '^sympy==' } | Set-Content $Lock
Run uv pip install -q -p $Py -r $Lock $TritonPin
Run uv pip install -q -p $Py --no-deps $Utils3d   # --no-deps: keeps plyfile (GPL) out
Remove-Item $Lock
if ($env:WITH_PIXAL3D -eq "1") {
    # --no-deps: only the v2 inference path is used (no gradio, no FlexGEMM fork, no numpy pin)
    Run uv pip install -q -p $Py --no-deps $Moge $Utils3dMoge
}

if ($FlashAttnWheel) {
    Step "flash-attn from $FlashAttnWheel (attention of the original TRELLIS.2; optional)"
    # optional: if it does not install or load against this torch, generation falls back to SDPA
    $ErrorActionPreference = "Continue"
    & uv pip install -q -p $Py --no-deps $FlashAttnWheel
    $ok = $LASTEXITCODE -eq 0
    if ($ok) { & $Py -c "import flash_attn, flash_attn_2_cuda; print('   flash-attn', flash_attn.__version__)"; $ok = $LASTEXITCODE -eq 0 }
    if (-not $ok) {
        & uv pip uninstall -q -p $Py flash-attn 2>&1 | Out-Null
        Write-Warning "flash-attn not installed: attention will use PyTorch SDPA (works, but samples differ from the original TRELLIS.2)"
    }
    $ErrorActionPreference = "Stop"
}

Step "sources at pinned commits + patches"
New-Item -ItemType Directory -Force $Src | Out-Null
foreach ($s in $Sources) {
    $dir = Join-Path $Src $s.Name
    # no CRLF conversion: the patches expect the files as they are in the repositories
    if (-not (Test-Path (Join-Path $dir ".git"))) { Run git -c core.autocrlf=false clone -q $s.Url $dir }
    Run git -C $dir config core.autocrlf false
    # back to the pristine pinned commit, then every patch from scratch: re-running setup after an
    # update works even when patches changed (local edits under third_party are discarded)
    Run git -C $dir checkout -q -f --detach $s.Commit
    Run git -C $dir clean -q -fd
    Run git -C $dir submodule update -q --init --recursive --force
    foreach ($p in Get-ChildItem (Join-Path $Root "patches") -Filter "$($s.Prefix)*.patch" | Sort-Object Name) {
        # LF copy of the patch: a checkout made before .gitattributes existed may have CRLF patches
        $lf = Join-Path $env:TEMP "trellis2-$($p.Name)"
        [IO.File]::WriteAllText($lf, ([IO.File]::ReadAllText($p.FullName) -replace "`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
        Run git -C $dir apply $lf; Remove-Item $lf; Write-Host "   applied: $($p.Name)"
    }
}

Step "building CUDA extensions for $Arch with $Vs (a few minutes)"
# cubvh is optional: without it the export runs its closest-point queries on the CPU (libigl), same result
foreach ($name in @("CuMesh", "FlexGEMM", "TRELLIS.2\o-voxel", "cubvh")) {
    Write-Host "   $name"
    $dir = Join-Path $Src $name
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue (Join-Path $dir "build")
    Get-ChildItem $dir -Filter "*.egg-info" -Directory | Remove-Item -Recurse -Force
    # quoted `set "VAR=value"`: an unquoted `set VAR=value && ...` keeps the trailing space.
    # CUB first: after PyTorch's headers (global `using namespace at`, hence c10::cuda) MSVC finds
    # `cuda::` ambiguous inside CUB (error C2872).
    $cmd = "call `"$Vcvars`" >nul && set `"DISTUTILS_USE_SDK=1`" && set `"BUILD_TARGET=cuda`" && set `"CUDA_HOME=$CudaHome`" " +
           "&& set `"TORCH_CUDA_ARCH_LIST=$Arch`" && set `"MAX_JOBS=$MaxJobs`" " +
           "&& set `"NVCC_APPEND_FLAGS=--pre-include cub/cub.cuh`" " +
           "&& uv pip install -q -p `"$Py`" --no-build-isolation --reinstall --no-deps --no-cache `"$dir`""
    $ErrorActionPreference = "Continue"
    cmd /c $cmd
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) {
        if ($name -ne "cubvh") { throw "build of $name failed" }
        $ErrorActionPreference = "Continue"
        & uv pip uninstall -q -p $Py cubvh 2>&1 | Out-Null
        $ErrorActionPreference = "Stop"
        Write-Warning "cubvh did not build: the export will use libigl on the CPU (same result, slower)"
    }
}

# meshoptimizer: optional, plain C++ (no CUDA); without it CuMesh also simplifies at low face budgets.
# Verified on native Windows 11 (MSVC, RTX 3060 Laptop): a smoke test at 200k and 20k faces.
Write-Host "   meshoptimizer"
$Mo = Join-Path $Src "meshoptimizer"
New-Item -ItemType Directory -Force (Join-Path $Mo "build") | Out-Null
$cmd = "call `"$Vcvars`" >nul && cd /d `"$Mo`" && cl /nologo /O2 /LD /EHsc /fp:precise " +
       "`"/DMESHOPTIMIZER_API=__declspec(dllexport)`" src\*.cpp /Fobuild\ /Febuild\meshoptimizer.dll"
$ErrorActionPreference = "Continue"
cmd /c $cmd | Out-Null
$ErrorActionPreference = "Stop"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $Mo "build\meshoptimizer.dll"))) {
    Write-Warning "meshoptimizer did not build: CuMesh will simplify at every face budget"
}

Step "import paths (nvdiffrast/BVH/streaming shims + TRELLIS.2)"
$Site = & $Py -c "import site; print(site.getsitepackages()[-1])"
Set-Content -Path (Join-Path $Site "trellis2_rocm.pth") -Value @((Join-Path $Root "shims"), (Join-Path $Src "TRELLIS.2"))

Step "check"
. (Join-Path $Root "env.ps1")
Run $Py (Join-Path $Root "check_install.py")

Write-Host ""
Write-Host "Done. Next steps:"
Write-Host "  . $Root\env.ps1"
Write-Host "  python $Root\download_models.py --pipelines 512        # add 1024 / 1024_cascade if needed"
Write-Host "  python $Root\generate.py IMAGE.png OUT.glb"
Write-Host "  python $Root\app.py                     # web UI on http://127.0.0.1:7860"
