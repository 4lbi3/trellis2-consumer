# Optional: face landmarks for the photo reprojection (see tools/setup_landmarks.sh). Native Windows.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv-landmarks"
$Py = Join-Path $Venv "Scripts\python.exe"
$Model = Join-Path $Root "models\face_landmarker.task"
$Url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
$Sha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
$PythonVersion = if ($env:PYTHON_VERSION) { $env:PYTHON_VERSION } else { "3.12" }

if (-not (Test-Path $Py)) { uv venv -q -p $PythonVersion $Venv; if ($LASTEXITCODE) { throw "uv venv failed" } }
uv pip install -q -p $Py "mediapipe==0.10.21" "pillow"; if ($LASTEXITCODE) { throw "pip install failed" }
New-Item -ItemType Directory -Force (Join-Path $Root "models") | Out-Null
if (-not (Test-Path $Model) -or (Get-FileHash $Model -Algorithm SHA256).Hash.ToLower() -ne $Sha256) {
    Invoke-WebRequest -Uri $Url -OutFile "$Model.part"
    if ((Get-FileHash "$Model.part" -Algorithm SHA256).Hash.ToLower() -ne $Sha256) { throw "face_landmarker.task: SHA-256 mismatch" }
    Move-Item -Force "$Model.part" $Model
}
& $Py -c "import mediapipe; print('mediapipe', mediapipe.__version__, 'ready')"
