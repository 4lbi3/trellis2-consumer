#!/usr/bin/env bash
# Optional: face landmarks for the photo reprojection (staged mode, stage 3, "Align faces with landmarks").
# MediaPipe (Apache-2.0) in its own environment .venv-landmarks (it pins its own NumPy and protobuf, so it stays out
# of .venv), plus the Face Landmarker model bundle (BlazeFace short range + Face Mesh V2 + Blendshape V2, model
# cards: "LICENSED UNDER Apache License, Version 2.0"), pinned by SHA-256, in models/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv-landmarks"
MODEL="$ROOT/models/face_landmarker.task"
URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

[ -x "$VENV/bin/python" ] || uv venv -q -p "$PYTHON_VERSION" "$VENV"
uv pip install -q -p "$VENV/bin/python" "mediapipe==0.10.21" "pillow"
mkdir -p "$ROOT/models"
if ! echo "$SHA256  $MODEL" | sha256sum -c --status 2>/dev/null; then
  curl -fL --retry 3 -o "$MODEL.part" "$URL"
  echo "$SHA256  $MODEL.part" | sha256sum -c --quiet
  mv "$MODEL.part" "$MODEL"
fi
"$VENV/bin/python" -c "import mediapipe; print('mediapipe', mediapipe.__version__, 'ready')"
