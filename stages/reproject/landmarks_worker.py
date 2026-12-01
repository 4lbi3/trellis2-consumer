"""Face landmarks (MediaPipe Face Landmarker: code and model Apache-2.0) for a list of images.

Runs in the landmark environment (.venv-landmarks, tools/setup_landmarks.sh), not in the main one: MediaPipe pins
its own NumPy and protobuf. Usage: python landmarks_worker.py MODEL.task OUT.json IMAGE [IMAGE ...]
Writes {image: [[x, y] x 478] in pixels, or null when no face is found}. The points only align the photo with the
texture; nothing is recognized or stored beyond the job folder.
"""
import json
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image


def main():
    model, out_path, images = sys.argv[1], sys.argv[2], sys.argv[3:]
    opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=model), num_faces=1,
                                        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    det = vision.FaceLandmarker.create_from_options(opts)
    out = {}
    for p in images:
        src = np.array(Image.open(p).convert("RGB"))
        h0, w0 = src.shape[:2]
        out[p] = None
        # faces that fill the frame are often missed: retry with a neutral border (25%, then 50%)
        for padf in (0.0, 0.25, 0.5):
            pad = int(padf * max(w0, h0))
            a = np.pad(src, ((pad, pad), (pad, pad), (0, 0)), constant_values=200) if pad else src
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(a))
            r = det.detect(img)
            if r.face_landmarks:
                out[p] = [[lm.x * img.width - pad, lm.y * img.height - pad] for lm in r.face_landmarks[0]]
                break
    with open(out_path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
