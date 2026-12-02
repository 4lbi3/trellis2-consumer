"""Pixal3D port on a target device (Radeon 780M / ROCm, RTX 3060 Laptop / Windows, ...): a few images through
models/pixal3d/engine.py with the defaults (MoGe-2 camera, BiRefNet fp32, texture 2048, 200k faces, seed 42).

  python tests/pixal3d/run_device.py --pixal3d DIR --out OUT IMAGE [IMAGE ...] [--cap GIB] [--texture-size 2048]
DIR: the converted Pixal3D files (download_models.py --pixal3d: pipeline.json, ckpts/, moge/, naf_release.pth).
The TRELLIS.2 decoders, DINOv3 and BiRefNet come from the local Hugging Face cache at the fork's pinned revisions.
--cap: cap PyTorch's allocator at GIB (6 GB check on a larger GPU; the engine already caps itself on Windows/WSL2).
Writes OUT/<image>.glb, OUT/<image>.json (the engine report) and OUT/result.json (summary per image: seconds, stage
seconds, device peak, PyTorch reserved/allocated peaks, process RSS peak, faces, error). Offline.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--pixal3d", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cap", type=float, default=None)
ap.add_argument("--texture-size", type=int, default=2048)
ap.add_argument("--decimation", type=int, default=200000)
ap.add_argument("--no-alpha-mask", action="store_true", help='"remove transparent backdrops" off (default: on)')
a = ap.parse_args()

import torch
if a.cap:
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, a.cap * 2**30 / torch.cuda.get_device_properties(0).total_memory))
import engine
from models.pixal3d.engine import Pixal3DEngine

d = Path(a.pixal3d)
paths = {"pixal3d": str(d), "trellis2": engine.model_snapshot(engine.MAIN_REPO),
         "image_large": engine.model_snapshot("microsoft/TRELLIS-image-large"),
         "dino": engine.model_snapshot("facebook/dinov3-vitl16-pretrain-lvd1689m"),
         "birefnet": engine.model_snapshot("ZhengPeng7/BiRefNet"),
         "naf": str(d / "naf_release.pth"), "moge": str(d / "moge")}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
props = torch.cuda.get_device_properties(0)
summary = {"gpu": props.name, "total_gib": round(props.total_memory / 2**30, 2), "cap_gib": a.cap,
           "backend": "rocm" if torch.version.hip else "cuda", "torch": torch.__version__, "platform": sys.platform,
           "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), "cases": {}}
t0 = time.time()
eng = Pixal3DEngine(paths)
summary["load"] = eng.load_row
for img in a.images:
    name = Path(img).stem
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        rep = eng.generate(img, out / f"{name}.glb", texture_size=a.texture_size, decimation=a.decimation,
                           alpha_mask=not a.no_alpha_mask)
        (out / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
        import trimesh
        faces = sum(len(g.faces) for g in trimesh.load(out / f"{name}.glb", force="scene").geometry.values())
        r = {"seconds": round(time.time() - t, 1), "stages": {s["stage"]: s["seconds"] for s in rep["stages"]},
             "device_peak_gib": max(s["device_peak_gib"] for s in rep["stages"]),
             "reserved_peak_gib": max(s["peak_reserved_gib"] for s in rep["stages"]),
             "allocated_peak_gib": max(s["peak_alloc_gib"] for s in rep["stages"]),
             "rss_peak_gib": max(s["max_rss_gib"] for s in rep["stages"]), "faces": faces,
             "camera": rep["camera"], "alpha_mask": rep["params"]["alpha_mask"], "attention": rep["attention"], "gpu_limit_gib": rep["gpu_limit_gib"],
             "error": None}
    except Exception as e:  # an out-of-memory error is a result too
        traceback.print_exc()
        r = {"seconds": round(time.time() - t, 1), "error": f"{type(e).__name__}: {e}"[:500],
             "reserved_peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
             "allocated_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        engine.release_memory()
    summary["cases"][name] = r
    print(name, json.dumps(r), flush=True)
summary["total_seconds"] = round(time.time() - t0, 1)
(out / "result.json").write_text(json.dumps(summary, indent=1, default=str))
print("written", out / "result.json")
