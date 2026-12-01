"""Pixal3D through the fork (models/pixal3d/engine.py): image -> GLB with a JSON report (development CLI).

  python tests/pixal3d/gen.py IMAGE OUT.glb --paths P.json [--fov RAD] [--texture-size 2048] [--decimation 200000]
P.json as in tests/pixal3d/port_compare.py (+ optional "moge": MoGe-2 snapshot dir; without it pass --fov).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("output")
ap.add_argument("--paths", required=True)
ap.add_argument("--fov", type=float, default=None)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--texture-size", type=int, default=2048)
ap.add_argument("--decimation", type=int, default=200000)
ap.add_argument("--report", default=None)
ap.add_argument("--remove-hidden", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--normal-map", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--rembg-dtype", default="fp32", choices=["fp16", "fp32"])
a = ap.parse_args()
import os
import torch
if os.environ.get("VRAM_CAP_GIB"):  # 6 GB check on a larger GPU: cap PyTorch's allocator (CuMesh/cubvh use its pool)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, float(os.environ["VRAM_CAP_GIB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
from models.pixal3d.engine import Pixal3DEngine
eng = Pixal3DEngine(json.loads(Path(a.paths).read_text()), rembg_dtype=a.rembg_dtype)
rep = eng.generate(a.image, a.output, seed=a.seed, steps=a.steps, texture_size=a.texture_size,
                   decimation=a.decimation, fov=a.fov, remove_hidden=a.remove_hidden, normal_map=a.normal_map)
rep = {"image": a.image, **rep, "args": vars(a), "vram_cap_gib": os.environ.get("VRAM_CAP_GIB")}
rep["stages"] = [eng.load_row] + rep["stages"]
rep["total_seconds"] = round(sum(r["seconds"] for r in rep["stages"]), 1)
Path(a.report or str(Path(a.output).with_suffix(".json"))).write_text(json.dumps(rep, indent=1))
print(json.dumps({k: rep[k] for k in ("total_seconds", "camera")}, indent=1))
for r in rep["stages"]:
    print(r)
for r in rep["phases"]:
    print(r)
