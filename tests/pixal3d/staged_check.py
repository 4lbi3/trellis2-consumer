"""Staged pipeline check for Pixal3D: shape `pixal3d` + texture `pixal3d` through the registry must give the same GLB
as the one-shot engine (tests/pixal3d/gen.py) for the same image and seed.
  python tests/pixal3d/staged_check.py IMAGE OUT_DIR [REFERENCE.glb]
Needs the staged-pipeline registry (stages/registry.py) and the converted Pixal3D files (download_models --pixal3d).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import os
os.environ.setdefault("TRELLIS_ENABLE_PIXAL3D", "1")   # the model is gated until its release (stages/pixal3d.py)
import torch
if os.environ.get("VRAM_CAP_GIB"):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, float(os.environ["VRAM_CAP_GIB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
from PIL import Image
from stages.registry import Context, Runtime, ShapeParams, TextureParams, discover

img, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
reg = discover()
print("import errors:", reg.errors)
rt = Runtime(stream=True, verbose=False)
shape = reg.instance("shape", "pixal3d", rt)
tex = reg.instance("texture", "pixal3d", rt)
ctx = Context()
t = time.time()
res = shape.generate(Image.open(img), ShapeParams(seed=42), ctx)
torch.save(res.state, out / "state.pt")
res.mesh.export(out / "mesh.glb")
state = torch.load(out / "state.pt", weights_only=False)  # as the framework does between stages
tr = tex.texture(res.mesh, None, TextureParams(seed=42), out / "model.glb", ctx, state=state)
sha = hashlib.sha256((out / "model.glb").read_bytes()).hexdigest()
report = {"seconds": round(time.time() - t, 1), "sha256": sha, "info": tr.info, "shape_info": res.info,
          "mesh_faces": int(len(res.mesh.faces)), "mesh_bounds": res.mesh.bounds.tolist(),
          "stages": ctx.timer.rows}
if len(sys.argv) > 3:
    ref = hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest()
    report["reference_sha256"], report["identical"] = ref, ref == sha
print(json.dumps({k: report[k] for k in report if k != "stages"}, indent=1, default=str))
for r in ctx.timer.rows:
    print(r)
(out / "report.json").write_text(json.dumps(report, indent=1, default=str))
