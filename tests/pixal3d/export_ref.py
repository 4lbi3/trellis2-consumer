"""Decode + export the ORIGINAL code's latents (tests/pixal3d/ref_dump.py) through the port: TRELLIS.2 decoders (lean /
tiled) and the fork's export via Pixal3DEngine.export_glb. Separates decode/export differences from generation ones.
  python tests/pixal3d/export_ref.py REF.pt OUT.glb --paths P.json [--texture-size 2048] [--decimation 200000]
Also prints the alpha / base-colour statistics of the decoded attribute voxels.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("--paths", required=True)
ap.add_argument("--texture-size", type=int, default=2048)
ap.add_argument("--decimation", type=int, default=200000)
a = ap.parse_args()
from models.pixal3d.engine import Pixal3DEngine
from trellis2.modules.sparse import SparseTensor
eng = Pixal3DEngine(json.loads(Path(a.paths).read_text()))
pipe = eng.pipe
ref = torch.load(a.ref, weights_only=False)
dev = pipe.device
st = lambda d: SparseTensor(feats=d["feats"].to(dev), coords=d["coords"].to(dev))
with torch.no_grad():
    out = pipe.decode_latent(st(ref["shape_slat"]), st(ref["tex_slat"]), ref["res"])
    attrs = out[0].attrs.float()
    lay = pipe.pbr_attr_layout
    stats = {k: {"mean": round(float(attrs[:, s].mean()), 4), "min": round(float(attrs[:, s].min()), 4),
                 "frac_lt_0.5": round(float((attrs[:, s] < 0.5).float().mean()), 4)} for k, s in lay.items()}
    print(json.dumps(stats, indent=1))
    eng.export_glb(out, a.out, texture_size=a.texture_size, decimation=a.decimation)
print("saved", a.out)
