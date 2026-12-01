"""Decode the REFERENCE shape latent of a ref_dump with the fork's TRELLIS.2 shape decoder (lean/tiled, patched
CuMesh) and compare the mesh with the reference's (Pixal3D's own copy of the decoder): isolates decoder differences
from latent differences.  python tests/pixal3d/decode_ref.py REF.pt --paths P.json [--no-fill-holes]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("--paths", required=True)
a = ap.parse_args()
paths = json.loads(Path(a.paths).read_text())
ref = torch.load(a.ref, weights_only=False)
from models.pixal3d.build import build_pipeline
from trellis2.modules.sparse import SparseTensor
pipe = build_pipeline(paths["pixal3d"], paths["trellis2"], paths["image_large"], paths["dino"], paths["birefnet"],
                      paths["naf"])
dev = pipe.device
slat = SparseTensor(feats=ref["shape_slat"]["feats"].to(dev), coords=ref["shape_slat"]["coords"].to(dev))
with torch.no_grad():
    meshes, subs = pipe.decode_shape_slat(slat, ref["res"])
m = meshes[0]
out = {"raw_faces_before_fill": int(m.faces.shape[0]), "raw_vertices": int(m.vertices.shape[0])}
m.fill_holes()
out["faces_after_fill"] = int(m.faces.shape[0])
out["ref_faces"] = int(ref["mesh"]["faces"].shape[0])
out["ref_vertices"] = int(ref["mesh"]["vertices"].shape[0])
print(json.dumps(out, indent=1))
