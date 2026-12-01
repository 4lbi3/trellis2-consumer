"""Reference dump from the ORIGINAL Pixal3D code (TencentARC/Pixal3D f7cf384), for the port's equivalence tests.

Run in Pixal3D's own environment from its checkout (it imports `inference` and `pixal3d`):
  python ref_dump.py IMAGE OUT.pt [--fov RAD] [--naf-chunk 64]
Uses inference.run_inference's code path (low_vram, 1024_cascade, seed 42, Pixal3D's sampler defaults). The only
change: --naf-chunk applies the exact NAF memory patch (ref_naf_chunk.py next to this file, max abs diff
7.2e-7 vs untouched NAF) without which the texture conditioning does not fit in 12 GB.
Records: preprocessed image, camera, every stage's (global, proj) conditioning, the first call of every flow model
(x, t, cond, output), the sparse-structure coords, the 512 shape latent, the HR shape latent, the texture latent.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--fov", type=float, default=None)
ap.add_argument("--naf-chunk", type=int, default=64)
ap.add_argument("--model-path", default=os.environ.get("PIXAL3D_WEIGHTS", "TencentARC/Pixal3D"))
a = ap.parse_args()
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if a.naf_chunk:
    import ref_naf_chunk
    ref_naf_chunk.apply(a.naf_chunk)
import inference as inf
from pixal3d.pipelines import Pixal3DImageTo3DPipeline as P
from pixal3d.modules.sparse import SparseTensor

rec = {"conds": [], "flow_calls": {}}


def cpu(x):
    if isinstance(x, SparseTensor):
        return {"feats": x.feats.detach().float().cpu(), "coords": x.coords.detach().cpu()}
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [cpu(v) for v in x]
    return x


for name in ("get_proj_cond_ss", "get_proj_cond_shape"):
    orig = getattr(P, name)

    def wrapped(self, *args, __orig=orig, __name=name, **kw):
        out = __orig(self, *args, **kw)
        rec["conds"].append({"fn": __name, "cond": cpu(out["cond"]),
                             "grid": kw.get("grid_resolution_override")})
        return out
    setattr(P, name, wrapped)

orig_sss = P.sample_sparse_structure


def sss(self, *args, **kw):
    coords = orig_sss(self, *args, **kw)
    rec["ss_coords"] = coords.cpu()
    return coords


P.sample_sparse_structure = sss
orig_ssl = P.sample_shape_slat


def ssl(self, *args, **kw):
    slat = orig_ssl(self, *args, **kw)
    rec["lr_slat"] = cpu(slat)
    return slat


P.sample_shape_slat = ssl

pipeline = inf.init_pipeline(a.model_path, low_vram=True)
for key in ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024",
            "tex_slat_flow_model_1024"):
    m = pipeline.models[key]
    fwd = m.forward

    def first_call(x, t, cond, *args, __fwd=fwd, __key=key, **kw):
        out = __fwd(x, t, cond, *args, **kw)
        if __key not in rec["flow_calls"]:
            rec["flow_calls"][__key] = {"x": cpu(x), "t": cpu(t), "cond": cpu(cond), "kwargs": cpu(kw),
                                       "out": cpu(out)}
        return out
    m.forward = first_call

img = Image.open(a.image)
pre = pipeline.preprocess_image(img)
rec["preprocessed"] = np.array(pre)
if a.fov is None:
    tmp = a.out + ".pre.png"
    pre.save(tmp)
    moge = inf.load_moge_model(device="cuda")
    camera = inf.get_camera_params_wild_moge(tmp, moge, device="cuda", mesh_scale=1.0, extend_pixel=0,
                                             image_resolution=512)
    moge.cpu(); del moge; torch.cuda.empty_cache(); os.remove(tmp)
else:
    grid_point = torch.tensor([-1.0, 0.0, 0.0])
    d = inf.distance_from_fov(a.fov, grid_point, torch.tensor([0, 511]), 1.0, 512)["distance_from_x"]
    camera = {"camera_angle_x": a.fov, "distance": d, "mesh_scale": 1.0}
rec["camera"] = camera
torch.manual_seed(42)
sp = lambda steps, g, r, t: {"steps": steps, "guidance_strength": g, "guidance_rescale": r, "rescale_t": t}
meshes, (shape_slat, tex_slat, res) = pipeline.run(
    pre, camera_params=camera, seed=42,
    sparse_structure_sampler_params=sp(12, 7.5, 0.7, 5.0), shape_slat_sampler_params=sp(12, 7.5, 0.5, 3.0),
    tex_slat_sampler_params=sp(12, 1.0, 0.0, 3.0), preprocess_image=False, return_latent=True,
    pipeline_type="1024_cascade", max_num_tokens=49152)
rec["shape_slat"], rec["tex_slat"], rec["res"] = cpu(shape_slat), cpu(tex_slat), res
m = meshes[0]
rec["mesh"] = {"vertices": m.vertices.cpu(), "faces": m.faces.cpu()}
torch.save(rec, a.out)
print("saved", a.out, {k: (len(v) if isinstance(v, (list, dict)) else getattr(v, "shape", v)) for k, v in rec.items()})
