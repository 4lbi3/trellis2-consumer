"""Compare the fork's Pixal3D port with a reference dump of the original code (tests/pixal3d/ref_dump.py).

Run in the fork's environment from the repo root:  python tests/pixal3d/port_compare.py REF.pt OUT.json [--paths P.json]
P.json: {"pixal3d": dir with pipeline.json + ckpts/, "trellis2": TRELLIS.2-4B snapshot, "image_large":
TRELLIS-image-large snapshot, "dino": facebook/dinov3 snapshot, "birefnet": BiRefNet snapshot, "naf": naf_release.pth}
Checks, each on the reference's own inputs:
  1. conditioning: every (global, proj) the original computed, recomputed by the port at the same voxels;
  2. flow models: the first forward call of each of the 4 models, same x / t / cond -> output;
  3. end to end: same preprocessed image, camera and seed -> sparse structure, latents, mesh size.
Reports max abs and relative differences; nothing is asserted (the numbers go to the report).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("out")
ap.add_argument("--paths", required=True)
ap.add_argument("--skip-e2e", action="store_true")
a = ap.parse_args()
paths = json.loads(Path(a.paths).read_text())
ref = torch.load(a.ref, weights_only=False)
from PIL import Image
from models.pixal3d.build import build_pipeline
from models.pixal3d.flow import ProjCond
from trellis2.modules.sparse import SparseTensor

res = {"ref": a.ref}


def diff(x, y):
    x, y = x.float().cpu(), y.float().cpu()
    d = (x - y).abs()
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_max": float(y.abs().max()),
            "rel_max": float(d.max() / max(float(y.abs().max()), 1e-12)), "shape": list(y.shape)}


t0 = time.time()
pipe = build_pipeline(paths["pixal3d"], paths["trellis2"], paths["image_large"], paths["dino"], paths["birefnet"],
                      paths["naf"])
res["load_s"] = round(time.time() - t0, 1)
pre = Image.fromarray(ref["preprocessed"])
camera = ref["camera"]
pipe.conditioner.set_image(pre)
dev = pipe.device

# 1. conditioning
stage_of = {("get_proj_cond_ss", None): "ss"}
cond_rows = []
names = iter(["shape_512", "shape_1024", "tex_1024"])
for c in ref["conds"]:
    if c["fn"] == "get_proj_cond_ss":
        r = 16
        ar = torch.arange(r)
        cells = torch.stack(torch.meshgrid(ar, ar, ar, indexing="ij"), -1).reshape(-1, 3)
        g, p = pipe.conditioner("ss", cells, camera)
        cond_rows.append({"stage": "ss", "global": diff(g, c["cond"]["global"]), "proj": diff(p, c["cond"]["proj"][0])})
    else:
        stage = next(names)
        coords = c["cond"]["proj"]["coords"]
        g, p = pipe.conditioner(stage, coords[:, 1:].long(), camera, grid_override=c["grid"])
        cond_rows.append({"stage": stage, "voxels": int(coords.shape[0]), "grid": c["grid"],
                          "global": diff(g, c["cond"]["global"]), "proj": diff(p, c["cond"]["proj"]["feats"])})
    torch.cuda.empty_cache()
res["conditioning"] = cond_rows
print(json.dumps(cond_rows, indent=1), flush=True)


def to_dev(x):
    if isinstance(x, dict) and "feats" in x and "coords" in x:
        return SparseTensor(feats=x["feats"].to(dev), coords=x["coords"].to(dev))
    if torch.is_tensor(x):
        return x.to(dev)
    return x


# 2. flow models, first call
flow_rows = {}
with torch.no_grad():
    for key, call in ref["flow_calls"].items():
        m = pipe.models[key]
        cond = call["cond"]
        proj = to_dev(cond["proj"])
        c = ProjCond(to_dev(cond["global"]), proj)
        kw = {k: to_dev(v) for k, v in call["kwargs"].items()}
        m.to(dev)
        out = m(to_dev(call["x"]), to_dev(call["t"]), c, **kw)
        m.cpu()
        o = out.feats if hasattr(out, "feats") else out
        r = call["out"]["feats"] if isinstance(call["out"], dict) else call["out"]
        flow_rows[key] = diff(o, r)
        torch.cuda.empty_cache()
res["flow_first_call"] = flow_rows
print(json.dumps(flow_rows, indent=1), flush=True)

# 3. end to end
if not a.skip_e2e:
    pipe.conditioner.set_image(None)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    meshes, (shape_slat, tex_slat, r) = pipe.run(pre, camera, seed=42, preprocess_image=False, return_latent=True)
    res["e2e_s"] = round(time.time() - t0, 1)
    res["e2e_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["e2e_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    ref_c, our_c = ref["shape_slat"]["coords"], shape_slat.coords.cpu()
    a_set = {tuple(x) for x in ref_c.tolist()}
    b_set = {tuple(x) for x in our_c.tolist()}
    res["hr_res"] = [ref["res"], r]
    res["hr_voxels"] = [len(a_set), len(b_set)]
    res["hr_voxel_iou"] = len(a_set & b_set) / max(len(a_set | b_set), 1)
    ss_a = {tuple(x) for x in ref["ss_coords"].tolist()}
    res["mesh_faces"] = [int(ref["mesh"]["faces"].shape[0]), int(meshes[0].faces.shape[0])]
    if a_set == b_set:
        ia = torch.argsort(ref_c[:, 1] * 2**20 + ref_c[:, 2] * 2**10 + ref_c[:, 3])
        ib = torch.argsort(our_c[:, 1] * 2**20 + our_c[:, 2] * 2**10 + our_c[:, 3])
        res["shape_slat"] = diff(shape_slat.feats.cpu()[ib], ref["shape_slat"]["feats"][ia])
        res["tex_slat"] = diff(tex_slat.feats.cpu()[ib], ref["tex_slat"]["feats"][ia])
    print({k: res[k] for k in ("e2e_s", "e2e_peak_alloc_gib", "hr_res", "hr_voxels", "hr_voxel_iou", "mesh_faces")})
Path(a.out).write_text(json.dumps(res, indent=1))
print("saved", a.out)
