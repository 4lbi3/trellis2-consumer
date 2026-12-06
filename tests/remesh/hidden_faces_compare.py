"""Before/after of a fix to the hidden-face removal or the guarded projection on real images. GPU.

Usage: source env.sh && python tests/remesh/hidden_faces_compare.py --out DIR --postprocess FILE [--remeshing FILE]
           [--pipeline 512|1024] [--faces 500000] [--texture-size 2048] [--project 1.0] IMAGE...
       ... --mesh MESH [--mesh MESH ...] [--resolution 512] [--faces 200000] IMAGE...   (one mesh per image)
Each image is generated once with the normal mode's options (seed 42, 12 steps, the UI's recommended faces and texture
size, hidden faces dropped). The decoded mesh is then exported twice in the same process, from the same copy: "before"
with the installed o_voxel / cumesh code, "after" with the functions of FILE (a patched postprocess.py: _hidden_faces
and _mark_large_faces; a patched remeshing.py: _guarded_projection, used with --project > 0). The order of the two
exports alternates from one image to the next. With --mesh the images are not generated: each mesh is textured
with the staged texturer "TRELLIS.2 texture on any mesh" (remesh on, its default) and the image, and that texturer's
export runs twice the same way. Recorded per export: seconds, allocated peak, the faces found hidden
(and which), the source triangles over 2 cells and the occupancy cells they add, the projection stats and the faces
out of its bounds. Then the two GLBs are compared, from 26 orthographic directions at 512 px: silhouette IoU, see-
through pixels (inside both silhouettes, the after surface more than 2 voxels deeper than the before one: a new
opening), the distance from the after surface to the before one, boundary edges.

Thresholds (fixed before the run; "voxel" = 1/512 of the unit box):
  T1 silhouette IoU >= 0.999 in every view
  T2 see-through pixels <= 0.1% of the silhouette in every view, and no see-through cluster of 9 or more connected
     pixels in any view (a new opening visible from outside)
  T3 distance after -> before: p99 <= 1 voxel
  T4 export time: after <= before + max(5%, 2 s); allocated peak: after <= before + 64 MiB
When the hidden-face masks are equal and the inputs of the visibility test are the same bytes, the GLBs must be equal
(any other difference is noise of the run, reported as such). Writes DIR/results.json; prints PASS or FAIL.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VOXEL = 1 / 512
IOU_MIN, SEE_THROUGH_MAX, P99_MAX = 0.999, 0.001, 1 * VOXEL
TIME_SLACK, TIME_SLACK_S, PEAK_SLACK = 0.05, 2.0, 64 << 20
VIEWS_RES = 512
STATE = {"mode": None, "rec": None}


def sync():
    torch.cuda.synchronize()


def md5(*tensors):
    h = hashlib.md5()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_hooks(postprocess_file, remeshing_file):
    import o_voxel.postprocess as installed
    import cumesh.remeshing as installed_remesh
    fixed = load_module("postprocess_fixed", postprocess_file)
    mark = fixed._mark_large_faces

    def mark_recorded(occ, *a, **k):
        before = int(occ.sum())
        sync()
        t = time.time()
        mark(occ, *a, **k)
        sync()
        STATE["rec"]["mark_seconds"] = round(time.time() - t, 3)
        STATE["rec"]["cells_added"] = int(occ.sum()) - before

    def hidden(vertices, faces, orig_vertices, orig_faces, grid=512, **k):
        rec = STATE["rec"]
        rec["visibility_input_md5"] = md5(vertices, faces, orig_vertices, orig_faces)
        tri = orig_vertices[orig_faces.long()]
        longest = torch.stack([(tri[:, i] - tri[:, (i + 1) % 3]).norm(dim=1) for i in range(3)], 1).amax(1) * grid
        rec["source_faces"] = int(orig_faces.shape[0])
        rec["source_faces_over_2_cells"] = int((longest > 2).sum())
        rec["source_longest_edge_cells"] = round(float(longest.max()), 2)
        del tri, longest
        fixed._mark_large_faces = mark_recorded if STATE["mode"] == "after" else (lambda *a, **kw: None)
        sync()
        t = time.time()
        mask = fixed._hidden_faces(vertices, faces, orig_vertices, orig_faces, grid=grid, **k)
        sync()
        rec["hidden_seconds"] = round(time.time() - t, 3)
        rec["faces_tested"] = int(faces.shape[0])
        rec["hidden"] = int(mask.sum())
        rec["mask"] = mask.cpu()
        return mask

    installed._hidden_faces = hidden
    if remeshing_file:
        fixed_remesh = load_module("cumesh.remeshing_fixed", remeshing_file)
        old_gp = installed_remesh._guarded_projection

        def projection(v, f, target, factor, **k):
            gp = fixed_remesh._guarded_projection if STATE["mode"] == "after" else old_gp
            sync()
            t = time.time()
            nv, stats = gp(v, f, target, factor, **k)
            sync()
            fl = f.long()
            n = lambda x: torch.linalg.cross(x[fl[:, 1]] - x[fl[:, 0]], x[fl[:, 2]] - x[fl[:, 0]], dim=-1)
            n0, n1 = n(v), n(nv)
            a0 = n0.norm(dim=1)
            out = (a0 > 0) & (((n0 * n1).sum(1) <= 0) | (n1.norm(dim=1) < 0.1 * a0))
            STATE["rec"]["projection"] = {**stats, "seconds": round(time.time() - t, 3),
                                          "faces_out_of_bounds": int(out.sum()), "faces": int(fl.shape[0])}
            return nv, stats

        installed_remesh._guarded_projection = projection


def mesh_to_cpu(mesh):
    saved = copy.copy(mesh)
    for k, v in vars(mesh).items():
        if torch.is_tensor(v):
            setattr(saved, k, v.detach().cpu().clone())
    return saved


def mesh_to_gpu(saved):
    mesh = copy.copy(saved)
    for k, v in vars(saved).items():
        if torch.is_tensor(v):
            setattr(mesh, k, v.cuda())
    return mesh


# --------------------------------------------------------------------------------------------- metrics

def load_glb(path):
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def boundary_edges(v, f):
    _, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    w = inv.reshape(-1)[f]
    w = w[(w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 0] != w[:, 2])]
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def directions():
    return [np.array(d, float) / np.linalg.norm(d) for d in
            [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]]


def render(ctx, v, f, d):
    """Orthographic mask and depth (distance along the view direction, nearer = smaller) looking along -d."""
    import nvdiffrast.torch as dr
    z = torch.tensor(d, dtype=torch.float32, device="cuda")
    helper = torch.tensor([0.0, 0.0, 1.0] if abs(d[1]) > 0.9 else [0.0, 1.0, 0.0], device="cuda")
    x = torch.nn.functional.normalize(torch.linalg.cross(helper, z, dim=0), dim=0)
    y = torch.linalg.cross(z, x, dim=0)
    depth = -(v @ z)
    clip = torch.cat([v @ torch.stack([x, y], 1) / 0.9, (depth / 2)[:, None], torch.ones_like(v[:, :1])], 1)
    rast, _ = dr.rasterize(ctx, clip[None].contiguous(), f, resolution=[VIEWS_RES, VIEWS_RES])
    mask = rast[0, ..., 3] > 0
    return mask, rast[0, ..., 2] * 2


def compare_glbs(before, after):
    import nvdiffrast.torch as dr
    import igl
    vb, fb = load_glb(before)
    va, fa = load_glb(after)
    ctx = dr.RasterizeCudaContext()
    tb = (torch.tensor(vb, dtype=torch.float32, device="cuda"), torch.tensor(fb, dtype=torch.int32, device="cuda"))
    ta = (torch.tensor(va, dtype=torch.float32, device="cuda"), torch.tensor(fa, dtype=torch.int32, device="cuda"))
    import scipy.ndimage
    ious, see, clusters = [], [], []
    for d in directions():
        mb, db = render(ctx, *tb, d)
        ma, da = render(ctx, *ta, d)
        union = (mb | ma).sum().item()
        ious.append((mb & ma).sum().item() / max(union, 1))
        through = mb & ma & (da > db + 2 * VOXEL)
        see.append(through.sum().item() / max(mb.sum().item(), 1))
        labels, count = scipy.ndimage.label(through.cpu().numpy())
        sizes = np.bincount(labels.ravel())[1:] if count else np.zeros(0, int)
        clusters.append(int((sizes >= 9).sum()))
    rng = np.random.default_rng(0)
    tri = va[fa]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fid = rng.choice(len(fa), size=200_000, p=area / area.sum())
    r1, r2 = rng.random(len(fid)), rng.random(len(fid))
    s = np.sqrt(r1)
    pts = (tri[fid] * np.stack([1 - s, s * (1 - r2), s * r2], 1)[:, :, None]).sum(1)
    tree = igl.AABB()
    tree.init(np.ascontiguousarray(vb), np.ascontiguousarray(fb))
    sq, _, _ = tree.squared_distance(np.ascontiguousarray(vb), np.ascontiguousarray(fb), np.ascontiguousarray(pts))
    dist = np.sqrt(sq)
    return {"faces_before": int(len(fb)), "faces_after": int(len(fa)),
            "boundary_edges_before": boundary_edges(vb, fb), "boundary_edges_after": boundary_edges(va, fa),
            "iou_min": round(min(ious), 6), "see_through_max": round(max(see), 6),
            "see_through_clusters_max": max(clusters),
            "dist_p99_voxels": round(float(np.percentile(dist, 99)) / VOXEL, 3),
            "dist_max_voxels": round(float(dist.max()) / VOXEL, 3)}


# --------------------------------------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--postprocess", required=True)
    ap.add_argument("--remeshing", default=None)
    ap.add_argument("--pipeline", default="512")
    ap.add_argument("--faces", type=int, default=500_000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--project", type=float, default=0.0, help="remesh_project (> 0 exercises the guarded projection)")
    ap.add_argument("--mesh", action="append", default=[], help="texture this mesh (one per image) instead of generating")
    ap.add_argument("--resolution", type=int, default=1024, help="with --mesh: the texturer's latent resolution")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import engine as engine_module
    install_hooks(a.postprocess, a.remeshing)
    if a.mesh:
        if len(a.mesh) != len(a.images):
            sys.exit("--mesh: one mesh per image")
        from PIL import Image
        from stages.artifacts import Job
        from stages.registry import REGISTRY, Runtime, TextureParams, discover
        reg, runtime = discover(REGISTRY), Runtime()
        export = engine_module.Engine.export_glb      # the texturer's engine: patched on the class
    else:
        engine = engine_module.Engine(pipelines=[a.pipeline], stream=True, profile="low-vram", rembg="birefnet",
                                      rembg_dtype="fp16", chunk_norm=True, session=out / "session")
        export = engine.export_glb
    results = []
    for index, image in enumerate(a.images):
        name = f"mesh{a.resolution}_{Path(a.mesh[index]).stem}" if a.mesh else f"{a.pipeline}_{Path(image).stem}"
        case = {"case": name, "image": Path(image).name, "pipeline": "mesh" if a.mesh else a.pipeline, "faces": a.faces,
                "texture_size": a.texture_size, "remesh_project": a.project, "runs": {}}
        order = ("before", "after") if index % 2 == 0 else ("after", "before")

        def twice(*args, **kw):
            self_args, (hold, output) = args[:-2], args[-2:]
            saved = mesh_to_cpu(hold.pop())
            torch.cuda.empty_cache()
            used = None
            for mode in order:
                STATE["mode"], STATE["rec"] = mode, {}
                sync()
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                used = export(*self_args, [mesh_to_gpu(saved)], out / f"{name}_{mode}.glb", **kw)
                sync()
                rec = STATE["rec"]
                rec["export_seconds"] = round(time.time() - t, 2)
                rec["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
                case["runs"][mode] = rec
                torch.cuda.empty_cache()
            shutil.copy(out / f"{name}_after.glb", output)
            return used

        try:
            if a.mesh:
                engine_module.Engine.export_glb = twice
                job = Job.create(out / "jobs", Image.open(image), reg, runtime, name=name)
                bg = job.run_background(reg.default("background").key)
                shape = job.add_mesh(a.mesh[index])
                params = TextureParams(seed=42, texture_size=a.texture_size, faces=a.faces,
                                       extra={"resolution": a.resolution, "remesh": True})
                job.run_texture("trellis2_mesh", params, shape=shape, background=bg)
            else:
                engine.export_glb = twice
                engine.generate(image, out / f"{name}_engine.glb", pipeline=a.pipeline, seed=42, steps=12,
                                texture_size=a.texture_size, decimation=a.faces, remove_hidden=True,
                                remesh_project=a.project)
        except Exception as e:
            case["error"] = repr(e)
            results.append(case)
            print(f"{name}: ERROR {e!r}", flush=True)
            continue
        b, f = case["runs"]["before"], case["runs"]["after"]
        mb, mf = b.pop("mask", None), f.pop("mask", None)
        if mb is not None and mf is not None and b["visibility_input_md5"] == f["visibility_input_md5"]:
            case["newly_hidden"] = int((mf & ~mb).sum())
            case["no_longer_hidden"] = int((mb & ~mf).sum())
        case["glb_equal"] = (out / f"{name}_before.glb").read_bytes() == (out / f"{name}_after.glb").read_bytes()
        case["metrics"] = compare_glbs(out / f"{name}_before.glb", out / f"{name}_after.glb")
        m = case["metrics"]
        checks = {"T1_iou": m["iou_min"] >= IOU_MIN, "T2_see_through": m["see_through_max"] <= SEE_THROUGH_MAX,
                  "T2_no_new_openings": m["see_through_clusters_max"] == 0,
                  "T3_dist_p99": m["dist_p99_voxels"] * VOXEL <= P99_MAX,
                  "T4_time": f["export_seconds"] <= b["export_seconds"] + max(TIME_SLACK * b["export_seconds"],
                                                                               TIME_SLACK_S),
                  "T4_peak": (f["peak_allocated_mib"] - b["peak_allocated_mib"]) * 2**20 <= PEAK_SLACK}
        if "projection" in f:
            checks["projection_in_bounds"] = f["projection"]["faces_out_of_bounds"] == 0
        case["checks"] = checks
        case["pass"] = all(checks.values())
        results.append(case)
        (out / "results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(case), flush=True)
    ok = all(c.get("pass") for c in results)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
