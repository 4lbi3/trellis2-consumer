"""Export of a saved decoder output with per-phase GPU peaks (PyTorch and whole device) and the GLB hash.

python tests/memory/export_check.py LATENTS.pt OUT_DIR [--cap GIB] [--label NAME]

LATENTS.pt comes from tests/tiling/dump_latents.py. The first run decodes it and keeps the decoded
mesh next to it (LATENTS.mesh.pt), so that later runs, also with another build of the extensions
(run it with the Python environment of the build under test), export exactly the same input. Writes
OUT_DIR/NAME.glb and OUT_DIR/NAME.json (stages, phases, GLB md5)."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))


class _Mesh:
    pass


def decoded_mesh(eng, lat_path):
    import torch
    cache = Path(str(lat_path).replace(".pt", "") + ".mesh.pt")
    if cache.exists():
        d = torch.load(cache)
    else:
        from trellis2.modules.sparse import SparseTensor
        lat = torch.load(lat_path)
        dev = torch.device("cuda")
        with torch.no_grad():
            m = eng.pipe.decode_latent(SparseTensor(lat["shape_feats"].to(dev), lat["shape_coords"].to(dev)),
                                       SparseTensor(lat["tex_feats"].to(dev), lat["tex_coords"].to(dev)),
                                       lat["resolution"])[0]
        d = {"vertices": m.vertices.cpu(), "faces": m.faces.cpu(), "attrs": m.attrs.cpu(), "coords": m.coords.cpu(),
             "voxel_size": float(m.voxel_size)}
        del m
        torch.save(d, cache)
        torch.cuda.empty_cache()
    mesh = _Mesh()
    mesh.vertices, mesh.faces, mesh.voxel_size = d["vertices"], d["faces"], d["voxel_size"]
    mesh.attrs, mesh.coords = d["attrs"].cuda(), d["coords"].cuda()
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latents")
    ap.add_argument("out_dir")
    ap.add_argument("--cap", type=float, default=None, help="cap the PyTorch allocator at this many GiB")
    ap.add_argument("--label", default="export")
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--decimation", type=int, default=200000)
    a = ap.parse_args()
    import torch
    if a.cap:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.cap / total))
    from engine import Engine, Timer, plain_segments_where_paged
    import cumesh.remeshing
    eng = Engine(pipelines=[torch.load(a.latents)["pipeline"]])
    mesh = decoded_mesh(eng, a.latents)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    glb = out / f"{a.label}.glb"
    timer = Timer()
    saved = cumesh.remeshing.remesh_narrow_band_dc
    cumesh.remeshing.remesh_narrow_band_dc = timer.phase("remesh", saved)
    t = time.time()
    try:
        with torch.no_grad(), timer("export_glb"), plain_segments_where_paged():
            hold = [mesh]
            del mesh
            eng.export_glb(hold, glb, texture_size=a.texture_size, decimation=a.decimation)
        ok = True
    except torch.OutOfMemoryError as e:
        ok = False
        print(f"OUT OF MEMORY: {str(e)[:300]}")
    finally:
        cumesh.remeshing.remesh_narrow_band_dc = saved
    rep = {"label": a.label, "ok": ok, "seconds": round(time.time() - t, 1), "cap": a.cap,
           "stages": timer.rows, "phases": timer.phases,
           "glb_md5": hashlib.md5(glb.read_bytes()).hexdigest() if ok else None,
           "cumesh": os.path.dirname(cumesh.__file__)}
    (out / f"{a.label}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("label", "ok", "seconds", "glb_md5")}))
    for r in timer.rows + timer.phases:
        print({k: v for k, v in r.items() if k in ("stage", "phase", "seconds", "peak_alloc_gib", "peak_reserved_gib",
                                                     "device_peak_gib", "device_used_end_gib")})


if __name__ == "__main__":
    main()
