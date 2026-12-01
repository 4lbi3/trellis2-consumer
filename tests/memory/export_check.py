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


def _site(frames, cpp=False):
    """First frame of the export code (o_voxel, cumesh, engine) that led to an allocation; with cpp,
    the innermost CuMesh C++ function."""
    if cpp:
        for f in frames:
            if "cumesh::" in f.get("name", "") or "cubvh::" in f.get("name", ""):
                return f.get("name", "")[:120]
        for f in frames:
            if f.get("filename", "").endswith(".py") and "torch/" not in f.get("filename", ""):
                return f"{f['filename'].split('/')[-1]}:{f.get('line')} {f.get('name')}"
    for f in frames:
        fn = f.get("filename", "")
        if any(k in fn for k in ("o_voxel", "cumesh", "engine.py", "nvdiffrast")):
            return f"{fn.split('/')[-1]}:{f.get('line')} {f.get('name')}"
    return "other"


def peak_report(snap, top=25, cpp=False):
    """Replay the allocator trace, find the moment of the largest allocated total and print the live
    allocations at that moment grouped by call site."""
    live, total, peak, peak_live = {}, 0, 0, None
    for ev in snap["device_traces"][0]:
        a = ev["action"]
        if a == "alloc":
            live[ev["addr"]] = ev
            total += ev["size"]
            if total > peak:
                peak, peak_live = total, dict(live)
        elif a in ("free_completed",):
            e = live.pop(ev["addr"], None)
            if e is not None:
                total -= e["size"]
    groups = {}
    for e in (peak_live or {}).values():
        k = _site(e.get("frames", []), cpp)
        groups[k] = groups.get(k, 0) + e["size"]
    print(f"peak allocated {peak / 2**30:.2f} GiB; live at the peak by call site:")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {v / 2**30:6.2f} GiB  {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latents")
    ap.add_argument("out_dir")
    ap.add_argument("--cap", type=float, default=None, help="cap the PyTorch allocator at this many GiB")
    ap.add_argument("--label", default="export")
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--decimation", type=int, default=200000)
    ap.add_argument("--simplifier", default=None, help="auto|cumesh|meshopt (builds that have it; default: auto)")
    ap.add_argument("--snapshot", action="store_true", help="record allocations; print what is live at the peak")
    ap.add_argument("--snapshot-remesh", action="store_true",
                    help="record only the remesh call, with C++ frames")
    ap.add_argument("--snapshot-simplify", action="store_true",
                    help="record only the first CuMesh.simplify call, with C++ frames (slow to symbolize)")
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
    if a.snapshot:
        torch.cuda.memory._record_memory_history(max_entries=2_000_000, stacks="python")
    saved = cumesh.remeshing.remesh_narrow_band_dc
    if a.snapshot_remesh:
        def remesh(*args, **kwargs):
            base = torch.cuda.memory_allocated()
            torch.cuda.memory._record_memory_history(max_entries=500_000, stacks="all")
            try:
                return saved(*args, **kwargs)
            finally:
                print(f"remesh: allocated before {base / 2**30:.2f} GiB")
                peak_report(torch.cuda.memory._snapshot(), cpp=True)
                torch.cuda.memory._record_memory_history(enabled=None)
    else:
        remesh = saved
    cumesh.remeshing.remesh_narrow_band_dc = timer.phase("remesh", remesh)
    if a.snapshot_simplify:
        import cumesh as cm
        orig_simplify, done = cm.CuMesh.simplify, []

        def simplify(self, *args, **kwargs):
            if done:
                return orig_simplify(self, *args, **kwargs)
            done.append(1)
            torch.cuda.memory._record_memory_history(max_entries=500_000, stacks="all")
            base = torch.cuda.memory_allocated()
            try:
                return orig_simplify(self, *args, **kwargs)
            finally:
                print(f"first simplify: {self.num_faces} faces after; allocated before {base / 2**30:.2f} GiB")
                peak_report(torch.cuda.memory._snapshot(), cpp=True)
                torch.cuda.memory._record_memory_history(enabled=None)
        cm.CuMesh.simplify = simplify
    t = time.time()
    try:
        with torch.no_grad(), timer("export_glb"), plain_segments_where_paged():
            hold = [mesh]
            del mesh
            eng.export_glb(hold, glb, texture_size=a.texture_size, decimation=a.decimation,
                           **({} if a.simplifier is None else {"simplifier": a.simplifier}))
        ok = True
    except torch.OutOfMemoryError as e:
        ok = False
        print(f"OUT OF MEMORY: {str(e)[:300]}")
    finally:
        cumesh.remeshing.remesh_narrow_band_dc = saved
    if a.snapshot:
        peak_report(torch.cuda.memory._snapshot())
        torch.cuda.memory._record_memory_history(enabled=None)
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
