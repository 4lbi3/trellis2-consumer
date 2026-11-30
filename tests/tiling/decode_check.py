"""Decode saved latents (tests/tiling/dump_latents.py) with whole-object and tiled decoders, compare
the outputs bitwise and report the GPU memory peak of each decoder.

python tests/tiling/decode_check.py LATENTS.pt [--budgets 2e6,1e6] [--ref-off] [--save OUT.pt]

For every budget it runs decode_shape_slat and decode_tex_slat with TRELLIS_DECODE_TILES=force and
TRELLIS_DECODE_TILE_VOXELS=budget and compares vertices, faces, subdivisions, texture voxel coordinates
and features with the whole-object run (TRELLIS_DECODE_TILES=off). Exit code 1 if anything differs."""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("TILING_CHECK_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))


def gib(b):
    return round(b / 2**30, 3)


def run(pipe, lat, label):
    import torch
    from trellis2.modules.sparse import SparseTensor
    dev = torch.device("cuda")
    out = {}
    shape = SparseTensor(lat["shape_feats"].to(dev), lat["shape_coords"].to(dev))
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out["shape_base"] = gib(base)
    t = time.time()
    with torch.no_grad():
        meshes, subs = pipe.decode_shape_slat(shape, lat["resolution"])
    torch.cuda.synchronize()
    out["shape_s"] = round(time.time() - t, 2)
    out["shape_peak_alloc"] = gib(torch.cuda.max_memory_allocated() - base)
    out["shape_peak_reserved"] = gib(torch.cuda.max_memory_reserved())
    res = {"vertices": meshes[0].vertices.cpu(), "faces": meshes[0].faces.cpu(),
           "subs": [s.feats.cpu() for s in subs], "subs_coords": [s.coords.cpu() for s in subs]}
    for m in meshes:
        m.vertices = m.vertices.cpu(); m.faces = m.faces.cpu()
    del shape
    tex = SparseTensor(lat["tex_feats"].to(dev), lat["tex_coords"].to(dev))
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out["tex_base"] = gib(base)
    t = time.time()
    with torch.no_grad():
        vox = pipe.decode_tex_slat(tex, subs)
    torch.cuda.synchronize()
    out["tex_s"] = round(time.time() - t, 2)
    out["tex_peak_alloc"] = gib(torch.cuda.max_memory_allocated() - base)
    out["tex_peak_reserved"] = gib(torch.cuda.max_memory_reserved())
    res["tex_coords"] = vox.coords.cpu()
    res["tex_feats"] = vox.feats.cpu()
    out["voxels"] = int(vox.coords.shape[0])
    out["faces"] = int(res["faces"].shape[0])
    del vox, subs, tex, meshes
    torch.cuda.empty_cache()
    print(f"[{label}] {json.dumps(out)}", flush=True)
    return res, out


def compare(a, b):
    import torch
    diffs = {}
    for k in ("vertices", "faces", "tex_coords", "tex_feats"):
        if a[k].shape != b[k].shape:
            diffs[k] = f"shape {tuple(a[k].shape)} vs {tuple(b[k].shape)}"
        elif not torch.equal(a[k], b[k]):
            n = int((a[k] != b[k]).any(dim=-1).sum()) if a[k].ndim > 1 else int((a[k] != b[k]).sum())
            md = float((a[k].double() - b[k].double()).abs().max())
            diffs[k] = f"{n} rows differ, max abs diff {md:g}"
    for i, (x, y) in enumerate(zip(a["subs"], b["subs"])):
        if x.shape != y.shape or not torch.equal(x, y) or not torch.equal(a["subs_coords"][i], b["subs_coords"][i]):
            diffs[f"subs{i}"] = "differ"
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latents")
    ap.add_argument("--budgets", default="2e6,5e5")
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-ref", default=None, help="save the whole-object outputs (e.g. from main) and stop")
    ap.add_argument("--no-off", action="store_true", help="skip the whole-object run (too large)")
    ap.add_argument("--against", default=None, help="also compare every run with outputs saved by --save-ref")
    a = ap.parse_args()
    import torch
    lat = torch.load(a.latents)
    from engine import Engine
    eng = Engine(pipelines=[a.pipeline or lat["pipeline"]])
    pipe = eng.pipe
    try:
        import tiled_decoder as td
    except ImportError:
        td = None
    report = {"latents": os.path.basename(a.latents), "device": torch.cuda.get_device_name(0), "runs": {}}
    ref = None
    if not a.no_off:
        os.environ["TRELLIS_DECODE_TILES"] = "off"
        ref, st = run(pipe, lat, "off")
        report["runs"]["off"] = st
    if a.save_ref:
        torch.save(ref, a.save_ref)
        return
    ok = True
    other = torch.load(a.against) if a.against else None
    if other is not None and ref is not None:
        d = compare(other, ref)
        print(f"[off vs {os.path.basename(a.against)}] {'IDENTICAL' if not d else d}", flush=True)
        report["runs"]["off"]["diffs_vs_ref"] = d
        ok = ok and not d
    for b in (a.budgets.split(",") if a.budgets else []):
        os.environ["TRELLIS_DECODE_TILES"] = "force"
        if b == "auto":   # tile size from the usable GPU memory
            os.environ.pop("TRELLIS_DECODE_TILE_VOXELS", None)
        else:
            os.environ["TRELLIS_DECODE_TILE_VOXELS"] = str(int(float(b)))
        td.STATS.clear()
        res, st = run(pipe, lat, f"tiles {b}")
        st["tiling"] = list(td.STATS)
        d = compare(ref, res) if ref is not None else {}
        if other is not None:
            d.update({f"{k} (vs ref)": v for k, v in compare(other, res).items()})
        st["diffs"] = d
        report["runs"][b] = st
        import lean_decoder
        print(f"[tiles {b}] marks {lean_decoder.PROFILE_MARKS}", flush=True)
        lean_decoder.PROFILE_MARKS.clear()
        print(f"[tiles {b}] tiling {td.STATS} -> {'IDENTICAL' if not d else d}", flush=True)
        ok = ok and not d
        del res
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
