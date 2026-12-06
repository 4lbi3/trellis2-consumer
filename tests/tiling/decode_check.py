"""Decode saved latents (tests/tiling/dump_latents.py) with whole-object and tiled decoders, compare
the outputs bitwise and report the GPU memory peak of each decoder.

python tests/tiling/decode_check.py LATENTS.pt [--budgets 2e6,1e6] [--ref-off] [--save OUT.pt]

For every budget it runs decode_shape_slat and decode_tex_slat with TRELLIS_DECODE_TILES=force and
TRELLIS_DECODE_TILE_VOXELS=budget and compares vertices, faces, subdivisions, texture voxel coordinates
and features with the whole-object run (TRELLIS_DECODE_TILES=off). Exit code 1 if anything differs.
The comparison is bitwise: every field present, same number and order of subdivision levels, same shape and dtype, same bytes
(so +0 vs -0 differ). With --no-off and no --against nothing is compared: the verdict is "non confrontato" (console and JSON), never
IDENTICAL, and the run only measures; --verify turns that case into an error before anything is loaded."""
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


TENSORS = ("vertices", "faces", "tex_coords", "tex_feats")
LISTS = ("subs", "subs_coords")
NOT_COMPARED = "non confrontato"     # verdict when there is nothing to compare with: never "IDENTICAL"


def _bytes(t):
    import torch
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _compare_tensor(x, y):
    """Why two tensors are not the same, or None when shape, dtype and every byte agree (+0 and -0 differ)."""
    import torch
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        return f"not tensors: {type(x).__name__} vs {type(y).__name__}"
    if x.shape != y.shape:
        return f"shape {tuple(x.shape)} vs {tuple(y.shape)}"
    if x.dtype != y.dtype:
        return f"dtype {x.dtype} vs {y.dtype}"
    bx, by = _bytes(x), _bytes(y)
    if torch.equal(bx, by):
        return None
    n_elem = max(x.numel(), 1)
    per = bx.numel() // n_elem
    rows = (bx != by).reshape(n_elem, per).any(dim=1).reshape(x.shape)
    n = int(rows.any(dim=-1).sum()) if x.ndim > 1 else int(rows.sum())
    try:
        md = float((x.double() - y.double()).abs().nan_to_num(nan=0.0, posinf=0.0).max())
    except (RuntimeError, TypeError):
        md = float("nan")
    return f"{n} rows differ in bytes, max abs diff {md:g}"


def compare(a, b):
    """Bitwise comparison of two decoder outputs; {} only if every field is present and equal in
    shape, dtype and bytes, and the subdivision levels are the same number in the same order."""
    diffs = {}
    for name, side in (("first", a), ("second", b)):
        if not isinstance(side, dict):
            return {name: f"missing output: {type(side).__name__}"}
    for k in TENSORS + LISTS:
        for name, side in (("first", a), ("second", b)):
            if k not in side:
                diffs[k] = f"field missing in the {name} output"
    if diffs:
        return diffs
    for k in TENSORS:
        why = _compare_tensor(a[k], b[k])
        if why:
            diffs[k] = why
    for name, side in (("first", a), ("second", b)):
        if not all(isinstance(side[k], (list, tuple)) for k in LISTS):
            return {**diffs, "subs": f"subs/subs_coords not lists in the {name} output"}
        if len(side["subs"]) != len(side["subs_coords"]):
            return {**diffs, "subs": f"{len(side['subs'])} levels but {len(side['subs_coords'])} coords in the {name} output"}
    if len(a["subs"]) != len(b["subs"]):
        diffs["subs"] = f"{len(a['subs'])} levels vs {len(b['subs'])}"
        return diffs
    for i in range(len(a["subs"])):
        for k, key in (("subs", f"subs{i}"), ("subs_coords", f"subs_coords{i}")):
            why = _compare_tensor(a[k][i], b[k][i])
            if why:
                diffs[key] = why
    return diffs


def judge(res, ref=None, other=None):
    """(verdict, diffs) of one run: "identical" / "differs" / NOT_COMPARED when no reference is available.
    `ref` is the whole-object run, `other` the file of --against."""
    sources = [("", ref), (" (vs ref)", other)]
    sources = [(tag, s) for tag, s in sources if s is not None]
    if not sources:
        return NOT_COMPARED, None
    diffs = {}
    for tag, s in sources:
        diffs.update({f"{k}{tag}": v for k, v in compare(s, res).items()})
    return ("differs" if diffs else "identical"), diffs


def summary(verdicts):
    """Overall verdict: any difference wins; "identical" only if every run was compared."""
    if "differs" in verdicts:
        return "differs"
    if verdicts and all(v == "identical" for v in verdicts):
        return "identical"
    return NOT_COMPARED


def check_args(a):
    """Reasons the invocation cannot work, found before the long run (loading, GPU)."""
    err = []
    has_ref = (not a.no_off) or bool(a.against)
    budgets = [b for b in (a.budgets or "").split(",") if b]
    if a.save_ref and a.no_off:
        err.append("--save-ref saves the whole-object run: it cannot be combined with --no-off")
    if a.against and not Path(a.against).is_file():
        err.append(f"--against: {a.against} is not a file")
    if a.verify and not has_ref:
        err.append("--verify needs a reference: run the whole-object decode (drop --no-off) or give --against")
    if a.verify and has_ref and not budgets and not (a.against and not a.no_off):
        err.append("--verify has nothing to compare: give --budgets")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latents")
    ap.add_argument("--budgets", default="2e6,5e5")
    ap.add_argument("--pipeline", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-ref", default=None, help="save the whole-object outputs (e.g. from main) and stop")
    ap.add_argument("--no-off", action="store_true", help="skip the whole-object run (too large); without --against it only measures")
    ap.add_argument("--against", default=None, help="also compare every run with outputs saved by --save-ref")
    ap.add_argument("--verify", action="store_true", help="fail at once if no reference is available to compare with")
    a = ap.parse_args()
    err = check_args(a)
    if err:
        ap.error("; ".join(err))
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
    verdicts = []
    other = torch.load(a.against) if a.against else None
    if other is not None and ref is not None:
        v, d = judge(ref, other=other)
        print(f"[off vs {os.path.basename(a.against)}] {'IDENTICAL' if v == 'identical' else d}", flush=True)
        report["runs"]["off"]["verdict"] = v
        report["runs"]["off"]["diffs_vs_ref"] = d
        verdicts.append(v)
    elif ref is None and other is None:
        print(f"[measure only] no reference (--no-off without --against): outputs are {NOT_COMPARED}", flush=True)
    for b in (a.budgets.split(",") if a.budgets else []):
        os.environ["TRELLIS_DECODE_TILES"] = "force"
        if b == "auto":   # tile size from the usable GPU memory
            os.environ.pop("TRELLIS_DECODE_TILE_VOXELS", None)
        else:
            os.environ["TRELLIS_DECODE_TILE_VOXELS"] = str(int(float(b)))
        td.STATS.clear()
        res, st = run(pipe, lat, f"tiles {b}")
        st["tiling"] = list(td.STATS)
        v, d = judge(res, ref, other)
        st["verdict"] = v
        st["diffs"] = d      # None, not {}, when nothing was compared
        report["runs"][b] = st
        import lean_decoder
        print(f"[tiles {b}] marks {lean_decoder.PROFILE_MARKS}", flush=True)
        lean_decoder.PROFILE_MARKS.clear()
        print(f"[tiles {b}] tiling {td.STATS} -> {'IDENTICAL' if v == 'identical' else (d if v == 'differs' else NOT_COMPARED)}", flush=True)
        verdicts.append(v)
        del res
    report["verdict"] = summary(verdicts)
    print(f"[verdict] {report['verdict'].upper() if report['verdict'] != NOT_COMPARED else NOT_COMPARED}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    sys.exit(1 if report["verdict"] == "differs" else 0)


if __name__ == "__main__":
    main()
