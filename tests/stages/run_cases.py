"""Run the staged pipeline's texture stage on a list of (image, mesh) cases and record time and memory.

Usage: python tests/stages/run_cases.py CASES.txt OUT_DIR [--texturer trellis2_mesh] [--faces 200000]
           [--texture-size 2048] [--opt resolution=1024] [--opt remesh=true] [--reproject] [--landmarks]
CASES.txt: one case per line, "name image mesh" (whitespace separated; # comments). Each case is a job folder
OUT_DIR/name (background removal with the default model, the mesh added as an uploaded shape, then the texturer).
Writes OUT_DIR/summary.csv and summary.json: seconds, device peak, allocator peak, RSS peak per case and step.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("--texturer", default="trellis2_mesh")
    ap.add_argument("--faces", type=int, default=200_000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--reproject", action="store_true")
    ap.add_argument("--landmarks", action="store_true")
    a = ap.parse_args()
    from PIL import Image
    from stages.artifacts import Job, read_meta
    from stages.cli import _value
    from stages.registry import REGISTRY, Runtime, TextureParams, discover
    reg, runtime = discover(REGISTRY), Runtime()
    extra = {k: _value(v) for k, v in (o.split("=", 1) for o in a.opt)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, full = [], {}
    for line in Path(a.cases).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, image, mesh = line.split()[:3]
        t0 = time.perf_counter()
        row = {"case": name, "ok": 0}
        try:
            root = out / name
            if (root / "input.png").exists():
                job = Job(root, reg, runtime)
            else:
                job = Job.create(out, Image.open(image), reg, runtime, name=name)
            bg = job.latest("background") or job.run_background(reg.default("background").key)
            shape = job.add_mesh(mesh)
            params = TextureParams(seed=a.seed, texture_size=a.texture_size, faces=a.faces, extra=extra)
            tex = job.run_texture(a.texturer, params, shape=shape, background=bg)
            meta = read_meta(tex)
            full[name] = {"texture": meta}
            row.update(ok=1, input_faces=meta["info"].get("input_faces"), seconds=meta["seconds"],
                       device_peak_gib=meta.get("device_peak_gib"), max_rss_gib=meta.get("max_rss_gib"),
                       alloc_peak_gib=max(r["peak_alloc_gib"] for r in meta["stages"]),
                       reserved_peak_gib=max(r["peak_reserved_gib"] for r in meta["stages"]),
                       glb_mib=round(meta["glb_bytes"] / 2**20, 1), glb=str(tex / "model.glb"))
            for r in meta["stages"]:
                row[f"{r['stage']}_s"] = r["seconds"]
                row[f"{r['stage']}_dev"] = r["device_peak_gib"]
            if a.reproject:
                post = job.run_post("reproject", texture=tex, landmarks=a.landmarks)
                pm = read_meta(post)
                full[name]["post"] = pm
                row.update(post_applied=pm["info"].get("applied"), post_s=pm["seconds"],
                           post_dev=pm.get("device_peak_gib"), post_reason=pm["info"].get("reason"))
        except Exception as e:
            traceback.print_exc()
            row["error"] = f"{type(e).__name__}: {e}"
        row["wall_s"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "case", k))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(full, indent=1, default=str))
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
