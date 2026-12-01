"""TRELLIS.2 image -> textured GLB on AMD GPUs (ROCm), tuned for low-memory and integrated GPUs.

Command-line front end of engine.py (see there for the memory optimizations, all lossless).
Usage: source env.sh && python generate.py IMAGE.png OUT.glb [--pipeline 512|1024|1024_cascade]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from download_models import PIPELINES
from engine import MAX_CHART_FACES, MESHOPT_MAX_FACES, REMBG, ROOT, SIMPLIFIERS, Engine


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("output")
    ap.add_argument("--pipeline", default="512", choices=PIPELINES,
                    help="512 (default), 1024 (direct, no 512 models) or 1024_cascade (512 shape -> 1024)")
    ap.add_argument("--profile", default="low-vram", choices=["low-vram", "all-gpu"],
                    help="low-vram: models go to the GPU one at a time (default); all-gpu: everything resident")
    ap.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                    help="weight streaming: no weights in RAM at rest, read from disk straight into GPU "
                         "memory while a model runs (default; requires --profile low-vram)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--decimation", type=int, default=200000, help="target face count of the GLB")
    ap.add_argument("--max-chart-faces", type=int, default=None,
                    help="split UV clusters larger than this before xatlas (0 = never; default %d)" % MAX_CHART_FACES)
    ap.add_argument("--normal-map", action=argparse.BooleanOptionalAction, default=True,
                    help="bake a normal map of the full-resolution surface (default), so low face counts "
                         "keep the fine detail")
    ap.add_argument("--remove-hidden", action=argparse.BooleanOptionalAction, default=True,
                    help="drop the inner surface that remeshing builds inside thick parts, never seen from "
                         "outside, before the final simplification (default)")
    ap.add_argument("--one-sided-remesh", action=argparse.BooleanOptionalAction, default=False,
                    help="remesh only the outer side of the band: no inner surface inside thick parts and "
                         "closed cavities (--no-one-sided-remesh, the default, keeps both sides as before)")
    ap.add_argument("--remesh-project", type=float, default=0.0, metavar="F",
                    help="move the remeshed surface the fraction F (0-1) of the way back from its one-voxel "
                         "offset onto the extracted surface (default 0: keep the offset, previous behavior)")
    ap.add_argument("--simplifier", default="auto", choices=SIMPLIFIERS,
                    help="final simplification of the export: auto (default) = meshoptimizer (CPU) at or below "
                         "%d faces, CuMesh above; cumesh or meshopt force one at any budget" % MESHOPT_MAX_FACES)
    ap.add_argument("--alpha-mask", action=argparse.BooleanOptionalAction, default=False,
                    help="remove transparent backdrops: glTF alphaMode MASK with cutoff 0.1 when the base color has "
                         "transparent texels (default off: the GLB is not touched)")
    ap.add_argument("--bvh", default=None, choices=["gpu", "cpu"],
                    help="closest-point queries of the export: gpu = MIT cubvh (default), cpu = libigl "
                         "(the previous behavior; also used when cubvh is not installed)")
    ap.add_argument("--texture-fill", default="gpu", choices=["gpu", "telea"],
                    help="fill of the texels outside the UV charts: gpu (default) or telea = cv2.inpaint "
                         "(the previous behavior); the texels on the surface are the same with both")
    ap.add_argument("--decode-tiles", default=None, choices=["auto", "off", "force"],
                    help="decode the last VAE levels region by region (same output, lower GPU peak on large "
                         "objects): auto (default) tiles when the object is large, off = whole object (the "
                         "previous behavior); sets TRELLIS_DECODE_TILES")
    ap.add_argument("--decode-tile-voxels", type=float, default=None, metavar="N",
                    help="estimated last-level voxels per decoder tile (default: from the usable GPU memory, "
                         "250k-2M); sets TRELLIS_DECODE_TILE_VOXELS")
    ap.add_argument("--no-chunk-norm", action="store_true")
    ap.add_argument("--rembg", default="birefnet", choices=sorted(REMBG),
                    help="birefnet = MIT (default); rmbg2 = RMBG-2.0, non-commercial use only")
    ap.add_argument("--rembg-dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--report", default=None, help="JSON report path (default: runs/<timestamp>/report.json)")
    ap.add_argument("--attn", default=None, choices=["auto", "flash_attn", "sdpa"],
                    help="attention backend, dense and sparse (default: ATTN_BACKEND, else auto = flash_attn on "
                         "CUDA when installed, as the original; sdpa on ROCm or without flash_attn)")
    args = ap.parse_args()
    if args.stream and args.profile != "low-vram":
        raise SystemExit("--stream requires --profile low-vram (use --no-stream with all-gpu)")

    if args.attn is not None:
        os.environ["ATTN_BACKEND"] = os.environ["SPARSE_ATTN_BACKEND"] = args.attn
    if args.decode_tiles is not None:
        os.environ["TRELLIS_DECODE_TILES"] = args.decode_tiles
    if args.decode_tile_voxels is not None:
        os.environ["TRELLIS_DECODE_TILE_VOXELS"] = str(int(args.decode_tile_voxels))
    session = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    engine = Engine(pipelines=[args.pipeline], stream=args.stream, profile=args.profile, rembg=args.rembg,
                    rembg_dtype=args.rembg_dtype, chunk_norm=not args.no_chunk_norm, session=session)
    print(f"device ready | pipeline {args.pipeline} | profile {args.profile} | stream {args.stream} "
          f"| models: {sorted(engine.pipe.models)}")
    report = engine.generate(args.image, args.output, pipeline=args.pipeline, seed=args.seed, steps=args.steps,
                             texture_size=args.texture_size, decimation=args.decimation, normal_map=args.normal_map,
                             remove_hidden=args.remove_hidden, one_sided=args.one_sided_remesh, remesh_project=args.remesh_project, bvh=args.bvh, texture_fill=args.texture_fill,
                             simplifier=args.simplifier, alpha_mask=args.alpha_mask,
                             **({} if args.max_chart_faces is None else {"max_chart_faces": args.max_chart_faces}))
    report = {"image": args.image, **report, "args": vars(args)}
    report["stages"] = [engine.load_row] + report["stages"]
    report["total_seconds"] = round(sum(r["seconds"] for r in report["stages"]), 1)
    out = Path(args.report) if args.report else session / "report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
