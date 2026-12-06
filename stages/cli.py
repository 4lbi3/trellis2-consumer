"""Run one stage of the staged pipeline from the command line (results saved in the job folder).

    python -m stages.cli background birefnet JOB --image IMAGE      # creates JOB if needed
    python -m stages.cli shape trellis2_512 JOB [--seed 42] [--steps 12]
    python -m stages.cli texture trellis2 JOB [--shape DIR]          # native, from a TRELLIS.2 shape
    python -m stages.cli texture trellis2_mesh JOB --mesh FILE.glb [--faces 200000] [--opt resolution=512]
    python -m stages.cli post reproject JOB [--texture DIR] [--opt landmarks=true]

Without --shape / --texture / --background the newest artifact of that stage in JOB is used. Prints the
artifact folder and its meta.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _value(text):
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "on": True, "off": False}.get(text.lower(), text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["background", "shape", "texture", "post", "list"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("job", nargs="?")
    ap.add_argument("--image", help="input image (background stage; creates the job)")
    ap.add_argument("--background", help="background artifact folder to use")
    ap.add_argument("--shape", help="shape artifact folder to use")
    ap.add_argument("--mesh", help="mesh file to texture (added to the job as an uploaded shape)")
    ap.add_argument("--texture", help="texture artifact folder to post-process")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--faces", type=int, default=200_000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--simplifier", default="auto", choices=["auto", "cumesh", "meshopt"])
    ap.add_argument("--normal-map", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remove-hidden", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--alpha-mask", action=argparse.BooleanOptionalAction, default=None,
                    help="remove transparent backdrops (alphaMode MASK, cutoff 0.1); default: the shape model's")
    ap.add_argument("--export-device", default="gpu", choices=["gpu", "cpu"],
                    help="closest-point queries and texture fill of the export (cpu: libigl + cv2 inpainting)")
    ap.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE", help="model option (repeatable)")
    ap.add_argument("--no-stream", action="store_true", help="disable weight streaming")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    from stages.registry import REGISTRY, Runtime, ShapeParams, TextureParams, discover
    reg = discover(REGISTRY)
    if a.stage == "list":
        print(json.dumps({"models": reg.describe(), "import_errors": reg.errors}, indent=1))
        return 0
    if not a.model or not a.job:
        ap.error("model and job are required")
    from stages.artifacts import Job
    runtime = Runtime(stream=not a.no_stream, verbose=a.verbose)
    extra = dict(o.split("=", 1) for o in a.opt)
    extra = {k: _value(v) for k, v in extra.items()}
    job_dir = Path(a.job)
    if a.stage == "background" and not (job_dir / "input.png").exists():
        if not a.image:
            ap.error("--image is required to create a job")
        from PIL import Image
        job_dir.mkdir(parents=True, exist_ok=True)
        Image.open(a.image).save(job_dir / "input.png")
    job = Job(job_dir, reg, runtime)

    if a.stage == "background":
        folder = job.run_background(a.model, verbose=a.verbose)
    elif a.stage == "shape":
        folder = job.run_shape(a.model, ShapeParams(seed=a.seed, steps=a.steps, extra=extra),
                               background=a.background, verbose=a.verbose)
    elif a.stage == "texture":
        shape = a.shape
        if a.mesh:
            shape = job.add_mesh(a.mesh)
        params = TextureParams(seed=a.seed, steps=a.steps, texture_size=a.texture_size, faces=a.faces,
                               simplifier=a.simplifier, normal_map=a.normal_map, remove_hidden=a.remove_hidden,
                               alpha_mask=a.alpha_mask, export_device=a.export_device, extra=extra)
        folder = job.run_texture(a.model, params, shape=shape, background=a.background, verbose=a.verbose)
    else:
        folder = job.run_post(a.model, texture=a.texture, background=a.background, verbose=a.verbose, **extra)
    print(folder)
    print((Path(folder) / "meta.json").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
