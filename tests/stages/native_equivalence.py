"""The staged TRELLIS.2 path (background -> shape -> native texture) must give the normal mode's GLB, byte for byte.

Usage: python tests/stages/native_equivalence.py IMAGE OUT_DIR [--pipeline 512] [--seed 42] [--faces 200000]
           [--texture-size 1024]
Runs engine.generate (the normal mode) and the three stages in one process with one engine, compares the GLBs
(SHA-256) and the processed image, and prints PASS or FAIL.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--pipeline", default="512", choices=["512", "1024", "1024_cascade"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--faces", type=int, default=200_000)
    ap.add_argument("--texture-size", type=int, default=1024)
    a = ap.parse_args()
    from PIL import Image
    from engine import Engine
    from stages.artifacts import Job, read_meta
    from stages.registry import REGISTRY, Runtime, ShapeParams, TextureParams, discover
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = Engine(pipelines=[a.pipeline], verbose=False, session=out / "session")
    image = Image.open(a.image)
    normal = out / "normal.glb"
    rep = engine.generate(image, normal, pipeline=a.pipeline, seed=a.seed, texture_size=a.texture_size,
                          decimation=a.faces)
    runtime = Runtime()
    runtime.set_engine(engine)
    job = Job.create(out, image, discover(REGISTRY), runtime, name="staged")
    bg = job.run_background("birefnet")
    shape = job.run_shape(f"trellis2_{a.pipeline}", ShapeParams(seed=a.seed), background=bg)
    tex = job.run_texture("trellis2", TextureParams(seed=a.seed, texture_size=a.texture_size, faces=a.faces),
                          shape=shape, background=bg)
    staged = tex / "model.glb"
    same_processed = engine.pipe.preprocess_image(Image.open(bg / "rgba.png")).tobytes() == \
        engine.pipe.preprocess_image(Image.open(a.image)).tobytes()
    result = {"pipeline": a.pipeline, "normal": sha(normal), "staged": sha(staged),
              "processed_image_identical": same_processed,
              "normal_device_peak_gib": max(r.get("device_peak_gib", 0) for r in rep["stages"]),
              "staged_device_peak_gib": max(read_meta(m).get("device_peak_gib", 0) for m in (bg, shape, tex))}
    result["pass"] = result["normal"] == result["staged"]
    (out / "equivalence.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print("PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
