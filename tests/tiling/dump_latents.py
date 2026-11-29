"""Run the pipeline up to the VAE decoders and save their inputs (shape and texture latents).

python tests/tiling/dump_latents.py IMAGE OUT.pt [--pipeline 1024] [--seed 42]
The saved file holds coords and feats of both latents and the decode resolution, so that the decoders
can be compared offline (tests/tiling/decode_check.py) without sampling again."""
import argparse, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("output")
    ap.add_argument("--pipeline", default="1024")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from engine import Engine
    eng = Engine(pipelines=[a.pipeline])
    pipe = eng.pipe
    saved = {}

    def decode_latent(shape_slat, tex_slat, resolution):
        saved.update(shape_coords=shape_slat.coords.cpu(), shape_feats=shape_slat.feats.cpu(),
                     tex_coords=tex_slat.coords.cpu(), tex_feats=tex_slat.feats.cpu(), resolution=resolution,
                     pipeline=a.pipeline, seed=a.seed, image=os.path.basename(a.image))
        raise _Stop

    pipe.decode_latent = decode_latent
    t = time.time()
    try:
        eng.generate(a.image, "/dev/null", pipeline=a.pipeline, seed=a.seed)
    except _Stop:
        pass
    torch.save(saved, a.output)
    print(f"saved {a.output}: {saved['shape_coords'].shape[0]} latent voxels, resolution {saved['resolution']}, "
          f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
