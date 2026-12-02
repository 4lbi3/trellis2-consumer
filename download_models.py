"""Download only the TRELLIS.2 checkpoints the requested pipelines need.

Model revisions are pinned (PINS) for reproducible results.
Usage: python download_models.py --pipelines 512 [1024] [1024_cascade] [--pixal3d]
DINOv3 is gated: run `hf auth login` with an account that accepted its license.
--pixal3d also fetches Pixal3D (optional weights, models/pixal3d/): its four flow models at a pinned revision, converted
to their run dtype (bf16 blocks; exact, half the size), MoGe-2 (camera estimation) and the NAF upsampler weights,
into cache/pixal3d/<revision>/. Its decoders, DINOv3 and BiRefNet are the TRELLIS.2 files above (byte-identical).
"""
import argparse
import json

from huggingface_hub import hf_hub_download, snapshot_download

PINS = {
    "microsoft/TRELLIS.2-4B": "af44b45f2e35a493886929c6d786e563ec68364d",
    "microsoft/TRELLIS-image-large": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    "facebook/dinov3-vitl16-pretrain-lvd1689m": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    # MIT alternative to RMBG-2.0 (CC BY-NC): same architecture, TRELLIS.2 wrapper unchanged
    "ZhengPeng7/BiRefNet": "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
    # only for --rembg rmbg2 (non-commercial license, gated)
    "briaai/RMBG-2.0": "5df4c9c76d8170882c34f6986e848ee07fd0ba43",
    # only for --with-triposg (optional shape model of the staged mode; weights MIT, our own code in stages/triposg)
    "VAST-AI/TripoSG": "2c1c516d22d58db486a058d98d31bb6177344e06",
}
# Flow models NOT loaded or downloaded for each TRELLIS.2 pipeline type.
# "1024_cascade" uses the 512 shape model as its first stage, so it only drops the 512 texture model;
# "1024" (direct) uses no 512 model at all.
EXCLUDED = {
    "512": {"shape_slat_flow_model_1024", "tex_slat_flow_model_1024"},
    "1024": {"shape_slat_flow_model_512", "tex_slat_flow_model_512"},
    "1024_cascade": {"tex_slat_flow_model_512"},
}
PIPELINES = sorted(EXCLUDED)
AUX_PATTERNS = ["*.json", "*.py", "*.safetensors", "*.md", "LICENSE*"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipelines", nargs="+", default=["512"], choices=PIPELINES)
    parser.add_argument("--with-shape-encoder", action="store_true",
                        help="also download TRELLIS.2's shape encoder (0.7 GB): the staged mode's texture stage on "
                             "external meshes needs it")
    parser.add_argument("--with-triposg", action="store_true",
                        help="also download TripoSG's weights (7.5 GB, MIT): the staged mode's optional shape model "
                             "for characters and faces")
    parser.add_argument("--with-rmbg2", action="store_true",
                        help="also download RMBG-2.0 (CC BY-NC, gated)")
    parser.add_argument("--pixal3d", action="store_true",
                        help="also download Pixal3D's weights (MIT): ~11 GB after conversion, ~16 GB peak")
    args = parser.parse_args()

    repo = "microsoft/TRELLIS.2-4B"
    config = json.load(open(hf_hub_download(repo, "pipeline.json", revision=PINS[repo])))
    needed = set()
    for pipeline in args.pipelines:
        for name, path in config["args"]["models"].items():
            if name in EXCLUDED[pipeline] or not path.startswith("ckpts/"):
                continue
            needed.add(path)
    if args.with_shape_encoder:
        needed.add("ckpts/shape_enc_next_dc_f16c32_fp16")
    patterns = ["pipeline.json"] + [f"{p}.json" for p in sorted(needed)] + [f"{p}.safetensors" for p in sorted(needed)]
    snapshots = {repo: snapshot_download(repo, revision=PINS[repo], allow_patterns=patterns)}
    print("TRELLIS.2-4B:", sorted(needed))

    repo = "microsoft/TRELLIS-image-large"
    snapshots[repo] = snapshot_download(repo, revision=PINS[repo],
                                        allow_patterns=["ckpts/ss_dec_conv3d_16l8_fp16.*"])
    aux = ["facebook/dinov3-vitl16-pretrain-lvd1689m", "ZhengPeng7/BiRefNet"]
    if args.with_rmbg2:
        aux.append("briaai/RMBG-2.0")
    for repo in aux:
        snapshots[repo] = snapshot_download(repo, revision=PINS[repo], allow_patterns=AUX_PATTERNS)
    if args.with_triposg:
        from stages.triposg import DOWNLOAD_PATTERNS, REPO, REV
        assert PINS[REPO] == REV
        snapshots[REPO] = snapshot_download(REPO, revision=REV, allow_patterns=DOWNLOAD_PATTERNS)
    for repo, path in snapshots.items():
        print(f"{repo}: {path}")
    if args.pixal3d:
        from pathlib import Path
        from models.pixal3d import weights
        out = Path(__file__).resolve().parent / "cache" / "pixal3d" / weights.REVISION
        print("Pixal3D:", weights.download(out))


if __name__ == "__main__":
    main()
