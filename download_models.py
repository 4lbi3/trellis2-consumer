"""Download only the TRELLIS.2 checkpoints the requested pipelines need.

Model revisions are pinned (PINS) for reproducible results.
Usage: python download_models.py --pipelines 512 [1024] [1024_cascade] [--pixal3d]
DINOv3 is gated: run `hf auth login` with an account that accepted its license.
--pixal3d also fetches Pixal3D (optional weights, models/pixal3d/): its four flow models at a pinned revision, converted
to their run dtype (bf16 blocks; exact, half the size), MoGe-2 (camera estimation) and the NAF upsampler weights,
into cache/pixal3d/<revision>/. The list of files, the sizes and the download itself (also used by the web UI) are in
model_weights.py; stopped downloads resume. Its decoders, DINOv3 and BiRefNet are the TRELLIS.2 files above (byte-identical).
"""
import argparse

from huggingface_hub import snapshot_download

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
                        help="also download TripoSG's weights (7.9 GB, MIT): the staged mode's optional shape model "
                             "for characters and faces")
    parser.add_argument("--with-rmbg2", action="store_true",
                        help="also download RMBG-2.0 (CC BY-NC, gated)")
    parser.add_argument("--pixal3d", action="store_true",
                        help="also download Pixal3D's weights (MIT): 23.3 GB to download, 12.4 GB kept after conversion, "
                             "16.7 GB on disk at the peak")
    args = parser.parse_args()

    import model_weights as mw
    keys = [k for p in args.pipelines for k in mw.pipeline_keys(p)]
    if args.with_shape_encoder:
        keys.append("trellis2_shape_enc")
    if args.with_triposg:
        keys.append("triposg")
    if args.pixal3d:
        keys += mw.PIXAL3D_KEYS
    plan = mw.plan_items(mw.missing(keys))
    for item in plan.missing:
        print(f"{item.name}: {item.download_bytes / 1e9:.2f} GB to download, {item.disk_bytes / 1e9:.2f} GB on disk, "
              f"license {item.license}{' (gated)' if item.gated else ''} [{item.source}]")
    for path, required, free in plan.disks:
        print(f"{path}: {required / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    shown = None
    try:
        for p in mw.fetch(plan.missing):
            percent = 100 * p.done_bytes // max(1, p.total_bytes)
            if (p.phase, p.text, percent) != shown:
                shown = (p.phase, p.text, percent)
                print(f"{p.phase} {p.item} {p.text}: {p.done_bytes / 1e9:.2f} / {p.total_bytes / 1e9:.2f} GB, {percent}%",
                      flush=True)
    except mw.DownloadError as e:
        raise SystemExit(f"{e.kind}: {e}")
    except KeyboardInterrupt:
        raise SystemExit("Stopped; the same command resumes")
    if args.with_rmbg2:
        repo = "briaai/RMBG-2.0"
        print(f"{repo}: {snapshot_download(repo, revision=PINS[repo], allow_patterns=AUX_PATTERNS)}")
    print("All the requested weights are present")


if __name__ == "__main__":
    main()
