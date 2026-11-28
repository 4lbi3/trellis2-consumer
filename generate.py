"""TRELLIS.2 image -> textured GLB on AMD GPUs (ROCm), tuned for low-memory and integrated GPUs.

Memory optimizations (all lossless):
- load only the flow models the chosen pipeline uses (512: no 1024 models; 1024: no 512 models;
  1024_cascade: no 512 texture model);
- weight streaming (--stream, default): weights live on disk and are read straight into GPU memory
  only while a model runs (see shims/streaming_models.py);
- requires_grad_(False) on every weight (FlexGEMM otherwise builds backward neighbour maps);
- chunked FP32 LayerNorm for large 2-D tensors;
- release_memory() (gc + empty_cache + malloc_trim) after loading and after every stage;
- patches that free decoder, export and CuMesh remeshing intermediates (patches/);
- everything under torch.no_grad(), no preview rendering, direct GLB export.

Usage: source env.sh && python generate.py IMAGE.png OUT.glb [--pipeline 512|1024|1024_cascade]
"""
import argparse
import ctypes
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image

from download_models import EXCLUDED, PINS, PIPELINES

WORK = Path(__file__).resolve().parent
REMBG = {"birefnet": "ZhengPeng7/BiRefNet", "rmbg2": "briaai/RMBG-2.0"}


def release_memory():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim(0)


def chunked_layer_norm(module, x, original, max_elements=8 * 1024 * 1024):
    """Normalize large 2-D half/bf16 inputs in FP32 row blocks instead of one FP32 copy."""
    if (x.ndim != 2 or tuple(module.normalized_shape) != (x.shape[-1],)
            or x.dtype not in (torch.float16, torch.bfloat16)
            or x.numel() <= max_elements or torch.is_grad_enabled()):
        return original(module, x)
    rows = max(1, max_elements // x.shape[1])
    out = torch.empty_like(x)
    for s in range(0, x.shape[0], rows):
        e = min(s + rows, x.shape[0])
        out[s:e].copy_(F.layer_norm(x[s:e].float(), module.normalized_shape,
                                    module.weight, module.bias, module.eps))
    return out


def rss_now_gib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def rss_peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


class Timer:
    """Per-stage wall time, GPU memory peaks and process RSS."""

    def __init__(self):
        self.rows = []

    def __call__(self, name):
        timer = self

        class _Stage:
            def __enter__(self):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self.t = time.perf_counter()
                print(f"[stage] {name} ...", flush=True)

            def __exit__(self, *exc):
                torch.cuda.synchronize()
                row = {"stage": name, "seconds": round(time.perf_counter() - self.t, 2),
                       "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                       "max_rss_gib": round(rss_peak_gib(), 2), "rss_now_gib": round(rss_now_gib(), 2),
                       "ok": exc[0] is None}
                timer.rows.append(row)
                print(f"[stage] {name}: {row}", flush=True)
                release_memory()
        return _Stage()


def build_config(pipeline_type, low_vram, session, rembg):
    needed = ["microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large",
              "facebook/dinov3-vitl16-pretrain-lvd1689m", REMBG[rembg]]
    snap = {r: snapshot_download(r, revision=PINS[r], local_files_only=True) for r in needed}
    config = json.loads((Path(snap["microsoft/TRELLIS.2-4B"]) / "pipeline.json").read_text())
    models = config["args"]["models"]
    for name in EXCLUDED[pipeline_type]:
        models.pop(name)
    models["sparse_structure_decoder"] = str(Path(snap["microsoft/TRELLIS-image-large"]) / "ckpts/ss_dec_conv3d_16l8_fp16")
    cond = config["args"]["image_cond_model"]["args"]
    cond["model_name"] = snap[cond["model_name"]]
    # Background removal: BiRefNet (MIT) instead of RMBG-2.0 (CC BY-NC); same BiRefNet wrapper
    assert config["args"]["rembg_model"]["name"] == "BiRefNet", config["args"]["rembg_model"]
    config["args"]["rembg_model"]["args"]["model_name"] = snap[REMBG[rembg]]
    config["args"]["low_vram"] = low_vram
    config["args"]["default_pipeline_type"] = pipeline_type
    session.mkdir(parents=True, exist_ok=True)
    path = session / f"pipeline-{pipeline_type}.json"
    path.write_text(json.dumps(config, indent=1))
    return snap["microsoft/TRELLIS.2-4B"], path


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
    ap.add_argument("--no-chunk-norm", action="store_true")
    ap.add_argument("--rembg", default="birefnet", choices=sorted(REMBG),
                    help="birefnet = MIT (default); rmbg2 = RMBG-2.0, non-commercial use only")
    ap.add_argument("--rembg-dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--report", default=None, help="JSON report path (default: runs/<timestamp>/report.json)")
    args = ap.parse_args()
    if args.stream and args.profile != "low-vram":
        raise SystemExit("--stream requires --profile low-vram (use --no-stream with all-gpu)")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.modules.norm import LayerNorm32
    import cumesh.bvh
    import o_voxel

    if not args.no_chunk_norm:
        original = LayerNorm32.forward
        LayerNorm32.forward = lambda self, x: chunked_layer_norm(self, x, original)

    timer = Timer()
    session = WORK / "runs" / time.strftime("%Y%m%d-%H%M%S")
    snap, cfg_path = build_config(args.pipeline, args.profile == "low-vram", session, args.rembg)
    print(f"device: {torch.cuda.get_device_name(0)} | pipeline {args.pipeline} | profile {args.profile}"
          f" | stream {args.stream}")

    if args.stream:
        import streaming_models
        import trellis2.models as trellis_models
        _orig_from_pretrained = trellis_models.from_pretrained

        def _streamed_from_pretrained(path, **kwargs):
            # build without random init and without weights in RAM; weights come from the file on use
            if kwargs or not os.path.exists(f"{path}.json"):
                module = _orig_from_pretrained(path, **kwargs)
                streaming_models.StreamedModule(module, f"{path}.safetensors", os.path.basename(path))
            else:
                module = streaming_models.construct_streamed(path, trellis_models, _orig_from_pretrained)
            release_memory()
            return module
        trellis_models.from_pretrained = _streamed_from_pretrained

    with timer("load"):
        pipe = Trellis2ImageTo3DPipeline.from_pretrained(snap, config_file=os.path.relpath(cfg_path, snap))
        for m in list(pipe.models.values()) + [pipe.image_cond_model.model, pipe.rembg_model.model]:
            if m is not None:
                m.requires_grad_(False)
        if args.rembg_dtype == "fp16":
            # BiRefNet in fp16: equivalent masks (IoU 0.988 vs RMBG-2.0, same as fp32), 4x faster, half the memory
            pipe.rembg_model.model.half()
        if args.stream:
            cfg_args = json.loads(cfg_path.read_text())["args"]
            for wrapper, key in ((pipe.image_cond_model, "image_cond_model"), (pipe.rembg_model, "rembg_model")):
                weights = Path(cfg_args[key]["args"]["model_name"]) / "model.safetensors"
                sm = streaming_models.StreamedModule(wrapper.model, weights, key)
                print(f"stream {key}: {sm.streamed_bytes / 2**30:.2f} GiB, resident: {sm.resident_keys}")
            release_memory()
        print("models:", sorted(pipe.models), "| rembg:", args.rembg, args.rembg_dtype)
        # all-gpu: moves every model to the GPU; low-vram: only sets the device, the pipeline
        # moves each model to the GPU while it runs.
        pipe.cuda()

    sampler = {"steps": args.steps}
    with torch.no_grad():
        with timer("preprocess"):
            image = pipe.preprocess_image(Image.open(args.image))
        with timer("generate"):
            mesh = pipe.run(image, seed=args.seed, preprocess_image=False, pipeline_type=args.pipeline,
                            sparse_structure_sampler_params=sampler, shape_slat_sampler_params=sampler,
                            tex_slat_sampler_params=sampler)[0]
        del image
        with timer("export_glb"):
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
                attr_layout=pipe.pbr_attr_layout, grid_size=round(1 / mesh.voxel_size),
                aabb=[[-0.5] * 3, [0.5] * 3], decimation_target=args.decimation,
                texture_size=args.texture_size, remesh=True, remesh_band=1, remesh_project=0,
                use_tqdm=False)
            del mesh
            glb.export(args.output, file_type="glb", extension_webp=True)

    report = {"image": args.image, "output": args.output, "args": vars(args),
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "stages": timer.rows, "total_seconds": round(sum(r["seconds"] for r in timer.rows), 1),
              "stream_loads": [{"model": n, "seconds": s, "gib": g}
                               for n, s, g in (streaming_models.STATS if args.stream else [])],
              "bvh_calls": [{"verts": v, "faces": f, "queries": q, "seconds": round(s, 2)}
                            for v, f, q, s in getattr(cumesh.bvh, "STATS", [])],
              "glb_bytes": Path(args.output).stat().st_size}
    out = Path(args.report) if args.report else session / "report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
