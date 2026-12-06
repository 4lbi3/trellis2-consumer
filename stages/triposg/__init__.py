"""TripoSG as a stage-2 shape generator (stages/registry.py contract, docs/MODEL_REGISTRY.md).

Cheap to import: torch, transformers, trimesh and the networks are imported on first use only.
Weights: the pinned Hugging Face snapshot (`python download_models.py --with-triposg`), or a local folder with the
same layout named by the environment variable TRIPOSG_WEIGHTS (e.g. the reduced fp16 set of
tests/triposg/laptop/make_laptop_weights.py: its tensors equal the fp32 ones cast to fp16, which is what the loader
does; meshes from the two sets were not compared).
Packages: scikit-image (marching cubes) with tifffile and lazy_loader, in requirements-lock.txt.
Measured within the ship limits (allocator reserved peak <= 5.0 GiB, RSS <= 8 GiB) on an RTX 3060 12 GB (Linux),
an RTX 3060 Laptop 6 GB (native Windows) and a Radeon 780M (ROCm): see stages/triposg/README.md.
"""
import importlib.util
import os
import sys

REPO, REV = "VAST-AI/TripoSG", "2c1c516d22d58db486a058d98d31bb6177344e06"
ENV = "TRIPOSG_WEIGHTS"
# what the pipeline reads (the VAE encoder is in the VAE file and skipped at load time; scheduler/ is not read)
FILES = ("model_index.json", "feature_extractor_dinov2/preprocessor_config.json",
         "image_encoder_dinov2/config.json", "image_encoder_dinov2/model.safetensors",
         "transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors")
GUIDANCE, STEPS = 7.0, 50
# import name -> pinned requirement, the same pins as requirements-lock.txt (checked by tests/triposg/registry_check.py).
# An environment set up before they were added to the lock does not have them.
PACKAGES = {"skimage": "scikit-image==0.26.0", "tifffile": "tifffile==2026.11.26", "lazy_loader": "lazy-loader==0.6"}


def weights_dir():
    """The weights folder, or None when it is not there (no network access)."""
    local = os.environ.get(ENV)
    if local:
        return local if _complete(local, deep=True) else None
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(REPO, revision=REV, local_files_only=True)
    except Exception:
        return None
    return path if _complete(path) else None


def _complete(path, deep=False):
    """All the files are there. `deep` (a local TRIPOSG_WEIGHTS folder, which nothing else verified) also reads the header
    of each .safetensors file, a few hundred KB, and compares the sizes it declares with the file's: a truncated copy is
    reported as missing. Not applied to the Hugging Face snapshot, whose downloader checks sizes itself."""
    if not all(os.path.isfile(os.path.join(path, f)) for f in FILES):
        return False
    return not deep or all(_header_ok(os.path.join(path, f)) for f in FILES if f.endswith(".safetensors"))


_checked = {}      # (path, size, mtime_ns) -> True: a file that passed is not read again while it is unchanged


def _header_ok(path):
    from .stfile import BadSafetensors, read_header
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _checked:
        try:
            read_header(path, st.st_size)
        except (BadSafetensors, OSError):
            return False
        _checked[key] = True
    return True


class TripoSGGenerator:
    def __init__(self, runtime=None):
        self.runtime, self.impl = runtime, None

    def _impl(self):
        if self.impl is None:
            import torch
            from .pipeline import TripoSG
            path = weights_dir()
            if path is None:
                raise RuntimeError(f"TripoSG weights not found (python download_models.py --with-triposg, or {ENV})")
            self.impl = TripoSG(path, device="cuda", dtype=torch.float16, log=lambda *a: None)
        return self.impl

    def generate(self, rgba, params, ctx):
        import numpy as np
        import trimesh
        from stages.registry import ShapeResult, options_with_defaults
        from .pipeline import prepare_image
        opts = options_with_defaults(_spec(), params.extra or {})
        guidance, steps = float(opts["guidance"]), int(params.steps or STEPS)
        if self.runtime is not None:
            self.runtime.prepare_gpu()
        impl = self._impl()
        ctx.progress(0.0, "TripoSG: image encoder")
        with ctx.stage("triposg_image"):
            emb = impl.encode_image(prepare_image(rgba))
        ctx.progress(0.1, "TripoSG: sampling the shape")
        with ctx.stage("triposg_sample"):
            lat = impl.sample(emb, seed=params.seed, steps=steps, guidance=guidance)
        del emb
        ctx.progress(0.5, "TripoSG: extracting the surface")
        with ctx.stage("triposg_decode"):
            v, f, _ = impl.decode(lat)
        del lat
        # interchange frame: TripoSG's own frame already is glTF's (+Y up, the subject faces +Z); centre on the
        # bounding box, longest side 1
        lo, hi = v.min(0), v.max(0)
        v = (v - (lo + hi) / 2) / float((hi - lo).max())
        mesh = trimesh.Trimesh(v.astype(np.float32), f, process=False)
        return ShapeResult(mesh=mesh, state=None,
                           info={"seed": params.seed, "steps": steps, "guidance": guidance, "faces": int(len(f))})

    def unload(self):
        """Nothing stays on the GPU or in RAM between calls (each network is loaded for its step and dropped)."""
        self.impl = None


def _available():
    why = []
    # find_spec looks for the package without importing it
    missing = [pin for name, pin in PACKAGES.items() if importlib.util.find_spec(name) is None]
    if missing:
        why.append(f"missing Python packages: run setup.sh (setup.ps1 on Windows) again, or "
                   f"uv pip install -p \"{sys.executable}\" --no-deps {' '.join(missing)}")
    if os.environ.get(ENV) and weights_dir() is None:     # a download would not help: the variable wins over it
        why.append(f"{ENV} names a folder without the TripoSG weights (missing or truncated files)")
    return not why, "; ".join(why)


def _spec():
    from stages.registry import ModelSpec, Option, Requirements
    return ModelSpec(
        stage="shape", key="triposg", label="TripoSG — characters and faces (shape only)",
        factory=TripoSGGenerator,
        # vram_gib: peak RESERVED by PyTorch's allocator (not the device peak), the worst backend on commit dfe3906,
        # staged app, one face close-up, 5.0 GiB cap: Radeon 780M 4.76, RTX 3060 Laptop 6 GB (Windows) 3.71,
        # RTX 3060 12 GB (Linux) 3.11.
        # ram_gib: a conservative value from the older weight loader, not a measurement of the current one: 4.93 GiB
        # (RTX 3060 12 GB, own process, 12 images, 7a7da9b); on the current loader, own process: 2.52 GiB (RTX 3060
        # 12 GB, one image, 356849d). Tables and limits of every figure: stages/triposg/README.md.
        requirements=Requirements(vram_gib=4.8, ram_gib=5.0, backends=frozenset({"cuda", "rocm"}),
                                  platforms=frozenset({"linux", "windows"}),
                                  license="our code MIT (clean-room, see stages/triposg/README.md), weights MIT",
                                  weights=((REPO, REV),),
                                  measured_on="vram: Radeon 780M, RTX 3060 Laptop 6 GB (Windows), RTX 3060 12 GB (Linux), "
                                              "at dfe3906; ram: RTX 3060 12 GB (Linux), 4.93 GiB at 7a7da9b (older "
                                              "weight loader), 2.52 GiB at 356849d (one image)"),
        options=(Option("guidance", GUIDANCE, "Guidance scale", minimum=1, maximum=15),),
        recommended={"steps": STEPS},
        description="TripoSG geometry (MIT weights, our clean-room implementation): heads, faces and hair where "
                    "TRELLIS.2 gives blocky shapes. Shape only: texture it with trellis2_mesh.",
        available=_available, needs=lambda extra=None: ("triposg",),
    )


def register(registry):
    registry.add(_spec())
