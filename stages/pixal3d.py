"""Pixal3D (TencentARC/Pixal3D, MIT) in the staged pipeline, on the fork (models/pixal3d/).

- shape `pixal3d`: Pixal3D's cascade up to the HR shape latent (sparse structure, shape 512, shape 1024, conditioned on
  DINOv3 + NAF features projected through the input camera), then TRELLIS.2's shape decoder for the mesh. The state
  (STATE_FORMAT) keeps the latent, the camera, the processed image and the random generator, so the native texturer
  continues exactly as the one-shot pipeline does.
- texture `pixal3d`: native, from that state: Pixal3D's projected texture flow, TRELLIS.2's texture decoder, the
  fork's export. Shape + texture from the same seed give the one-shot engine's GLB.

Views: the state stores a LIST of views ({"image", "camera"}). Single-image Pixal3D uses one; Pixal3D's multi-view
weights (views with known poses) can be added as another shape model returning the same format with more views,
without changing this interface (generate_views takes images and optional per-image cameras).
Mesh frame: glTF (+Y up, subject facing +Z = the input camera), inside the unit cube (as TRELLIS.2's shape models).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from stages.registry import ModelSpec, Option, Requirements, ShapeResult, TextureResult, weights_present

STATE_FORMAT = "pixal3d.shape_slat/v1"
DEFAULT_STEPS = 12
LICENSE = ("code MIT (Pixal3D, fork), Apache-2.0 (NAF, vendored); weights MIT (Pixal3D, TRELLIS.2 decoders, "
           "MoGe-2), Apache-2.0 (NAF); DINOv3 License; BiRefNet MIT")
# Pixal3D's own revision (its four flows) and MoGe-2; the decoders, DINOv3 and BiRefNet are TRELLIS.2's downloads
PIXAL3D = ("TencentARC/Pixal3D", "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f")
MOGE = ("Ruicheng/moge-2-vitl", "39c4d5e957afe587e04eec59dc2bcc3be5ecd968")
TRELLIS = (("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d"),
           ("microsoft/TRELLIS-image-large", "25e0d31ffbebe4b5a97464dd851910efc3002d96"),
           ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
           ("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"))
# Allocator reserved peak and process RSS of the full one-shot run at the defaults (texture 2048, 200k faces), highest
# of: RTX 3060 Laptop 6 GB native Windows (face close-up 4.87 / 6.02 GiB, goblet 4.86 / 6.02), Radeon 780M ROCm capped at 5.0
# (face close-up 4.62 / 4.70), RTX 3060 12 GB Linux capped at 5.0 (face close-up 4.01 / 5.48). The laptop's RSS is the peak of loading the
# checkpoints, not of a stage. RAM: the app holds both engines; the highest there is 7.03 GiB (RTX 3060 12 GB, staged
# job, a Pixal3D shape after TRELLIS.2's texture stage); one Pixal3D run in the app: 6.16 GiB.
PEAK_VRAM_GIB, PEAK_RAM_GIB = 4.9, 7.1
MEASURED_ON = ("RTX 3060 Laptop 6 GB (native Windows), Radeon 780M (ROCm, allocator capped at 5.0 GiB), "
               "RTX 3060 12 GB (Linux, capped at 5.0 GiB); WSL2 not measured")
# Not offered until the release gate passes (docs/MODEL_REGISTRY.md: regression of the default path, the device checks
# on the commit being merged). Until then the model is listed as unavailable unless this variable is 1.
ENABLE_ENV = "TRELLIS_ENABLE_PIXAL3D"
PLATFORMS = frozenset({"linux", "windows"})   # WSL2 added once measured there


# import name -> pinned requirement, the same pins as setup.sh and setup.ps1 (checked by tests/pixal3d/registry_check.py).
# Both are needed: without utils3d_moge, MoGe falls back to the fork's utils3d, which has no `pt` module, and fails.
PACKAGES = {"moge": "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a",
            "utils3d_moge": "utils3d-moge @ git+https://github.com/EasternJournalist/utils3d-moge.git"
                            "@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"}


def converted_dir():
    """Where download_models.py --pixal3d puts the converted Pixal3D files (engine.ROOT, without importing engine)."""
    return Path(__file__).resolve().parents[1] / "cache" / "pixal3d" / PIXAL3D[1]


def model_paths():
    from engine import MAIN_REPO, model_snapshot
    d = converted_dir()
    return {"pixal3d": str(d), "trellis2": model_snapshot(MAIN_REPO),
            "image_large": model_snapshot("microsoft/TRELLIS-image-large"),
            "dino": model_snapshot("facebook/dinov3-vitl16-pretrain-lvd1689m"),
            "birefnet": model_snapshot("ZhengPeng7/BiRefNet"), "naf": str(d / "naf_release.pth"),
            "moge": str(d / "moge")}


def available():
    """No import of torch or of the model code: files, pinned snapshots and find_spec only."""
    if os.environ.get(ENABLE_ENV) != "1":
        return False, f"not released yet (release gate pending); {ENABLE_ENV}=1 enables it for testing"
    why = []
    missing = [pin for name, pin in PACKAGES.items() if importlib.util.find_spec(name) is None]
    if missing:
        why.append("missing Python packages: run setup.sh (setup.ps1 on Windows) again with WITH_PIXAL3D=1, or "
                   f"uv pip install -p \"{sys.executable}\" --no-deps " + " ".join(f'"{m}"' for m in missing))
    from models.pixal3d.weights import FLOW_FILES     # constants; the module imports torch only inside its functions
    d = converted_dir()
    need = [d / "pipeline.json", d / "naf_release.pth", d / "moge" / "moge.json", d / "moge" / "moge.safetensors"]
    need += [d / "ckpts" / f"{f}.safetensors" for f in FLOW_FILES]
    absent = [p.name for p in need if not p.exists()]
    if absent:
        why.append(f"Pixal3D weights not downloaded (python download_models.py --pixal3d): {absent[:3]}")
    if not all(weights_present(repo, rev) for repo, rev in TRELLIS):
        why.append("TRELLIS.2 weights not downloaded (python download_models.py)")
    return not why, "; ".join(why)


def shared_engine(runtime):
    """One Pixal3D engine per process, shared by the shape model and the texturer (runtime.cache)."""
    eng = runtime.cache.get("pixal3d")
    if eng is None:
        from models.pixal3d.engine import Pixal3DEngine
        eng = Pixal3DEngine(model_paths(), stream=runtime.stream, verbose=runtime.verbose)
        runtime.cache["pixal3d"] = eng
    return eng


def offload(eng):
    """Every model off the GPU, also after an error (low_vram pipelines do not use try/finally)."""
    if eng is None:
        return
    pipe = eng.pipe
    for m in list(pipe.models.values()) + [pipe.image_cond_model.model, pipe.rembg_model.model, pipe.moge]:
        if m is not None:
            m.cpu()


def release(runtime):
    eng = runtime.cache.pop("pixal3d", None)
    if eng is not None:
        offload(eng)
        del eng
        from engine import release_memory
        release_memory()


class Pixal3DShape:
    def __init__(self, runtime):
        self.runtime = runtime

    def generate(self, rgba, params, ctx):
        fov = float(params.extra.get("fov", 0.0)) or None
        return self.generate_views([rgba], params, ctx, cameras=[{"camera_angle_x": fov} if fov else None])

    def generate_views(self, images, params, ctx, cameras=None):
        """images: list of RGBA cut-outs; cameras: optional list of per-image camera dicts (None = estimate).
        Single-view Pixal3D uses the first image only (multi-view weights: a separate model, same state format)."""
        if len(images) != 1:
            raise NotImplementedError("pixal3d (single-view weights) takes one image")
        eng = shared_engine(self.runtime)
        try:
            return self._generate(eng, images[0], (cameras or [None])[0], params, ctx)
        finally:
            offload(eng)

    def _generate(self, eng, rgba, camera, params, ctx):
        import numpy as np
        import torch
        import trimesh
        pipe = eng.pipe
        steps = params.steps or DEFAULT_STEPS
        sampler = {"steps": steps}
        with torch.no_grad():
            with ctx.stage("preprocess"):
                image = pipe.preprocess_image(rgba)
            with ctx.stage("camera"):
                fov = (camera or {}).get("camera_angle_x")
                camera = pipe.estimate_camera(image, fov=fov)
            ctx.progress(0.05, "Sampling the shape")
            with ctx.stage("shape"):
                slat, res, grid, image = pipe.run_shape(image, camera, seed=params.seed, preprocess_image=False,
                                                        sparse_structure_sampler_params=sampler,
                                                        shape_slat_sampler_params=sampler)
                rng = torch.get_rng_state()
            state = {"format": STATE_FORMAT, "pipeline": pipe.default_pipeline_type, "resolution": res, "grid": grid,
                     "seed": params.seed, "steps": steps, "coords": slat.coords.cpu(), "feats": slat.feats.cpu(),
                     "rng_state": rng, "views": [{"image": np.array(image), "camera": camera}]}
            ctx.progress(0.8, "Decoding the shape")
            with ctx.stage("decode_shape"):
                meshes, subs = pipe.decode_shape_slat(slat, res)
                del subs, slat
                m = meshes.pop()
                m.fill_holes()
                v, f = m.vertices.float().cpu().numpy(), m.faces.cpu().numpy()
                del m, meshes
        # Pixal3D's mesh frame is glTF's already (+Y up, subject facing +Z): no axis change
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
        return ShapeResult(mesh=mesh, state=state, info={"seed": params.seed, "steps": steps, "resolution": res,
                                                         "camera": camera, "views": 1})

    def unload(self):
        release(self.runtime)


class Pixal3DTexturer:
    """From a Pixal3D shape state: the one-shot pipeline from the texture sampling on (same calls, same random
    state), so the GLB equals the one-shot engine's for the same image, seed and export options."""

    def __init__(self, runtime):
        self.runtime = runtime

    def texture(self, mesh, rgba, params, output, ctx, state=None):
        if not state or state.get("format") != STATE_FORMAT:
            raise ValueError("the pixal3d texturer needs a Pixal3D shape (use trellis2_mesh for other meshes)")
        eng = shared_engine(self.runtime)
        try:
            return self._texture(eng, params, output, ctx, state)
        finally:
            offload(eng)

    def _texture(self, eng, params, output, ctx, state):
        import torch
        from PIL import Image
        from engine import plain_segments_where_paged
        from trellis2.modules.sparse import SparseTensor
        pipe = eng.pipe
        view = state["views"][0]
        sampler = {"steps": params.steps or state["steps"]}
        with torch.no_grad():
            slat = SparseTensor(feats=state["feats"].to(pipe.device), coords=state["coords"].to(pipe.device))
            if params.seed == state["seed"]:
                torch.set_rng_state(state["rng_state"])
            else:
                torch.manual_seed(params.seed)
            ctx.progress(0.05, "Sampling the texture")
            with ctx.stage("texture"):
                tex = pipe.run_texture(slat, state["grid"], Image.fromarray(view["image"]), view["camera"], sampler)
            ctx.progress(0.5, "Decoding")
            with ctx.stage("decode"):
                out = pipe.decode_latent(slat, tex, state["resolution"])
                del slat, tex
            ctx.progress(0.7, "Exporting the GLB")
            with ctx.stage("export_glb"), plain_segments_where_paged():
                # "remove transparent backdrops": None -> this model's export_defaults (ON); the staged Job resolves
                # None itself, a direct call gets the same default here
                alpha = True if params.alpha_mask is None else bool(params.alpha_mask)
                used = eng.export_glb(out, output, texture_size=int(params.texture_size),
                                      decimation=int(params.faces), normal_map=bool(params.normal_map),
                                      remove_hidden=bool(params.remove_hidden), simplifier=params.simplifier,
                                      alpha_mask=alpha)
        keys = ("normal_map", "remove_hidden", "one_sided", "texture_fill", "bvh", "simplifier", "alpha_mask")
        return TextureResult(glb=output, info={"seed": params.seed, "steps": sampler["steps"], **dict(zip(keys, used))})

    def unload(self):
        release(self.runtime)


def register(registry):
    weights = (PIXAL3D, MOGE) + TRELLIS
    registry.add(ModelSpec(
        stage="shape", key="pixal3d", label="Pixal3D — faces and portraits, pixel-aligned to the photo",
        factory=Pixal3DShape, state_format=STATE_FORMAT,
        # Pixal3D's textures carry alpha≈0 patches (the cheek of one face, measured 2026-12-01): "remove transparent backdrops" ON
        export_defaults={"alpha_mask": True},
        # measured with fp32 BiRefNet masks (as the original): the fork's fp16 masks gave visibly worse textures
        # (dark or see-through eyes, a pale patch) on 3 of 3 checked faces
        preferred_background="birefnet_fp32",
        requirements=Requirements(vram_gib=PEAK_VRAM_GIB, ram_gib=PEAK_RAM_GIB, platforms=PLATFORMS,
                                  license=LICENSE, weights=weights, measured_on=MEASURED_ON),
        options=(Option("fov", 0.0, "Camera field of view (radians; 0 = estimate with MoGe-2)", minimum=0.0,
                        maximum=1.5),),
        description="TRELLIS.2-family model conditioned on image features projected through the input camera: "
                    "the visible side follows the photo closely (faces, close-ups). 1024 cascade.",
        available=available,
    ))
    registry.add(ModelSpec(
        stage="texture", key="pixal3d", label="Pixal3D — native texture for Pixal3D shapes",
        factory=Pixal3DTexturer, accepts_states=(STATE_FORMAT,), accepts_external_mesh=False,
        requirements=Requirements(vram_gib=PEAK_VRAM_GIB, ram_gib=PEAK_RAM_GIB, platforms=PLATFORMS,
                                  license=LICENSE, weights=weights, measured_on=MEASURED_ON),
        description="Pixal3D's projected texture flow on its own shape latent, the fork's export.",
        available=available,
    ))
