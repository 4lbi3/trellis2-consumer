"""TRELLIS.2 models of the staged pipeline, all running on the fork's engine (weight streaming, lean and tiled
decoders, memory pool, our export).

- background `birefnet`: the background removal of the normal mode (BiRefNet, MIT, fp16).
- shape `trellis2_512`, `trellis2_1024`, `trellis2_1024_cascade`: the normal mode's sampling up to the shape
  latent, then the shape decoder for the mesh. The state (format STATE_FORMAT) keeps the shape latent, the texture
  conditioning and the random generator, so that the native texturer reproduces the normal mode's GLB.
- texture `trellis2`: native, from that state (same calls as the normal mode from the texture sampling on).
- texture `trellis2_mesh`: any mesh (another generator's, or uploaded). The mesh is voxelized and encoded with the
  TRELLIS.2 shape encoder, the texture latent is sampled on it, and the texture decoder runs with subdivision
  guides built from the mesh's own voxels (so it can decode tile by tile, as in the normal mode); the export is
  the normal mode's (face budget, meshoptimizer, normal map, hidden faces), on a remesh of the given surface or on
  the surface itself (remesh option off).
"""
from __future__ import annotations

import os

from stages.registry import (ModelSpec, Option, Requirements, ShapeResult, TextureResult, export_backends,
                             options_with_defaults)

STATE_FORMAT = "trellis2.shape_slat/v1"
LEAN_ENCODER = os.environ.get("TRELLIS_LEAN_ENCODER", "1") != "0"   # 0: the original encoder forward (checks)
ENCODER = "ckpts/shape_enc_next_dc_f16c32_fp16"
MAX_NUM_TOKENS = 49152                    # Trellis2ImageTo3DPipeline.run's default
DEFAULT_STEPS = 12                        # the normal mode's
# ModelSpec.recommended of the texturers: the normal mode's defaults in the web UI
RECOMMENDED = {"steps": DEFAULT_STEPS, "texture_size": 2048, "faces": 500_000, "simplifier": "auto", "normal_map": True,
               "remove_hidden": True}
LICENSE = "code MIT, weights MIT (TRELLIS.2-4B, TRELLIS-image-large); DINOv3 License; BiRefNet MIT"
WEIGHTS = (("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d"),
           ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
           ("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"))
PIPELINE_LABELS = {"512": "TRELLIS.2 512 — fastest",
                   "1024": "TRELLIS.2 1024 direct — more detail",
                   "1024_cascade": "TRELLIS.2 1024 cascade — 512 shape refined to 1024"}
# (allocator reserved, process RSS) GiB, the worst measured; the shape stage alone is lower. RSS: about 6.0 on native
# Windows is the peak of loading the checkpoints (RTX 3060 Laptop, 512), not of a stage; 1024 on Windows was not
# measured (RTX 3060 12 GB, whole run: 5.4). 1024_cascade: 6.2 is the reference of docs/MODEL_REGISTRY.md.
PIPELINE_PEAKS = {"512": (3.9, 6.0), "1024": (4.9, 6.0), "1024_cascade": (4.9, 6.2)}


# ----------------------------------------------------------------------------- helpers

def _available_pipelines():
    from engine import available_pipelines
    return available_pipelines()


def tex_pipelines(resolution):
    """Pipeline types whose texture flow model serves this resolution, available here."""
    have = _available_pipelines()
    return [p for p in (("512",) if resolution == 512 else ("1024_cascade", "1024")) if p in have]


def encoder_path():
    from engine import MAIN_REPO, model_snapshot
    from pathlib import Path
    return str(Path(model_snapshot(MAIN_REPO)) / ENCODER)


def cutout(pipe, image):
    """The first half of Trellis2ImageTo3DPipeline.preprocess_image, with the same calls: an RGBA cut-out, longest
    side <= 1024, not cropped. preprocess_image() of the result gives the normal mode's processed image."""
    import numpy as np
    from PIL import Image
    has_alpha = False
    if image.mode == "RGBA":
        alpha = np.array(image)[:, :, 3]
        if not np.all(alpha == 255):
            has_alpha = True
    scale = min(1, 1024 / max(image.size))
    if scale < 1:
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    if has_alpha:
        return image
    image = image.convert("RGB")
    if pipe.low_vram:
        pipe.rembg_model.to(pipe.device)
    out = pipe.rembg_model(image)
    if pipe.low_vram:
        pipe.rembg_model.cpu()
    return out


def trellis_to_gltf(v):
    """TRELLIS.2's internal frame (Z up) -> glTF (Y up), as o_voxel.postprocess.to_glb converts its output."""
    import numpy as np
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def gltf_to_trellis(v):
    import numpy as np
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def sample_shape(pipe, image, pipeline, seed, sampler):
    """Trellis2ImageTo3DPipeline.run up to the shape latent (num_samples 1), the same calls in the same order.
    Returns (shape_slat, resolution, conditioning of the texture sampling)."""
    import torch
    torch.manual_seed(seed)
    cond_512 = pipe.get_cond([image], 512)
    cond_1024 = pipe.get_cond([image], 1024) if pipeline != "512" else None
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32}[pipeline]
    coords = pipe.sample_sparse_structure(cond_512, ss_res, 1, sampler)
    m = pipe.models
    if pipeline == "512":
        slat = pipe.sample_shape_slat(cond_512, m["shape_slat_flow_model_512"], coords, sampler)
        res = 512
    elif pipeline == "1024":
        slat = pipe.sample_shape_slat(cond_1024, m["shape_slat_flow_model_1024"], coords, sampler)
        res = 1024
    else:
        slat, res = pipe.sample_shape_slat_cascade(cond_512, cond_1024, m["shape_slat_flow_model_512"],
                                                   m["shape_slat_flow_model_1024"], 512, 1024, coords, sampler,
                                                   MAX_NUM_TOKENS)
    tex_cond = cond_512 if pipeline == "512" else cond_1024
    del coords
    return slat, res, tex_cond


def subdivision_guides(slat_coords, voxels, resolution, levels):
    """Subdivision of every upsampling level of the texture decoder, from the voxels the encoder saw.

    slat_coords: (N, 4) [batch, x, y, z] of the latent (resolution R / 2**levels); voxels: (M, 3) occupied voxels
    at resolution R. Child k of a voxel c at level i is at 2c + (k & 1, k >> 1 & 1, k >> 2 & 1) (the order of
    SparseChannel2Spatial) and exists when a voxel of the mesh lies inside it, as in the shape encoder's own
    downsampling. Returns one SparseTensor per level, rows in the order the decoder produces its voxels."""
    import torch
    from trellis2.modules.sparse import SparseTensor
    dev = slat_coords.device
    offsets = torch.tensor([[k & 1, (k >> 1) & 1, (k >> 2) & 1] for k in range(8)], device=dev, dtype=torch.int64)
    coords = slat_coords[:, 1:].long()
    voxels = voxels.to(dev).long()
    guides = []
    for i in range(levels):
        shift = levels - 1 - i                 # level i+1 = resolution R >> shift
        r = resolution >> shift
        occ = voxels >> shift
        occ = torch.unique((occ[:, 0] * r + occ[:, 1]) * r + occ[:, 2])
        child = (coords[:, None, :] * 2 + offsets[None]).reshape(-1, 3)
        keys = (child[:, 0] * r + child[:, 1]) * r + child[:, 2]
        pos = torch.searchsorted(occ, keys).clamp_(max=occ.numel() - 1)
        exists = (occ[pos] == keys).view(-1, 8)
        batch = torch.zeros_like(coords[:, :1])
        guides.append(SparseTensor(feats=torch.where(exists, 1.0, -1.0),
                                   coords=torch.cat([batch, coords], dim=1).int()))
        coords = child.view(-1, 8, 3)[exists]
        del occ, child, keys, pos, exists
    return guides


def offload(pipe, *extra):
    """Every model of the pipeline (and `extra` modules) off the GPU, also after an error (engine.offload_models)."""
    from engine import offload_models
    offload_models(pipe, *extra)


def recover(pipe, exc, *extra):
    """After a failed stage: models at rest, the failed frames' tensors dropped, memory released
    (engine.recover_after_failure). The stages still offload in `finally` on success, as before."""
    from engine import recover_after_failure
    recover_after_failure(pipe, exc, *extra)


# ----------------------------------------------------------------------------- models

class BiRefNetRemover:
    def __init__(self, runtime):
        self.runtime = runtime

    def remove(self, image, ctx):
        import torch
        pipe = self.runtime.engine().pipe
        try:
            with torch.no_grad(), ctx.stage("background"):
                return cutout(pipe, image)
        except BaseException as e:
            recover(pipe, e)
            raise
        finally:
            offload(pipe)

    def unload(self):
        pass


class BiRefNetFP32Remover:
    """BiRefNet in fp32 (the normal mode runs it in fp16: equivalent masks for TRELLIS.2, 4x faster). Its own copy of
    the weights, streamed from the file like the engine's models; the same cut-out calls as the normal mode."""

    def __init__(self, runtime):
        self.runtime, self.model = runtime, None

    def _load(self):
        if self.model is None:
            from pathlib import Path
            from trellis2.pipelines import rembg
            from engine import REMBG, model_snapshot
            d = Path(model_snapshot(REMBG["birefnet"]))
            m = rembg.BiRefNet(model_name=str(d))
            m.model.requires_grad_(False)
            if self.runtime.stream:
                import streaming_models
                streaming_models.StreamedModule(m.model, d / "model.safetensors", "rembg_fp32")
            self.model = m
        return self.model

    def remove(self, image, ctx):
        import types
        import torch
        self.runtime.prepare_gpu()
        model = self._load()
        try:
            with torch.no_grad(), ctx.stage("background"):
                return cutout(types.SimpleNamespace(low_vram=True, device="cuda", rembg_model=model), image)
        except BaseException as e:
            recover(None, e, model)
            raise
        finally:
            model.cpu()

    def unload(self):
        self.model = None


class Trellis2Shape:
    def __init__(self, runtime, pipeline):
        self.runtime, self.pipeline = runtime, pipeline

    def generate(self, rgba, params, ctx):
        from engine import check_cutout
        check_cutout(rgba)          # before loading the models: the same refusals as the normal mode
        pipe = self.runtime.engine([self.pipeline]).pipe
        try:
            return self._generate(rgba, params, ctx)
        except BaseException as e:
            recover(pipe, e)
            raise
        finally:
            offload(pipe)

    def _generate(self, rgba, params, ctx):
        import torch
        import trimesh
        engine = self.runtime.engine([self.pipeline])
        pipe = engine.pipe
        steps = params.steps or DEFAULT_STEPS
        sampler = {"steps": steps}
        with torch.no_grad():
            with ctx.stage("preprocess"):
                image = pipe.preprocess_image(rgba)
            ctx.progress(0.05, "Sampling the shape")
            with ctx.stage("shape"):
                slat, res, tex_cond = sample_shape(pipe, image, self.pipeline, params.seed, sampler)
                rng = torch.get_rng_state()
            state = {"format": STATE_FORMAT, "pipeline": self.pipeline, "resolution": res, "seed": params.seed,
                     "steps": steps, "coords": slat.coords.cpu(), "feats": slat.feats.cpu(), "rng_state": rng,
                     "tex_cond": tex_cond["cond"].cpu()}   # get_cond's neg_cond is zeros_like(cond)
            del tex_cond
            ctx.progress(0.8, "Decoding the shape")
            with ctx.stage("decode_shape"):
                meshes, subs = pipe.decode_shape_slat(slat, res)
                del subs, slat
                m = meshes.pop()
                m.fill_holes()
                v, f = m.vertices.float().cpu().numpy(), m.faces.cpu().numpy()
                del m, meshes
        mesh = trimesh.Trimesh(vertices=trellis_to_gltf(v), faces=f, process=False)
        return ShapeResult(mesh=mesh, state=state, info={"seed": params.seed, "steps": steps, "pipeline": self.pipeline,
                                                         "resolution": res})

    def unload(self):
        pass


def _export_kwargs(params):
    return dict(texture_size=int(params.texture_size), decimation=int(params.faces), normal_map=bool(params.normal_map),
                remove_hidden=bool(params.remove_hidden), simplifier=params.simplifier,
                alpha_mask=bool(params.alpha_mask), **export_backends(params.export_device))


def _used(values):
    keys = ("normal_map", "remove_hidden", "one_sided", "texture_fill", "bvh", "simplifier", "alpha_mask")
    return dict(zip(keys, values))


class Trellis2NativeTexturer:
    """From a TRELLIS.2 shape state: the normal mode from the texture sampling on (same calls, same random state),
    so the GLB is the normal mode's for the same image, pipeline, seed and export options. A seed different from
    the shape's samples another texture on the same shape."""

    def __init__(self, runtime):
        self.runtime = runtime

    def texture(self, mesh, rgba, params, output, ctx, state=None):
        try:
            return self._texture(mesh, rgba, params, output, ctx, state)
        except BaseException as e:
            recover(getattr(self.runtime.current_engine(), 'pipe', None), e)
            raise
        finally:
            offload(getattr(self.runtime.current_engine(), 'pipe', None))

    def _texture(self, mesh, rgba, params, output, ctx, state=None):
        import torch
        from engine import plain_segments_where_paged
        from trellis2.modules.sparse import SparseTensor
        if not state or state.get("format") != STATE_FORMAT:
            raise ValueError("the native TRELLIS.2 texturer needs a TRELLIS.2 shape (use trellis2_mesh for other meshes)")
        pipeline, res = state["pipeline"], state["resolution"]
        engine = self.runtime.engine([pipeline])
        pipe = engine.pipe
        sampler = {"steps": params.steps or state["steps"]}
        with torch.no_grad():
            slat = SparseTensor(feats=state["feats"].to(pipe.device), coords=state["coords"].to(pipe.device))
            cond = state["tex_cond"].to(pipe.device)
            cond = {"cond": cond, "neg_cond": torch.zeros_like(cond)}
            if params.seed == state["seed"]:
                torch.set_rng_state(state["rng_state"])
            else:
                torch.manual_seed(params.seed)
            model = pipe.models["tex_slat_flow_model_512" if pipeline == "512" else "tex_slat_flow_model_1024"]
            ctx.progress(0.05, "Sampling the texture")
            with ctx.stage("texture"):
                tex_slat = pipe.sample_tex_slat(cond, model, slat, sampler)
            del cond
            torch.cuda.empty_cache()
            ctx.progress(0.5, "Decoding")
            with ctx.stage("decode"):
                out = pipe.decode_latent(slat, tex_slat, res)
            del slat, tex_slat
            ctx.progress(0.7, "Exporting the GLB")
            with ctx.stage("export_glb"), plain_segments_where_paged():
                used = engine.export_glb(out, output, **_export_kwargs(params))
        return TextureResult(glb=output, info={"seed": params.seed, "steps": sampler["steps"], **_used(used)})

    def unload(self):
        pass


class Trellis2MeshTexturer:
    """TRELLIS.2's texture stage on any mesh (the T1 path of the upstream Trellis2TexturingPipeline, on the
    fork's engine)."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.encoder = None

    def _encoder(self):
        if self.encoder is None:
            import trellis2.models as models
            enc = models.from_pretrained(encoder_path())   # streamed when the engine streams weights
            enc.requires_grad_(False)
            enc.eval()
            self.encoder = enc
        return self.encoder

    def encode(self, pipe, vertices, faces, resolution, ctx):
        """Voxelize (CPU) and encode a mesh in TRELLIS.2's frame; returns (shape latent, decoder guides)."""
        import lean_encoder
        import o_voxel
        import torch
        from trellis2.modules.sparse import SparseTensor
        with ctx.stage("voxelize"):
            voxels, dual, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
                torch.from_numpy(vertices).float(), torch.from_numpy(faces).long(), grid_size=resolution,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], face_weight=1.0, boundary_weight=0.2,
                regularization_weight=1e-2, timing=False)
        with ctx.stage("encode"):
            x = SparseTensor(feats=dual * resolution - voxels,
                             coords=torch.cat([torch.zeros_like(voxels[:, 0:1]), voxels], dim=-1)).to(pipe.device)
            hold = [x, x.replace(intersected.to(pipe.device))]
            del x, dual, intersected
            enc = self._encoder()
            try:
                if pipe.low_vram:
                    enc.to(pipe.device)
                # same latent as enc(x, hit), with a lower peak (shims/lean_encoder.py)
                slat = lean_encoder.encode(enc, hold) if LEAN_ENCODER else enc(*hold)
            finally:
                hold.clear()
                if pipe.low_vram:
                    enc.cpu()
            # the encoder's caches (neighbour maps of every level) are dead: keep only the latent
            slat = SparseTensor(feats=slat.feats.clone(), coords=slat.coords.clone())
            torch.cuda.empty_cache()
            levels = len(pipe.models["tex_slat_decoder"].blocks) - 1
            guides = subdivision_guides(slat.coords, voxels, resolution, levels)
        return slat, guides

    def texture(self, mesh, rgba, params, output, ctx, state=None):
        from engine import check_cutout
        check_cutout(rgba)          # its conditioning crops the cut-out as the shape models do
        try:
            return self._texture(mesh, rgba, params, output, ctx, state)
        except BaseException as e:
            recover(getattr(self.runtime.current_engine(), 'pipe', None), e, self.encoder)
            raise
        finally:
            offload(getattr(self.runtime.current_engine(), 'pipe', None), self.encoder)

    def _texture(self, mesh, rgba, params, output, ctx, state=None):
        import numpy as np
        import torch
        from engine import plain_segments_where_paged
        from trellis2.representations import MeshWithVoxel
        spec = _SPECS["texture", "trellis2_mesh"]
        opts = options_with_defaults(spec, params.extra)
        R = int(opts["resolution"])
        choices = tex_pipelines(R)
        if not choices:
            raise RuntimeError(f"no TRELLIS.2 texture model for resolution {R} downloaded")
        engine = self.runtime.engine(choices[:1])
        pipe = engine.pipe
        steps = params.steps or DEFAULT_STEPS
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)
        lo, hi = v.min(0), v.max(0)
        center, scale = (lo + hi) / 2, 0.99999 / float((hi - lo).max())
        vt = gltf_to_trellis((v - center) * scale).astype(np.float32)
        # the GLB comes out in TRELLIS.2's glTF frame of the normalized mesh: back to the input's frame
        back = np.eye(4)
        back[:3, :3] /= scale
        back[:3, 3] = center
        with torch.no_grad():
            with ctx.stage("preprocess"):
                image = pipe.preprocess_image(rgba)
            torch.manual_seed(params.seed)
            with ctx.stage("cond"):
                cond = pipe.get_cond([image], R)
            ctx.progress(0.05, "Encoding the mesh")
            slat, guides = self.encode(pipe, vt, f, R, ctx)
            model = pipe.models["tex_slat_flow_model_512" if R == 512 else "tex_slat_flow_model_1024"]
            ctx.progress(0.2, "Sampling the texture")
            with ctx.stage("texture"):
                tex_slat = pipe.sample_tex_slat(cond, model, slat, {"steps": steps})
            del cond, slat
            torch.cuda.empty_cache()
            ctx.progress(0.5, "Decoding")
            with ctx.stage("decode_tex"):
                tex = pipe.decode_tex_slat(tex_slat, guides)
                del tex_slat, guides
                tex.clear_spatial_cache()
                tex = next(iter(tex))          # the one sample, as decode_latent iterates
                out = MeshWithVoxel(torch.from_numpy(vt), torch.from_numpy(f.astype(np.int32)), origin=[-0.5] * 3,
                                    voxel_size=1 / R, coords=tex.coords[:, 1:], attrs=tex.feats,
                                    voxel_shape=torch.Size([*tex.shape, *tex.spatial_shape]),
                                    layout=pipe.pbr_attr_layout)
                del tex
            ctx.progress(0.7, "Exporting the GLB")
            with ctx.stage("export_glb"), plain_segments_where_paged():
                used = engine.export_glb([out], output, remesh=bool(opts["remesh"]), transform=back,
                                         **_export_kwargs(params))
        return TextureResult(glb=output, info={"seed": params.seed, "steps": steps, "resolution": R,
                                               "remesh": bool(opts["remesh"]), "input_faces": int(len(f)),
                                               **_used(used)})

    def unload(self):
        self.encoder = None


# ----------------------------------------------------------------------------- registration

def _any_pipeline(extra=None):
    from model_weights import AnyPipeline
    return (AnyPipeline(),)


def _pipeline(p):
    def needs(extra=None):
        from model_weights import pipeline_keys
        return pipeline_keys(p)
    return needs


def _mesh_texture(extra=None):
    from model_weights import mesh_texture_keys
    return mesh_texture_keys(extra)


_SPECS = {}


def register(registry):
    def add(spec):
        registry.add(spec)
        _SPECS[spec.stage, spec.key] = spec

    add(ModelSpec(
        stage="background", key="birefnet", label="BiRefNet (MIT) — the normal mode's", default=True,
        factory=BiRefNetRemover,
        requirements=Requirements(vram_gib=2.4, ram_gib=6.0, license="code MIT, weights MIT", weights=WEIGHTS[2:],
                                  measured_on="reserved: RTX 3060 Laptop 6 GB (Windows) 2.32, Radeon 780M 2.01, RTX 3060 "
                                              "12 GB 1.79; process RSS: laptop 5.99 (peak of loading the checkpoints, "
                                              "not of this stage), Radeon 780M 3.25, RTX 3060 12 GB 3.17"),
        needs=_any_pipeline))
    add(ModelSpec(
        stage="background", key="birefnet_fp32", label="BiRefNet fp32 (MIT) — full-precision masks",
        factory=BiRefNetFP32Remover,
        requirements=Requirements(vram_gib=4.9, ram_gib=6.1, license="code MIT, weights MIT", weights=WEIGHTS[2:],
                                  measured_on="reserved: RTX 3060 Laptop 6 GB (Windows, 5.0 GiB cap) 4.86, an upper "
                                              "bound under the cap (allocated there: 3.14), RTX 3060 12 GB 3.57, Radeon "
                                              "780M 3.43; process RSS: laptop 6.02 with Pixal3D's engine (peak of "
                                              "loading the checkpoints; this stage: 2.4-3.2)"),
        description="Same model as the default in full precision: slightly different soft edges; the preferred "
                    "cut-out of models measured with it (Pixal3D).",
        needs=lambda extra=None: ("birefnet",)))        # its own copy of the model: no engine

    for p in ("512", "1024", "1024_cascade"):
        vram, ram = PIPELINE_PEAKS[p]
        add(ModelSpec(
            stage="shape", key=f"trellis2_{p}", label=PIPELINE_LABELS[p], default=(p == "512"),
            factory=lambda runtime, p=p: Trellis2Shape(runtime, p),
            requirements=Requirements(vram_gib=vram, ram_gib=ram, license=LICENSE, weights=WEIGHTS,
                                      measured_on="normal mode, RTX 3060 Laptop 6 GB and Radeon 780M; process RSS: see "
                                                  "PIPELINE_PEAKS"),
            state_format=STATE_FORMAT, recommended={"steps": DEFAULT_STEPS},
            description="The normal mode's shape; its state lets the native texturer finish the normal mode's GLB.",
            needs=_pipeline(p)))

    add(ModelSpec(
        stage="texture", key="trellis2", label="TRELLIS.2 (native, for TRELLIS.2 shapes)", default=True,
        factory=Trellis2NativeTexturer,
        requirements=Requirements(vram_gib=4.9, ram_gib=6.0, license=LICENSE, weights=WEIGHTS[:2],
                                  measured_on="normal mode, RTX 3060 Laptop 6 GB and Radeon 780M; process RSS: laptop 5.99 "
                                              "(Windows, peak of loading the checkpoints), RTX 3060 12 GB 5.37 (1024); "
                                              "without an allocator cap the 12 GB card reserved up to 5.62"),
        accepts_states=(STATE_FORMAT,), accepts_external_mesh=False, recommended=RECOMMENDED,
        description="Same GLB as the normal mode for the same seed and export options.",
        needs=_any_pipeline))

    add(ModelSpec(
        stage="texture", key="trellis2_mesh", label="TRELLIS.2 texture on any mesh",
        factory=Trellis2MeshTexturer,
        requirements=Requirements(vram_gib=5.0, ram_gib=5.9, license=LICENSE, weights=WEIGHTS[:2],
                                  measured_on="reserved: Radeon 780M 4.56 (5.46 without an allocator cap), RTX 3060 12 GB "
                                              "3.54 (5.0 GiB cap); process RSS: RTX 3060 12 GB 5.80 after a Pixal3D shape "
                                              "in the same process, Radeon 780M 4.0-4.5"),
        options=(Option("resolution", 1024, "Texture latent resolution", choices=(512, 1024),
                        info="1024 needs the 1024 or 1024_cascade checkpoints"),
                 Option("remesh", True, "Remesh before simplifying",
                        info="On: the normal mode's export (closed surface, meshoptimizer at low budgets, hidden faces "
                             "dropped). Off: keep the given surface and only simplify it.")),
        accepts_external_mesh=True, recommended={**RECOMMENDED, "faces": 200_000},     # as measured (README)
        description="Encodes the mesh with TRELLIS.2's shape encoder and samples a texture on it.",
        needs=_mesh_texture))
