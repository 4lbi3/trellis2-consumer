"""Pixal3D engine: the fork's Engine (stages, timers, GPU cap, export with meshopt/normal map/BVH) around the
Pixal3D pipeline (models/pixal3d). Opt-in only; the TRELLIS.2 default path is untouched.

Stages: preprocess (BiRefNet + Pixal3D's crop) -> camera (MoGe-2, or a given FOV) -> generate (sparse structure,
shape 512, shape HR, texture, decode) -> export_glb (the fork's export, same options as TRELLIS.2).
"""
import json
import time
from pathlib import Path

import torch
from PIL import Image

import engine as base

from .pipeline import rotate_glb_to_gltf


class Pixal3DEngine(base.Engine):
    """Same interface as engine.Engine.generate(); `pipelines` is fixed to Pixal3D's 1024_cascade."""

    # BiRefNet in fp32, as Pixal3D runs it: with the fork's fp16 mask (equivalent for TRELLIS.2) the slightly different
    # soft edges and crop gave visibly worse Pixal3D textures on 3 of 3 checked faces (dark or see-through eyes, a
    # pale patch); fp32 reproduces the original's camera and look. Costs memory only during preprocessing.
    def __init__(self, paths, stream=True, rembg_dtype="fp32", session=None, verbose=True):
        from .build import build_pipeline
        self.pipelines = ["pixal3d_1024"]
        self.stream, self.profile, self.rembg, self.rembg_dtype = stream, "low-vram", "birefnet", rembg_dtype
        self.verbose = verbose
        self.gpu_limit_gib = base.limit_gpu_memory()
        self.session = Path(session) if session else base.ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
        self.timer = base.Timer(verbose)
        if stream:
            import streaming_models
            self._streaming = streaming_models
        with self.timer("load"):
            self.pipe = build_pipeline(paths["pixal3d"], paths["trellis2"], paths["image_large"], paths["dino"],
                                       paths["birefnet"], paths["naf"], paths.get("moge"), stream=stream,
                                       rembg_fp16=rembg_dtype == "fp16")
            base.release_memory()
        self.load_row = self.timer.rows[-1]

    def export_glb(self, hold, output, *args, **kwargs):
        """The fork's export, with the written mesh rotated into glTF's frame (subject facing +Z): Pixal3D's voxels
        are already in that frame, the export assumes TRELLIS.2's Z-up one (rotate_glb_to_gltf)."""
        write = base.write_glb
        base.write_glb = lambda mesh, path: write(rotate_glb_to_gltf(mesh), path)
        try:
            return super().export_glb(hold, output, *args, **kwargs)
        finally:
            base.write_glb = write

    def generate(self, image, output, pipeline="pixal3d_1024", seed=42, steps=12, texture_size=1024,
                 decimation=200000, preprocessed=False, max_chart_faces=base.MAX_CHART_FACES, normal_map=True,
                 remove_hidden=True, bvh=None, texture_fill="gpu", one_sided=False, remesh_project=0.0,
                 simplifier="auto", fov=None, alpha_mask=True):
        """Image -> GLB. steps: sampling steps of every stage (Pixal3D's default 12); fov: camera FOV in radians
        (None: MoGe-2 estimate, Pixal3D's default). alpha_mask: "remove transparent backdrops" (engine.glb_alpha_mask),
        ON by default for Pixal3D, whose textures carry alpha~0 patches that OPAQUE viewers show black."""
        import cumesh.bvh
        import cumesh.remeshing
        import tiled_decoder
        timer = base.Timer(self.verbose)
        if self.stream:
            self._streaming.STATS.clear()
        bvh_stats = getattr(cumesh.bvh, "STATS", [])
        bvh_stats.clear()
        tiled_decoder.STATS.clear()
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        saved = (self.pipe.decode_shape_slat, self.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc)
        self.pipe.decode_shape_slat = timer.phase("decode_shape", saved[0])
        self.pipe.decode_tex_slat = timer.phase("decode_tex", saved[1])
        cumesh.remeshing.remesh_narrow_band_dc = timer.phase("remesh", saved[2])
        sampler = {"steps": steps}
        try:
            with torch.no_grad():
                if not preprocessed:
                    with timer("preprocess"):
                        image = self.pipe.preprocess_image(image)
                with timer("camera"):
                    camera = self.pipe.estimate_camera(image, fov=fov)
                with timer("generate"):
                    mesh = self.pipe.run(image, camera, seed=seed, preprocess_image=False,
                                         sparse_structure_sampler_params=sampler, shape_slat_sampler_params=sampler,
                                         tex_slat_sampler_params=sampler)[0]
                del image
                with timer("export_glb"), base.plain_segments_where_paged():
                    hold = [mesh]
                    del mesh
                    normal_map, remove_hidden, one_sided, texture_fill, bvh_used, simplifier, alpha_masked = \
                        self.export_glb(hold, output, texture_size=texture_size, decimation=decimation,
                                        max_chart_faces=max_chart_faces, normal_map=normal_map,
                                        remove_hidden=remove_hidden, bvh=bvh, texture_fill=texture_fill,
                                        one_sided=one_sided, remesh_project=remesh_project, simplifier=simplifier,
                                        alpha_mask=alpha_mask)
        finally:
            self.pipe.decode_shape_slat, self.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc = saved
        return {
            "output": str(output), "model": "pixal3d", "camera": camera,
            "params": {"pipeline": pipeline, "seed": seed, "steps": steps, "texture_size": texture_size,
                       "decimation": decimation, "max_chart_faces": max_chart_faces, "normal_map": normal_map,
                       "remove_hidden": remove_hidden, "one_sided": one_sided, "remesh_project": remesh_project,
                       "simplifier": simplifier, "bvh": bvh_used, "texture_fill": texture_fill, "stream": self.stream,
                       "rembg": self.rembg, "rembg_dtype": self.rembg_dtype, "fov": fov,
                       "alpha_mask": alpha_masked},
            "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "gpu_limit_gib": self.gpu_limit_gib,
            "attention": base.attention_backends(),
            "stages": timer.rows, "total_seconds": round(sum(r["seconds"] for r in timer.rows), 1),
            "phases": timer.phases,
            "stream_loads": [{"model": n, "seconds": s, "gib": g}
                             for n, s, g in (self._streaming.STATS if self.stream else [])],
            "glb_bytes": Path(output).stat().st_size,
            "decode_tiles": {"mode": tiled_decoder.mode(), "decoders": list(tiled_decoder.STATS)},
        }
