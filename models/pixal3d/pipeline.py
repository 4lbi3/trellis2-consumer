"""Pixal3D single-image pipeline (TencentARC/Pixal3D master f7cf384, MIT) on the fork's TRELLIS.2 pipeline.

Same stages and parameters as Pixal3D's Pixal3DImageTo3DPipeline.run (proj mode, cascade):
  1. sparse structure: dense 16^3 flow conditioned on the 16^3 projection grid, TRELLIS.2 decoder, pooled to 32^3;
  2. shape 512 on the 32^3 voxels;
  3. upsample with the shape decoder; quantize to the HR grid (Pixal3D's rule, reduced while tokens exceed the
     limit); shape at the HR resolution;
  4. texture at the same grid; 5. decode with TRELLIS.2's decoders (byte-identical checkpoints).
What changes is memory only: the conditioning is computed at the occupied voxels (cond.py, neighborhood.py), the
flow models are TRELLIS.2 classes with weight streaming (flow.py), one DINOv3 serves every stage, and the decoders
are the fork's lean/tiled ones (installed on the TRELLIS.2 classes by the engine).
"""
import math

import numpy as np
import torch
from PIL import Image

from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines import Trellis2ImageTo3DPipeline

from .cond import ProjConditioner, STAGES
from .flow import ProjCond

HR_RESOLUTIONS = {"1024_cascade": 1024, "1536_cascade": 1536}


# Pixal3D's voxel/mesh frame is already glTF's (+Y up, the subject faces +Z towards the input camera: ProjGrid maps
# index (x, y, z) to Blender world (x, -z, y) with the camera on -Y). The fork's to_glb expects TRELLIS.2's Z-up frame
# and writes (p.x, p.z, -p.y); this rotation, applied to the exported mesh, turns that back into Pixal3D's own frame
# (p.x, p.y, p.z). It is applied AFTER the bake: rotating the voxels before it would move every texture lookup by
# one voxel along the mirrored axes (the attribute volume is sampled on the voxel lattice, see the 2026-12-01 notes).
TRELLIS_GLB_TO_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def rotate_glb_to_gltf(mesh):
    """Rotate a trimesh written by the fork's to_glb (vertices, normals, tangents xyz) into glTF's frame with the
    subject facing +Z. A proper rotation: winding, UVs and tangent handedness are unchanged. In place."""
    R = TRELLIS_GLB_TO_GLTF
    normals = mesh.vertex_normals.copy()
    tangents = mesh.vertex_attributes.get("TANGENT")
    mesh.vertices = mesh.vertices @ R.T
    mesh.vertex_normals = normals @ R.T
    if tangents is not None:
        t = tangents.copy()
        t[:, :3] = t[:, :3] @ R.T
        mesh.vertex_attributes["TANGENT"] = t.astype(tangents.dtype)
    return mesh


def distance_from_fov(camera_angle_x, mesh_scale=1.0, image_resolution=512, extend_pixel=0):
    """Pixal3D inference.py: camera distance that fits the unit cube's x extent to the image width."""
    rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = torch.tensor([-1.0, 0.0, 0.0]) @ rot.T / mesh_scale / 2
    xw, yw = gp[0].item(), gp[1].item()
    xt = float(0 - extend_pixel)
    focal = 16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0))
    f_pixels = float((focal * image_resolution / 32.0).item())
    x_ndc = xt - image_resolution / 2.0
    return float(f_pixels * xw / x_ndc - yw)


class Pixal3DPipeline(Trellis2ImageTo3DPipeline):
    """Trellis2ImageTo3DPipeline with Pixal3D's flows, projection conditioning and run()."""

    conditioner: ProjConditioner = None
    moge = None
    max_num_tokens = 49152

    def preprocess_image(self, input: Image.Image) -> Image.Image:
        """Pixal3D's preprocessing: TRELLIS.2's, but the crop keeps a 10% margin around the object (black bg)."""
        has_alpha = input.mode == "RGBA" and not np.all(np.array(input)[:, :, 3] == 255)
        scale = min(1, 1024 / max(input.size))
        if scale < 1:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        if has_alpha:
            output = input
        else:
            input = input.convert("RGB")
            if self.low_vram:
                self.rembg_model.to(self.device)
            output = self.rembg_model(input)
            if self.low_vram:
                self.rembg_model.cpu()
        alpha = np.array(output)[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.1)
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        output = np.array(output.crop(bbox)).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        return Image.fromarray((np.clip(output, 0, 1) * 255).astype(np.uint8))

    @torch.no_grad()
    def estimate_camera(self, image, fov=None, mesh_scale=1.0, image_resolution=512):
        """camera_angle_x from MoGe-2 (Pixal3D's default) or a given FOV (radians); distance from the FOV."""
        if fov is None:
            if self.moge is None:
                raise RuntimeError("MoGe-2 not loaded: pass fov")
            if self.low_vram:
                self.moge.to(self.device)
            a = np.array(image.convert("RGB")).astype(np.float32) / 255.0
            out = self.moge.infer(torch.from_numpy(a).permute(2, 0, 1).to(self.device))
            if self.low_vram:
                self.moge.cpu()
            fx = out["intrinsics"].squeeze().cpu().numpy()[0, 0] * image.width
            fov = 2 * math.atan(image.width / (2 * fx))
        return {"camera_angle_x": float(fov), "distance": distance_from_fov(fov, mesh_scale, image_resolution),
                "mesh_scale": mesh_scale}

    def _cond(self, stage, coords, camera, grid=None, sparse=True):
        """{'cond': ProjCond, 'neg_cond': zeros} for the voxels `coords` [N, 4] (batch, x, y, z)."""
        g, p = self.conditioner(stage, coords[:, 1:].long(), camera, grid_override=grid)
        if sparse:
            c = ProjCond(g, SparseTensor(feats=p, coords=coords))
        else:
            c = ProjCond(g, p[None])
        return {"cond": c, "neg_cond": c.zeros_like()}

    @torch.no_grad()
    def run_shape(self, image, camera, num_samples=1, seed=42, sparse_structure_sampler_params={},
                  shape_slat_sampler_params={}, preprocess_image=True, pipeline_type=None, max_num_tokens=None):
        """Stages 1-3 (sparse structure, shape 512, shape HR). Returns (shape_slat, resolution, grid, image) where
        image is the preprocessed image; the RNG continues from here into run_texture as in Pixal3D's run()."""
        pipeline_type = pipeline_type or self.default_pipeline_type
        hr_resolution = HR_RESOLUTIONS[pipeline_type]
        max_num_tokens = max_num_tokens or self.max_num_tokens
        if preprocess_image:
            image = self.preprocess_image(image)
        self.conditioner.set_image(image)
        torch.manual_seed(seed)
        device = self.device

        # 1. sparse structure: the dense 16^3 grid, all cells in ProjGrid's order (x-major)
        r = STAGES["ss"]["grid"]
        ar = torch.arange(r, device=device)
        cells = torch.stack(torch.meshgrid(ar, ar, ar, indexing="ij"), -1).reshape(-1, 3)
        cells = torch.cat([torch.zeros_like(cells[:, :1]), cells], dim=1)
        cond = self._cond("ss", cells, camera, sparse=False)
        coords = self.sample_sparse_structure(cond, 32, num_samples, sparse_structure_sampler_params)
        del cond

        # 2. shape 512
        cond = self._cond("shape_512", coords, camera)
        lr_slat = self.sample_shape_slat(cond, self.models["shape_slat_flow_model_512"], coords,
                                         shape_slat_sampler_params)
        del cond

        # 3a. upsample and quantize (Pixal3D's rule)
        if self.low_vram:
            self.models["shape_slat_decoder"].to(device)
            self.models["shape_slat_decoder"].low_vram = True
        hr_coords = self.models["shape_slat_decoder"].upsample(lr_slat, upsample_times=4)
        if self.low_vram:
            self.models["shape_slat_decoder"].cpu()
            self.models["shape_slat_decoder"].low_vram = False
        lr_resolution, res = 512, hr_resolution
        while True:
            grid = res // 16
            quant = torch.cat([hr_coords[:, :1],
                               ((hr_coords[:, 1:] + 0.5) / lr_resolution * (grid - 1)).round().int()], dim=1)
            hr_unique = quant.unique(dim=0)
            if hr_unique.shape[0] < max_num_tokens or res == 1024:
                break
            res -= 128
        grid = res // 16
        del lr_slat, hr_coords, quant

        # 3b. shape HR
        cond = self._cond("shape_1024", hr_unique, camera, grid=grid)
        flow = self.models["shape_slat_flow_model_1024"]
        noise = SparseTensor(feats=torch.randn(hr_unique.shape[0], flow.in_channels).to(device), coords=hr_unique)
        params = {**self.shape_slat_sampler_params, **shape_slat_sampler_params}
        if self.low_vram:
            flow.to(device)
        hr_slat = self.shape_slat_sampler.sample(flow, noise, **cond, **params, verbose=True,
                                                 tqdm_desc=f"Sampling HR shape SLat (proj, {res})").samples
        if self.low_vram:
            flow.cpu()
        std = torch.tensor(self.shape_slat_normalization["std"])[None].to(hr_slat.device)
        mean = torch.tensor(self.shape_slat_normalization["mean"])[None].to(hr_slat.device)
        shape_slat = hr_slat * std + mean
        del cond, noise, hr_slat, hr_unique
        self.conditioner.set_image(None)
        return shape_slat, res, grid, image

    @torch.no_grad()
    def run_texture(self, shape_slat, grid, image, camera, tex_slat_sampler_params={}):
        """Stage 4 (texture latent) for a shape latent from run_shape, same image and camera."""
        self.conditioner.set_image(image)
        cond = self._cond("tex_1024", shape_slat.coords, camera, grid=grid)
        tex_slat = self.sample_tex_slat(cond, self.models["tex_slat_flow_model_1024"], shape_slat,
                                        tex_slat_sampler_params)
        del cond
        self.conditioner.set_image(None)
        return tex_slat

    @torch.no_grad()
    def run(self, image, camera, num_samples=1, seed=42, sparse_structure_sampler_params={},
            shape_slat_sampler_params={}, tex_slat_sampler_params={}, preprocess_image=True,
            return_latent=False, pipeline_type=None, max_num_tokens=None):
        """image (preprocessed unless preprocess_image) + camera dict -> [MeshWithVoxel] (Pixal3D run, proj mode)."""
        shape_slat, res, grid, image = self.run_shape(image, camera, num_samples, seed, sparse_structure_sampler_params,
                                                      shape_slat_sampler_params, preprocess_image, pipeline_type,
                                                      max_num_tokens)
        tex_slat = self.run_texture(shape_slat, grid, image, camera, tex_slat_sampler_params)
        out = self.decode_latent(shape_slat, tex_slat, res)
        if return_latent:
            return out, (shape_slat, tex_slat, res)
        return out
