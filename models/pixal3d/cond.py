"""Pixal3D view-aligned image conditioning, computed only at the voxels that need it.

Pixal3D conditions each flow model on (global, proj):
- global: DINOv3 CLS + register tokens of the image;
- proj: for every voxel, the image features at the voxel's projection into the input camera: the DINOv3 patch-token
  map sampled bilinearly (lr), concatenated with the NAF-upsampled map sampled at the same point (hr) for the
  shape and texture stages.
Upstream (DinoV3ProjFeatureExtractor + ProjGrid) projects and samples the WHOLE R^3 grid (64^3 x 2048 fp32 = 2 GiB),
materializes the NAF map (1024^2 x 1024 fp32 = 4 GiB) and then gathers the occupied voxels. Here only the occupied
voxels are projected and sampled, and NAF is evaluated only at the pixels the bilinear taps read
(neighborhood.sample_naf). Each voxel's value is computed by the same operations, so the result is the same up to
floating-point rounding. One DINOv3 (the fork's streamed TRELLIS.2 image model, same weights as Pixal3D's mirror)
serves every stage; its tokens are computed once per image size.

Stage configs (Pixal3D inference.py IMAGE_COND_CONFIGS):
  ss         image 512,  grid 16, lr only (1024 ch), dense grid
  shape_512  image 512,  grid 32, lr + NAF to 512  (2048 ch)
  shape_1024 image 1024, grid 64 (or the cascade's reduced grid), lr + NAF to 512
  tex_1024   image 1024, grid 64 (same), lr + NAF to 1024
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .neighborhood import sample_naf

STAGES = {
    "ss": dict(image_size=512, grid=16, naf=None),
    "shape_512": dict(image_size=512, grid=32, naf=512),
    "shape_1024": dict(image_size=1024, grid=64, naf=512),
    "tex_1024": dict(image_size=1024, grid=64, naf=1024),
}
GRID_ROTATION = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
FRONT_VIEW = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def grid_points(coords_xyz, resolution, device):
    """World points of grid cells (Pixal3D ProjGrid): linspace(-1, 1, R) per axis, rotated to Blender axes.
    coords_xyz: [N, 3] long (x, y, z) cell indices. Returns [N, 3] fp32."""
    one = torch.linspace(-1, 1, resolution).to(device)
    p = torch.stack([one[coords_xyz[:, 0]], one[coords_xyz[:, 1]], one[coords_xyz[:, 2]]], dim=-1)
    return p @ GRID_ROTATION.to(device).T


def project(points, camera_angle_x, distance, mesh_scale, image_resolution):
    """Pixal3D's ProjGrid.forward + project_points_to_image_batch for a batch of one: points [N, 3] ->
    normalized image coordinates [N, 2] (x, y) for grid_sample (align_corners=False)."""
    device = points.device
    p = points / mesh_scale / 2
    m = FRONT_VIEW.to(device).clone()
    m[1, 3] = -distance
    w2c = torch.linalg.inv(m.float())
    ph = torch.cat([p, torch.ones(p.shape[0], 1, device=device, dtype=p.dtype)], dim=-1)
    pc = (ph[None] @ w2c.T[None])[0, :, :3]
    x_cam, y_cam, z_cam = pc[:, 0], pc[:, 1], pc[:, 2]
    angle = torch.tensor(camera_angle_x, dtype=torch.float32, device=device)
    focal = 16.0 / torch.tan(angle / 2.0) * image_resolution / 32.0
    x_ndc = focal * x_cam / (-z_cam + 1e-8)
    y_ndc = focal * y_cam / (-z_cam + 1e-8)
    xy = torch.stack([x_ndc + image_resolution / 2.0, -y_ndc + image_resolution / 2.0], dim=-1)
    return (xy + 0.5) / image_resolution * 2 - 1


def sample_map(fmap, points_ndc):
    """grid_sample(bilinear, align_corners=False, border) of fmap [1, C, H, W] at [N, 2] points -> [N, C]."""
    return F.grid_sample(fmap, points_ndc.view(1, -1, 1, 2), mode="bilinear", align_corners=False,
                         padding_mode="border")[0, :, :, 0].T


class ProjConditioner:
    """Per-image cache of DINOv3 tokens; builds (global, proj) for a stage and a set of voxels.

    dino: the fork's DinoV3FeatureExtractor (trellis2.modules.image_feature_extractor; streamed in the engine);
    naf: models/pixal3d/naf.NAF; device: CUDA device. Models are moved to the device only while they run."""

    def __init__(self, dino, naf, device, low_vram=True):
        self.dino, self.naf, self.device, self.low_vram = dino, naf, device, low_vram
        self.image = None
        self._tokens = {}

    def set_image(self, image: Image.Image):
        self.image = image
        self._tokens = {}

    def _image_tensor(self, size):
        im = self.image.resize((size, size), Image.LANCZOS)
        a = np.array(im.convert("RGB")).astype(np.float32) / 255
        return torch.from_numpy(a).permute(2, 0, 1).float()[None].to(self.device)

    @torch.no_grad()
    def tokens(self, size):
        """DINOv3 tokens [1, 1 + reg + (size/16)^2, D] of the image at `size`, cached."""
        if size not in self._tokens:
            img = self._image_tensor(size)
            if self.low_vram:
                self.dino.model.to(self.device)
            z = self.dino.extract_features(self.dino.transform(img))
            if self.low_vram:
                self.dino.model.cpu()
            self._tokens[size] = z
        return self._tokens[size]

    @torch.no_grad()
    def __call__(self, stage, coords_xyz, camera, grid_override=None):
        """(global [1, 1+reg, D], proj [N, C]) for the voxels coords_xyz [N, 3] (long, cell indices in the stage grid).
        camera: dict(camera_angle_x, distance, mesh_scale)."""
        cfg = STAGES[stage]
        size, grid = cfg["image_size"], grid_override or cfg["grid"]
        z = self.tokens(size)
        num_reg = getattr(self.dino.model.config, "num_register_tokens", 4)
        z_global = z[:, :1 + num_reg]
        patches = z[:, 1 + num_reg:]
        n = size // self.dino.model.config.patch_size
        fmap = patches.reshape(1, n, n, -1).permute(0, 3, 1, 2)              # [1, D, n, n]
        pts = project(grid_points(coords_xyz.to(self.device), grid, self.device), camera["camera_angle_x"],
                      camera["distance"], camera.get("mesh_scale", 1.0), size)
        lr = sample_map(fmap.float(), pts)
        if cfg["naf"] is None:
            return z_global, lr
        if self.low_vram:
            self.naf.to(self.device)
        hr = sample_naf(self.naf, self._image_tensor(size), fmap.float().contiguous(), (cfg["naf"], cfg["naf"]), pts)
        if self.low_vram:
            self.naf.cpu()
        return z_global, torch.cat([lr, hr], dim=-1)
