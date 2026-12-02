"""PNG preview of a GLB (4 views, texture + shading) without OpenGL, using the nvdiffrast shim.

Usage: python preview_glb.py IN.glb OUT.png [--size 512]
"""
import argparse
import math

import numpy as np
import torch
import trimesh
from PIL import Image

import nvdiffrast.torch as dr


def look_at(eye, target=(0, 0, 0), up=(0, 1, 0)):
    eye, target, up = map(lambda v: torch.tensor(v, dtype=torch.float32), (eye, target, up))
    f = torch.nn.functional.normalize(target - eye, dim=0)
    s = torch.nn.functional.normalize(torch.linalg.cross(f, up), dim=0)
    u = torch.linalg.cross(s, f)
    m = torch.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fovy=40, near=0.1, far=10):
    t = 1 / math.tan(math.radians(fovy) / 2)
    return torch.tensor([[t, 0, 0, 0], [0, t, 0, 0],
                         [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                         [0, 0, -1, 0]], dtype=torch.float32)


def render(mesh, eye, size, device, background=1.0):
    """RGB view of a textured mesh; light grey when it has no UVs or no texture (the shapes of the staged mode)."""
    v = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    f = torch.tensor(mesh.faces, dtype=torch.int32, device=device)
    texture = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    mvp = (perspective() @ look_at(eye)).to(device)
    clip = torch.cat([v, torch.ones_like(v[:, :1])], 1) @ mvp.T
    rast, _ = dr.rasterize(None, clip[None], f, [size, size])
    if texture is None or uv is None or len(uv) != len(v):
        color = torch.full((size, size, 3), 0.75, device=device)
    else:
        tex = torch.tensor(np.asarray(texture.convert("RGB"), dtype=np.float32) / 255, device=device)
        uvi, _ = dr.interpolate(torch.tensor(uv, dtype=torch.float32, device=device)[None], rast, f)
        H, W = tex.shape[:2]
        px = (uvi[0, ..., 0] * (W - 1)).round().long().clamp(0, W - 1)
        py = ((1 - uvi[0, ..., 1]) * (H - 1)).round().long().clamp(0, H - 1)
        color = tex[py, px]
    # Lambertian shading from the face normal, light at the camera
    fid = rast[0, ..., 3].long() - 1
    tri = v[f.long()]
    n = torch.nn.functional.normalize(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=1)
    light = torch.nn.functional.normalize(torch.tensor(eye, dtype=torch.float32, device=device), dim=0)
    shade = (n[fid.clamp(min=0)] @ light).abs().clamp(0.25, 1.0)[..., None]
    img = torch.where((fid >= 0)[..., None], color * (0.35 + 0.65 * shade), torch.full_like(color, background))
    return (img.flip(0).cpu().numpy() * 255).astype(np.uint8)  # row 0 = y=-1 -> flip


def thumbnail(glb, png, size=384, device="cpu", background=1.0):
    """Single 3/4 view of a GLB, rendered on the CPU by default (does not use the GPU)."""
    mesh = trimesh.load(glb, force="mesh")
    Image.fromarray(render(mesh, (1.5, 1.0, 1.9), size, device, background)).save(png)
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("png")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--cpu", action="store_true", help="render on the CPU (leave the GPU alone)")
    args = ap.parse_args()
    mesh = trimesh.load(args.glb, force="mesh")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    eyes = [(0, 0.3, 2.2), (2.2, 0.3, 0), (0, 0.3, -2.2), (1.5, 1.4, 1.5)]
    tiles = [render(mesh, e, args.size, device) for e in eyes]
    grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    Image.fromarray(grid).save(args.png)
    print("saved", args.png, grid.shape)


if __name__ == "__main__":
    main()
