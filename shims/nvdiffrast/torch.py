"""Minimal pure-PyTorch replacement for `nvdiffrast.torch`, for TRELLIS.2 on ROCm.

Covers only what `o_voxel.postprocess.to_glb` needs (texture baking):
`RasterizeCudaContext`/`RasterizeGLContext`, `rasterize` and `interpolate`.
nvdiffrast's CUDA rasterizer has no HIP port, its OpenGL backend needs EGL (often missing on
headless servers), and its license is non-commercial.

Conventions replicated from nvdiffrast:
- `pos` in clip space [B, V, 4]; NDC = xyz / w; image row 0 corresponds to y = -1.
- pixel-center sampling: x_ndc = (2 * (col + 0.5) / W) - 1.
- output rast [B, H, W, 4] = (u, v, z_ndc, triangle_id + 1), with 0 = no triangle;
  the point is u * v0 + v * v1 + (1 - u - v) * v2.
- depth test: the smaller z wins (ties: the higher id).
No gradients, no antialiasing, no batch > 1, no range mode.
"""
import torch

__all__ = ["RasterizeCudaContext", "RasterizeGLContext", "rasterize", "interpolate"]

# Maximum number of (triangle, candidate pixel) pairs evaluated at once.
_MAX_CANDIDATES = 1 << 24


class RasterizeCudaContext:
    def __init__(self, device=None, **kwargs):
        self.device = device


RasterizeGLContext = RasterizeCudaContext


def _edge(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


@torch.no_grad()
def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True):
    if pos.dim() != 3 or pos.shape[0] != 1:
        raise NotImplementedError("nvdiffrast shim: only pos [1, V, 4] is supported")
    if ranges is not None:
        raise NotImplementedError("nvdiffrast shim: range mode is not supported")
    H, W = int(resolution[0]), int(resolution[1])
    device = pos.device
    p = pos[0].float()
    ndc = p[:, :3] / p[:, 3:4]
    # continuous pixel coordinates: the center of pixel (c, r) is (c + 0.5, r + 0.5)
    sx = (ndc[:, 0] + 1) * 0.5 * W
    sy = (ndc[:, 1] + 1) * 0.5 * H
    sz = ndc[:, 2]
    tri = tri.long()
    F = tri.shape[0]

    # per-pixel key: (quantized z, id) packed into int64 for scatter_reduce(amin)
    best = torch.full((H * W,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device)

    x0, x1, x2 = sx[tri[:, 0]], sx[tri[:, 1]], sx[tri[:, 2]]
    y0, y1, y2 = sy[tri[:, 0]], sy[tri[:, 1]], sy[tri[:, 2]]
    z0, z1, z2 = sz[tri[:, 0]], sz[tri[:, 1]], sz[tri[:, 2]]
    area = _edge(x0, y0, x1, y1, x2, y2)
    cmin = torch.clamp(torch.ceil(torch.minimum(torch.minimum(x0, x1), x2) - 0.5), 0, W).long()
    cmax = torch.clamp(torch.floor(torch.maximum(torch.maximum(x0, x1), x2) - 0.5), -1, W - 1).long()
    rmin = torch.clamp(torch.ceil(torch.minimum(torch.minimum(y0, y1), y2) - 0.5), 0, H).long()
    rmax = torch.clamp(torch.floor(torch.maximum(torch.maximum(y0, y1), y2) - 0.5), -1, H - 1).long()
    bw = (cmax - cmin + 1).clamp(min=0)
    bh = (rmax - rmin + 1).clamp(min=0)
    count = bw * bh
    count = torch.where(area.abs() > 1e-12, count, torch.zeros_like(count))

    valid = torch.nonzero(count > 0).squeeze(1)
    if valid.numel():
        cum = torch.cumsum(count[valid], 0)
        start = 0
        while start < valid.numel():
            base = cum[start - 1] if start > 0 else cum.new_zeros(())
            end = int(torch.searchsorted(cum, base + _MAX_CANDIDATES, right=True).item())
            end = max(end, start + 1)
            ids = valid[start:end]
            cnt = count[ids]
            fid = torch.repeat_interleave(ids, cnt)
            offs = torch.arange(fid.numel(), device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            w = bw[fid]
            col = cmin[fid] + offs % w
            row = rmin[fid] + offs // w
            px = col.float() + 0.5
            py = row.float() + 0.5
            a = area[fid]
            b0 = _edge(x1[fid], y1[fid], x2[fid], y2[fid], px, py) / a
            b1 = _edge(x2[fid], y2[fid], x0[fid], y0[fid], px, py) / a
            b2 = 1 - b0 - b1
            inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
            if inside.any():
                fid, col, row = fid[inside], col[inside], row[inside]
                b0, b1, b2 = b0[inside], b1[inside], b2[inside]
                z = b0 * z0[fid] + b1 * z1[fid] + b2 * z2[fid]
                zq = ((z.clamp(-1, 1) + 1) * 0.5 * ((1 << 30) - 1)).long()
                key = (zq << 32) | ((1 << 32) - 1 - fid)  # smaller z wins; ties: higher id
                best.scatter_reduce_(0, row * W + col, key, reduce="amin")
            start = end

    hit = best != torch.iinfo(torch.int64).max
    rast = torch.zeros((H * W, 4), dtype=torch.float32, device=device)
    if hit.any():
        pix = torch.nonzero(hit).squeeze(1)
        fid = (1 << 32) - 1 - (best[pix] & ((1 << 32) - 1))
        px = (pix % W).float() + 0.5
        py = (pix // W).float() + 0.5
        a = area[fid]
        b0 = _edge(x1[fid], y1[fid], x2[fid], y2[fid], px, py) / a
        b1 = _edge(x2[fid], y2[fid], x0[fid], y0[fid], px, py) / a
        z = b0 * z0[fid] + b1 * z1[fid] + (1 - b0 - b1) * z2[fid]
        rast[pix] = torch.stack([b0, b1, z, fid.float() + 1], dim=1)
    rast = rast.view(1, H, W, 4)
    return rast, torch.zeros_like(rast)


@torch.no_grad()
def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    if attr.dim() == 2:
        attr = attr.unsqueeze(0)
    if attr.shape[0] != 1 or rast.shape[0] != 1:
        raise NotImplementedError("nvdiffrast shim: only batch 1 is supported")
    H, W = rast.shape[1:3]
    C = attr.shape[-1]
    r = rast[0].reshape(-1, 4)
    out = torch.zeros((H * W, C), dtype=attr.dtype, device=attr.device)
    pix = torch.nonzero(r[:, 3] > 0).squeeze(1)
    if pix.numel():
        fid = r[pix, 3].long() - 1
        t = tri.long()[fid]
        u = r[pix, 0:1].to(attr.dtype)
        v = r[pix, 1:2].to(attr.dtype)
        a = attr[0]
        out[pix] = u * a[t[:, 0]] + v * a[t[:, 1]] + (1 - u - v) * a[t[:, 2]]
    return out.view(1, H, W, C), None
