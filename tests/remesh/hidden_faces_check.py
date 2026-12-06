"""The hidden-face removal must not depend on how the source surface is triangulated. CPU, under a minute.

Usage: python tests/remesh/hidden_faces_check.py [--postprocess FILE]
           (default: the installed o_voxel.postprocess; FILE: another version of it)
The remesh offsets a closed surface to both sides. Here the source surface is a closed cube and the remeshed surface is
two concentric cubic shells one voxel outside and one voxel inside it, the inner one facing the enclosed space. The
inner shell is never seen from outside and faces an enclosed space, so all of its faces are hidden; the outer shell is
seen, so none of its faces is. The source cube is triangulated three ways: 12 triangles (faces much larger than a cell
of the occupancy grid), 3,072 triangles, and 12 triangles turned by an oblique rotation. The hidden faces must be the
same in every case.
Control: an open box (the cube without its top) has an open cavity: its inner shell is seen through the opening and
must be kept whole, with the source as coarse as above.
The rasterizer of the visibility test is replaced by a small CPU z-buffer (same clip-space convention as nvdiffrast).
The run uses grid=64, view_subdiv=1, view_res=64. Prints PASS or FAIL.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import torch

GRID, VIEW_SUBDIV, VIEW_RES = 64, 1, 64
HALF = 0.3                                   # half side of the source cube, in the [-0.5, 0.5] box
CENTER = torch.tensor([0.013, -0.021, 0.007], dtype=torch.float64)   # off the grid lines
OFFSET = 1 / GRID                            # the remesh band: one voxel on each side
SUBDIV = 16                                  # 6 faces x 16 x 16 quads x 2 = 3,072 triangles


def rotation(axis=(0.36, 0.48, 0.8), angle=0.7):
    x, y, z = axis
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def cube(half, n=1, outward=True, open_top=False, rot=None):
    """Axis-aligned cube centered at CENTER, each face split into n x n quads, two triangles each. Faces wound so that
    cross(v1 - v0, v2 - v0) points outward (outward=True) or inward. open_top: without its +z face."""
    vertices, faces = [], []
    t = torch.linspace(-1, 1, n + 1, dtype=torch.float64)
    for axis in range(3):
        for sign in (1, -1):
            if open_top and axis == 2 and sign == 1:
                continue
            u, w = (axis + 1) % 3, (axis + 2) % 3
            a, b = torch.meshgrid(t, t, indexing="ij")
            p = torch.zeros(n + 1, n + 1, 3, dtype=torch.float64)
            p[..., axis] = sign
            p[..., u], p[..., w] = a, b
            base = sum(len(x) for x in vertices)
            vertices.append(p.reshape(-1, 3))
            i = torch.arange(n)[:, None] * (n + 1) + torch.arange(n)[None, :]
            i = i.reshape(-1)
            q = torch.stack([i, i + n + 1, i + n + 2, i + 1], dim=1) + base   # counterclockwise around +axis for sign=1
            tri = torch.cat([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            if (sign > 0) != outward:
                tri = tri[:, [0, 2, 1]]
            faces.append(tri)
    v = torch.cat(vertices) * half
    if rot is not None:
        v = v @ rot.T
    return (v + CENTER).float(), torch.cat(faces).int()


def shells(open_top=False, rot=None):
    """The remeshed surface: an outer shell facing out and an inner shell facing the inside. Returns vertices, faces and
    a mask of the inner faces."""
    vo, fo = cube(HALF + OFFSET, open_top=open_top, rot=rot)
    vi, fi = cube(HALF - OFFSET, outward=False, open_top=open_top, rot=rot)
    v = torch.cat([vo, vi])
    f = torch.cat([fo, fi + len(vo)])
    inner = torch.cat([torch.zeros(len(fo), dtype=torch.bool), torch.ones(len(fi), dtype=torch.bool)])
    return v, f, inner


def rasterize(ctx, pos, tri, resolution):
    """CPU stand-in for nvdiffrast.torch.rasterize: pixel centers, depth test on z/w (smaller is nearer), channel 3 =
    triangle id + 1 (0 = empty). No culling, as nvdiffrast."""
    h, w = resolution
    p = pos[0].double()
    xy, z = p[:, :2] / p[:, 3:], p[:, 2] / p[:, 3]
    px = (torch.arange(w, dtype=torch.float64) + 0.5) / w * 2 - 1
    py = (torch.arange(h, dtype=torch.float64) + 0.5) / h * 2 - 1
    gy, gx = torch.meshgrid(py, px, indexing="ij")
    q = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    t = tri.long()
    a, b, c = xy[t[:, 0]], xy[t[:, 1]], xy[t[:, 2]]
    best = torch.full((len(q),), math.inf, dtype=torch.float64)
    ids = torch.zeros(len(q), dtype=torch.long)
    for s in range(0, len(t), 256):
        A, B, C = a[s:s + 256], b[s:s + 256], c[s:s + 256]
        den = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        ok = den.abs() > 1e-12
        den = torch.where(ok, den, torch.ones_like(den))
        dx = q[:, None, 0] - A[None, :, 0]
        dy = q[:, None, 1] - A[None, :, 1]
        l1 = (dx * (C[:, 1] - A[:, 1]) - dy * (C[:, 0] - A[:, 0])) / den
        l2 = ((B[:, 0] - A[:, 0]) * dy - (B[:, 1] - A[:, 1]) * dx) / den
        l0 = 1 - l1 - l2
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0) & ok
        depth = l0 * z[t[s:s + 256, 0]] + l1 * z[t[s:s + 256, 1]] + l2 * z[t[s:s + 256, 2]]
        depth = torch.where(inside, depth, torch.full_like(depth, math.inf))
        d, j = depth.min(dim=1)
        nearer = d < best
        best = torch.where(nearer, d, best)
        ids = torch.where(nearer, j + s + 1, ids)
    out = torch.zeros(1, h, w, 4, dtype=torch.float32)
    out[0, ..., 3] = ids.reshape(h, w).float()
    return out, None


def load(path):
    """The real postprocess.py. Its GPU extensions are replaced by placeholders, the rasterizer by the CPU one."""
    if path is None:
        package = importlib.util.find_spec("o_voxel")
        if package is None:
            sys.exit("FAIL: o_voxel is not installed")
        path = Path(package.submodule_search_locations[0]) / "postprocess.py"
    for name in ("flex_gemm", "flex_gemm.ops", "flex_gemm.ops.grid_sample", "nvdiffrast", "nvdiffrast.torch", "cumesh"):
        sys.modules[name] = MagicMock()
    spec = importlib.util.spec_from_file_location("postprocess_under_test", path)
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    pp.dr.RasterizeCudaContext = lambda *a, **k: None
    pp.dr.rasterize = rasterize
    return pp


def run(pp, name, source, open_top=False, rot=None, expect_inner="all"):
    v, f, inner = shells(open_top=open_top, rot=rot)
    hidden = pp._hidden_faces(v, f, *source, grid=GRID, view_subdiv=VIEW_SUBDIV, view_res=VIEW_RES)
    n_in, n_out = int(inner.sum()), int((~inner).sum())
    h_in, h_out = int((hidden & inner).sum()), int((hidden & ~inner).sum())
    want_in = n_in if expect_inner == "all" else 0
    ok = h_in == want_in and h_out == 0
    print(f"  {name:<34} source {len(source[1]):>5} triangles: hidden inner {h_in}/{n_in} (want {want_in}), "
          f"hidden outer {h_out}/{n_out} (want 0): {'ok' if ok else 'FAILS'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--postprocess", default=None)
    a = ap.parse_args()
    pp = load(a.postprocess)
    if not hasattr(pp, "_hidden_faces"):
        sys.exit("FAIL: this o_voxel.postprocess has no _hidden_faces (patches/trellis2-08 not applied)")
    rot = rotation()
    print("closed cube, inner shell hidden:")
    ok = all([run(pp, "12 triangles", cube(HALF)),
              run(pp, f"{12 * SUBDIV * SUBDIV} triangles", cube(HALF, n=SUBDIV)),
              run(pp, "12 triangles, rotated", cube(HALF, rot=rot), rot=rot),
              run(pp, f"{12 * SUBDIV * SUBDIV} triangles, rotated", cube(HALF, n=SUBDIV, rot=rot), rot=rot)])
    print("control, open box, inner shell kept:")
    ok = all([run(pp, "10 triangles", cube(HALF, open_top=True), open_top=True, expect_inner="none"),
              run(pp, f"{10 * SUBDIV * SUBDIV} triangles", cube(HALF, n=SUBDIV, open_top=True), open_top=True,
                  expect_inner="none")]) and ok
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
