"""The normals baked from the full-resolution mesh must not depend on the winding of its faces. CPU, a few seconds.

Usage: python tests/normal_map/winding_check.py [--postprocess FILE]
           (default: the installed o_voxel.postprocess; FILE: another version of it)
A sphere and a rotated box with sharp edges are meshed on a voxel grid as the decoder does, every quad wound by its
grid axis. Half of the faces are then flipped at random (seeded), the barycentric coordinates of the texels with them,
and the code of the bake (_surface_normals) runs on both meshes: the normals must stay the same and near the true ones.
Control: a plain area-weighted sum on the same meshes must fail, or the test proves nothing. Prints PASS or FAIL.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import torch

GRID, TEXELS = 96, 200_000
MAX_CHANGE = 0.1  # degrees, any texel
# degrees: mean error against the true normals, and share of the texels more than 20 degrees off (the box's edges)
BOUNDS = {"sphere": (1.0, 0.0), "box": (3.0, 0.06)}
AXIS, ANGLE = torch.tensor([0.36, 0.48, 0.8], dtype=torch.float64), 0.7


def rotation():
    x, y, z = AXIS.tolist()
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(ANGLE) * k + (1 - math.cos(ANGLE)) * (k @ k)


ROT = rotation()


def sphere(p):
    return p.norm(dim=-1) - 0.7


def sphere_normals(p):
    return torch.nn.functional.normalize(p, dim=-1)


def box(p):
    q = (p @ ROT).abs() - 0.5
    return q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)


def box_normals(p):
    q = p @ ROT
    i = q.abs().argmax(dim=1, keepdim=True)
    return torch.zeros_like(q).scatter_(1, i, q.gather(1, i).sign()) @ ROT.T


def voxel_mesh(sdf):
    """One vertex per voxel crossed by the surface, one quad per crossed grid edge, wound by the axis of the edge."""
    g = torch.linspace(-1, 1, GRID, dtype=torch.float64)
    p = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1)
    d = sdf(p)
    total = torch.zeros(GRID ** 3, 3, dtype=torch.float64)
    count = torch.zeros(GRID ** 3, 1, dtype=torch.float64)
    stride = torch.tensor([GRID * GRID, GRID, 1])
    quads = []
    for axis in range(3):
        d0, d1 = d.narrow(axis, 0, GRID - 1), d.narrow(axis, 1, GRID - 1)
        e = ((d0 < 0) != (d1 < 0)).nonzero()
        a = (e * stride).sum(dim=1)
        da, db = d.reshape(-1)[a], d.reshape(-1)[a + stride[axis]]
        x = p.reshape(-1, 3)[a].clone()
        x[:, axis] += da / (da - db) * (g[1] - g[0])
        u, v = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        cells = torch.stack([a, a - u, a - u - v, a - v], dim=1)  # the voxels around the edge
        for c in cells.T:
            total.index_add_(0, c, x)
            count.index_add_(0, c, torch.ones(len(c), 1, dtype=torch.float64))
        quads.append(cells)
    quads = torch.cat(quads)
    used, quads = quads.unique(return_inverse=True)
    faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return (total[used] / count[used]).float(), faces.int()


def angle(a, b):
    a, b = a.double(), b.double()
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a, b, dim=-1).norm(dim=-1), (a * b).sum(dim=-1)))


def plain_sum(vertices, faces, face_id, uvw, side):
    """The control: interpolated area-weighted vertex normals, the sign chosen per texel only."""
    f = faces.long()
    v0, v1, v2 = vertices[f].unbind(1)
    fn = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(vertices)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    vn = torch.nn.functional.normalize(vn, dim=-1)
    n = torch.nn.functional.normalize((vn[f[face_id.long()]] * uvw.unsqueeze(-1)).sum(dim=1), dim=-1)
    return torch.where((n * side).sum(dim=-1, keepdim=True) < 0, -n, n)


def check(name, sdf, normals, bake):
    vertices, faces = voxel_mesh(sdf)
    rng = torch.Generator().manual_seed(0)
    face_id = torch.randint(len(faces), (TEXELS,), generator=rng).int()
    uvw = torch.rand(TEXELS, 3, generator=rng)
    uvw /= uvw.sum(dim=1, keepdim=True)
    truth = normals((vertices[faces[face_id.long()].long()] * uvw.unsqueeze(-1)).sum(dim=1).double()).float()
    flip = torch.rand(len(faces), generator=rng) < 0.5
    flipped = torch.where(flip[:, None], faces[:, [0, 2, 1]], faces)
    # the same point of a flipped triangle has its barycentric coordinates permuted like the corners
    uvw_flipped = torch.where(flip[face_id.long()][:, None], uvw[:, [0, 2, 1]], uvw)
    a = bake(vertices, faces, face_id, uvw, truth)
    b = bake(vertices, flipped, face_id, uvw_flipped, truth)
    change, error = angle(a, b), torch.maximum(angle(a, truth), angle(b, truth))
    mean, off = BOUNDS[name]
    ok = bool(change.max() <= MAX_CHANGE and error.mean() <= mean and (error > 20).double().mean() <= off)
    print(f"  {name}: {len(faces)} faces, change max {change.max():.4f} deg ({100 * (change > 1).double().mean():.1f}% "
          f"of the texels over 1 deg); error mean {error.mean():.2f} deg, over 20 deg "
          f"{100 * (error > 20).double().mean():.2f}%: {'ok' if ok else 'FAILS'}")
    return ok


def load(path):
    """The real postprocess.py. Its GPU extensions are replaced by placeholders: the normals only use PyTorch, and
    importing them would start the GPU runtime."""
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
    return pp


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--postprocess", default=None)
    a = ap.parse_args()
    pp = load(a.postprocess)
    if not hasattr(pp, "_surface_normals"):
        sys.exit("FAIL: this o_voxel.postprocess has no _surface_normals (patches/trellis2-19 not applied)")
    shapes = [("sphere", sphere, sphere_normals), ("box", box, box_normals)]
    print("bake:")
    ok = all([check(*s, pp._surface_normals) for s in shapes])
    print("control (plain sum), must fail:")
    control = any([check(*s, plain_sum) for s in shapes])
    print("PASS" if ok and not control else "FAIL")
    sys.exit(0 if ok and not control else 1)


if __name__ == "__main__":
    main()
