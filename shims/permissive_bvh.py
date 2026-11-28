"""Replacement for `cumesh.cuBVH` (cubvh, derived from instant-ngp under NVIDIA's research-only
license) built on libigl (MPL-2.0): same interface for `unsigned_distance`, the only query
TRELLIS.2 uses (`o_voxel.postprocess.to_glb` and `cumesh.remeshing`).

Semantics replicated from cubvh:
- distances: Euclidean (not squared) distance from each point to the mesh, float32;
- face_id: int64 index of the closest triangle;
- uvw: barycentric weights of the closest point w.r.t. the triangle vertices (v0, v1, v2),
  so that sum(V[F[face_id]] * uvw[..., None]) = closest point.
Results are returned on the device of the input points (GPU); the work runs on the CPU (libigl AABB).

The patched CuMesh (patches/cumesh-01) ships this same IglBVH as `cumesh.cuBVH`. This module is
kept for comparisons against an unpatched CuMesh build: install("capture") records the real cubvh
calls of a generation into TRELLIS_BVH_CAPTURE_DIR, and compare_bvh.py replays them on both.
"""
import os
import time

import numpy as np
import torch

STATS = []  # (n_vertices, n_faces, n_queries, seconds) for every call, for benchmarks


def _barycentric(points, a, b, c):
    """Barycentric weights (float64) of each point on its triangle, robust to degenerate triangles."""
    v0, v1, v2 = b - a, c - a, points - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    ok = np.abs(denom) > 1e-30
    safe = np.where(ok, denom, 1.0)
    v = np.where(ok, (d11 * d20 - d01 * d21) / safe, 0.0)
    w = np.where(ok, (d00 * d21 - d01 * d20) / safe, 0.0)
    u = 1.0 - v - w
    uvw = np.stack([u, v, w], axis=1)
    # degenerate triangle: all weight on the vertex closest to the point
    if not ok.all():
        bad = ~ok
        dist = np.stack([np.linalg.norm(points[bad] - p[bad], axis=1) for p in (a, b, c)], axis=1)
        uvw[bad] = np.eye(3)[dist.argmin(axis=1)]
    return uvw


class IglBVH:
    def __init__(self, vertices, triangles):
        if torch.is_tensor(vertices):
            vertices = vertices.detach().cpu().numpy()
        if torch.is_tensor(triangles):
            triangles = triangles.detach().cpu().numpy()
        import igl
        self.V = np.ascontiguousarray(vertices, dtype=np.float64)
        self.F = np.ascontiguousarray(triangles, dtype=np.int64)
        assert self.F.shape[0] > 8, "BVH needs at least 8 triangles."
        t0 = time.perf_counter()
        self.tree = igl.AABB()
        self.tree.init(self.V, self.F)
        self.build_seconds = time.perf_counter() - t0

    def unsigned_distance(self, positions, return_uvw=False):
        device = positions.device if torch.is_tensor(positions) else torch.device("cuda")
        pos = positions.detach().float()
        prefix = pos.shape[:-1]
        P = np.ascontiguousarray(pos.reshape(-1, 3).cpu().numpy(), dtype=np.float64)
        t0 = time.perf_counter()
        sqr_d, face, closest = self.tree.squared_distance(self.V, self.F, P)
        uvw = None
        if return_uvw:
            tri = self.F[face]
            uvw = _barycentric(closest, self.V[tri[:, 0]], self.V[tri[:, 1]], self.V[tri[:, 2]])
        STATS.append((len(self.V), len(self.F), len(P), time.perf_counter() - t0))
        distances = torch.from_numpy(np.sqrt(sqr_d).astype(np.float32)).to(device).view(*prefix)
        face_id = torch.from_numpy(face.astype(np.int64)).to(device).view(*prefix)
        if uvw is not None:
            uvw = torch.from_numpy(uvw.astype(np.float32)).to(device).view(*prefix, 3)
        return distances, face_id, uvw

    def ray_trace(self, *args, **kwargs):
        raise NotImplementedError("IglBVH: ray_trace is not used by TRELLIS.2")

    def signed_distance(self, *args, **kwargs):
        raise NotImplementedError("IglBVH: signed_distance is not used by TRELLIS.2")


class CaptureBVH:
    """Wrap the original cubvh and save the real meshes and queries (comparisons only)."""
    counter = 0

    def __init__(self, vertices, triangles):
        from cumesh.bvh import cuBVH as Orig
        self.inner = Orig(vertices, triangles)
        CaptureBVH.counter += 1
        self.id = CaptureBVH.counter
        root = os.environ.get("TRELLIS_ROCM_ROOT", os.getcwd())
        self.dir = os.environ.get("TRELLIS_BVH_CAPTURE_DIR", os.path.join(root, "cache", "bvh_capture"))
        os.makedirs(self.dir, exist_ok=True)
        v = vertices.detach().cpu().numpy() if torch.is_tensor(vertices) else vertices
        f = triangles.detach().cpu().numpy() if torch.is_tensor(triangles) else triangles
        np.savez(os.path.join(self.dir, f"bvh{self.id}_mesh.npz"), V=v, F=f)
        self.q = 0

    def unsigned_distance(self, positions, return_uvw=False):
        self.q += 1
        np.save(os.path.join(self.dir, f"bvh{self.id}_q{self.q}_uvw{int(return_uvw)}.npy"),
                positions.detach().float().cpu().numpy())
        return self.inner.unsigned_distance(positions, return_uvw)


def install(backend):
    """Replace cuBVH in cumesh (used by o_voxel.postprocess) and in cumesh.remeshing."""
    import cumesh
    import cumesh.remeshing
    cls = {"igl": IglBVH, "capture": CaptureBVH}[backend]
    cumesh.cuBVH = cls
    cumesh.remeshing.cuBVH = cls
