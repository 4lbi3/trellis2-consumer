"""Compare the original cubvh with IglBVH (libigl) on real queries recorded during a generation.

Requires an environment with an UNPATCHED CuMesh (with cubvh): there, call
`permissive_bvh.install("capture")` before running the pipeline to record meshes and queries into
cache/bvh_capture, then run this script in the same environment.
For each mesh and query: time (build + query), distance difference, face-id agreement and the
distance between the closest points rebuilt from the uvw weights (face ids may legitimately differ on
ties at shared edges and vertices; the rebuilt point is what matters).
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "shims"))
from cumesh.bvh import cuBVH  # noqa: E402
from permissive_bvh import IglBVH  # noqa: E402

CAP = os.environ.get("TRELLIS_BVH_CAPTURE_DIR", os.path.join(ROOT, "cache", "bvh_capture"))


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main():
    rows = []
    for mesh_path in sorted(glob.glob(f"{CAP}/bvh*_mesh.npz")):
        bid = re.search(r"bvh(\d+)_mesh", mesh_path).group(1)
        m = np.load(mesh_path)
        V = torch.from_numpy(m["V"]).cuda()
        F = torch.from_numpy(m["F"]).cuda()
        ref, t_ref_build = timed(lambda: cuBVH(V, F))
        new, t_new_build = timed(lambda: IglBVH(V, F))
        queries = sorted(glob.glob(f"{CAP}/bvh{bid}_q*_uvw*.npy"),
                         key=lambda p: int(re.search(r"_q(\d+)_", p).group(1)))
        for qp in queries:
            want_uvw = qp.endswith("uvw1.npy")
            P = torch.from_numpy(np.load(qp)).cuda()
            (d0, f0, w0), t_ref = timed(lambda: ref.unsigned_distance(P, return_uvw=want_uvw))
            (d1, f1, w1), t_new = timed(lambda: new.unsigned_distance(P, return_uvw=want_uvw))
            dd = (d0 - d1).abs()
            row = {"mesh": int(bid), "verts": int(V.shape[0]), "faces": int(F.shape[0]),
                   "query": os.path.basename(qp), "n": int(P.shape[0]),
                   "cubvh_s": round(t_ref, 3), "igl_s": round(t_new, 3),
                   "cubvh_build_s": round(t_ref_build, 3), "igl_build_s": round(t_new_build, 3),
                   "dist_absdiff_max": float(dd.max()), "dist_absdiff_p999": float(dd.float().quantile(0.999)) if dd.numel() < 16_000_000 else None,
                   "dist_ref_median": float(d0.median()),
                   "face_agree": round(float((f0 == f1).float().mean()), 5)}
            if want_uvw:
                Vf = V.float()
                p0 = (Vf[F[f0].long()] * w0[..., None]).sum(1)
                p1 = (Vf[F[f1].long()] * w1[..., None]).sum(1)
                pd = (p0 - p1).norm(dim=1)
                row["closest_point_diff_max"] = float(pd.max())
                row["closest_point_diff_mean"] = float(pd.mean())
                row["uvw_sum_err_max"] = float((w1.sum(1) - 1).abs().max())
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(ROOT, "outputs", "bvh_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
