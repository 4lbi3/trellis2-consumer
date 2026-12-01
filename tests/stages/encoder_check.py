"""Shape encoder of the texture stage on external meshes: the lean forward (shims/lean_encoder.py) against the
original, on one mesh. Prints the voxel count, the GPU peak of each and whether the latents are bitwise equal.

Usage: python tests/stages/encoder_check.py MESH.glb [--resolution 1024] [--mode both|lean|orig]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mesh")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--mode", default="both", choices=["both", "lean", "orig"])
    a = ap.parse_args()
    import numpy as np
    import o_voxel
    import torch
    import lean_encoder
    from stages.artifacts import load_mesh
    from stages.registry import Runtime
    from stages.trellis2 import Trellis2MeshTexturer, gltf_to_trellis
    from trellis2.modules.sparse import SparseTensor
    runtime = Runtime()
    pipe = runtime.engine(["512"]).pipe
    enc = Trellis2MeshTexturer(runtime)._encoder()
    m = load_mesh(a.mesh)
    v = np.asarray(m.vertices, np.float64)
    lo, hi = v.min(0), v.max(0)
    vt = gltf_to_trellis((v - (lo + hi) / 2) * 0.99999 / (hi - lo).max()).astype(np.float32)
    R = a.resolution
    vox, dual, inter = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.from_numpy(vt), torch.from_numpy(np.asarray(m.faces, np.int64)), grid_size=R,
        aabb=[[-0.5] * 3, [0.5] * 3], face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2)
    out = {"mesh": a.mesh, "faces": int(len(m.faces)), "voxels": int(vox.shape[0]), "resolution": R}

    def run(lean):
        x = SparseTensor(feats=dual * R - vox, coords=torch.cat([torch.zeros_like(vox[:, :1]), vox], -1)).cuda()
        hold = [x, x.replace(inter.cuda())]
        del x
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        enc.to("cuda")
        with torch.no_grad():
            z = lean_encoder.encode(enc, hold) if lean else enc(*hold)
        hold.clear()
        enc.cpu()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        res = (z.coords.cpu(), z.feats.cpu())
        del z
        torch.cuda.empty_cache()
        return res, round(peak, 2)

    results = {}
    for name in (["orig", "lean"] if a.mode == "both" else [a.mode]):
        results[name], out[f"{name}_peak_gib"] = run(name == "lean")
    if a.mode == "both":
        (c0, f0), (c1, f1) = results["orig"], results["lean"]
        out["bitwise_equal"] = bool(torch.equal(c0, c1) and torch.equal(f0, f1))
    print(json.dumps(out))
    return 0 if out.get("bitwise_equal", True) else 1


if __name__ == "__main__":
    sys.exit(main())
