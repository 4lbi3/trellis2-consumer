"""Synthetic large object for memory tests: two copies of a saved latent side by side along x (the
latent grid and the decoded resolution double: 1024 -> 2048, twice the voxels at every level).

python tests/tiling/make_double.py IN.pt OUT.pt"""
import sys
import torch

lat = torch.load(sys.argv[1])
out = dict(lat)
for k in ("shape", "tex"):
    c = lat[f"{k}_coords"]
    shift = int(c[:, 1].max()) + 1
    c2 = c.clone()
    c2[:, 1] += shift
    out[f"{k}_coords"] = torch.cat([c, c2])
    out[f"{k}_feats"] = torch.cat([lat[f"{k}_feats"], lat[f"{k}_feats"]])
grid = lat["resolution"] // 16
assert int(out["shape_coords"][:, 1:].max()) < 2 * grid
out["resolution"] = 2 * lat["resolution"]
out["image"] = lat["image"] + " x2"
torch.save(out, sys.argv[2])
print(f"{sys.argv[2]}: {out['shape_coords'].shape[0]} latent voxels, resolution {out['resolution']}")
