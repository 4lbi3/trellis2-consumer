"""The guarded projection of the remesh (--remesh-project) must return a surface within its own bounds. CPU, seconds.

Usage: python tests/remesh/guarded_projection_check.py [--remeshing FILE]
           (default: the installed cumesh/remeshing.py; FILE: another version of it, e.g. a patched source tree's)
_guarded_projection moves each vertex a fraction of the way to its closest point on the source surface, but no face may
flip or shrink below min_area_ratio (0.1) of its area: the step of the vertices of such faces is halved and in the end
held. Every face of the result, measured against the same face before the move, must be within these bounds, whatever
the fraction, or the result must be the surface before the move. Cases (planar, z = 0, doubled signed area = the z of
the normal):
  - four valid triangles whose last face flips when the vertices held by the last step pull it over (fraction 1, and
    the same at 0.9, which already passed);
  - 3,000 random strips of four triangles with targets a few edge lengths away, fractions 0.5, 0.9 and 1 (seeded);
  - a strip with a face of zero area before the move: the call returns and the other faces are within the bounds;
  - targets that are a small common shift: nothing to guard, every vertex moves the full fraction.
Prints PASS or FAIL.
"""
import argparse
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import torch

MIN_AREA_RATIO = 0.1                   # _guarded_projection's default
STRIP = torch.tensor([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]])
FLIP_V = [[0.48, 0.30], [0.87, -0.48], [0.32, 1.17], [1.54, 0.45], [1.37, 2.19], [1.68, 2.53]]
FLIP_T = [[2.08, -0.36], [1.32, -0.08], [-1.19, 1.31], [1.55, 0.39], [-0.40, 1.76], [0.45, 2.79]]


def load(path):
    """The real remeshing.py; its compiled extension and BVH are placeholders (the projection only uses PyTorch)."""
    if path is None:
        package = importlib.util.find_spec("cumesh")
        if package is None:
            sys.exit("FAIL: cumesh is not installed")
        path = Path(package.submodule_search_locations[0]) / "remeshing.py"
    package = types.ModuleType("cumesh")
    package.__path__ = [str(Path(path).parent)]
    sys.modules["cumesh"] = package
    sys.modules["cumesh._C"] = MagicMock()
    bvh = types.ModuleType("cumesh.bvh")
    bvh.cuBVH = MagicMock()
    sys.modules["cumesh.bvh"] = bvh
    spec = importlib.util.spec_from_file_location("cumesh.remeshing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lift(p):
    return torch.cat([torch.as_tensor(p, dtype=torch.float32), torch.zeros(len(p), 1)], dim=1)


def area2(x, f):
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    return (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]


def within(v, out, f):
    """Faces of `out` within the bounds against `v` (faces of zero area before the move are not checked), and whether
    `out` is `v` itself (the fallback)."""
    a0, a1 = area2(v, f), area2(out, f)
    ok = (a0 == 0) | ((a0 * a1 > 0) & (a1.abs() >= MIN_AREA_RATIO * a0.abs()))
    return ok, bool(torch.equal(out, v))


def flip_case(gp):
    v, t = lift(FLIP_V), lift(FLIP_T)
    good = True
    for factor in (1.0, 0.9):
        out, stats = gp(v, STRIP, t, factor)
        ok, same = within(v, out, STRIP)
        before, after = area2(v, STRIP), area2(out, STRIP)
        print(f"  four triangles, fraction {factor}: doubled areas {[round(x, 5) for x in before.tolist()]} -> "
              f"{[round(x, 5) for x in after.tolist()]}{' (unchanged surface)' if same else ''}; stats {stats}: "
              f"{'ok' if ok.all() else 'FAILS'}")
        good &= bool(ok.all())
    return good


def random_case(gp, n=3000, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.tensor([[0, 0], [1, 0], [0.5, 1], [1.5, 1], [1, 2], [2, 2]], dtype=torch.float32)
    failed, tried, fallbacks = {}, 0, 0
    while tried < n:
        p = base + 0.3 * torch.randn(6, 2, generator=g)
        if (area2(p, STRIP) <= 0.2).any():
            continue
        target = p + 3.0 * torch.randn(6, 2, generator=g)    # far: a stress, as in thin folds
        tried += 1
        for factor in (0.5, 0.9, 1.0):
            v = lift(p)
            out, _ = gp(v, STRIP, lift(target), factor)
            ok, same = within(v, out, STRIP)
            fallbacks += same
            if not ok.all():
                failed[factor] = failed.get(factor, 0) + 1
    good = not failed
    print(f"  {n} random strips x 3 fractions: out of bounds {failed or 0}, unchanged surface {fallbacks}: "
          f"{'ok' if good else 'FAILS'}")
    return good


def degenerate_case(gp):
    p = [[0, 0], [1, 0], [0.5, 1], [1.5, 1], [1, 2], [2, 2]]
    p[4] = [1.0, 1.0]                       # on the line through vertices 2 and 3: face 2 has zero area
    v = lift(p)
    target = v + torch.tensor([0.05, -0.03, 0.0])
    target[0] += torch.tensor([0.4, 0.9, 0.0])
    out, stats = gp(v, STRIP, target, 1.0)
    ok, _ = within(v, out, STRIP)
    print(f"  a face of zero area before the move: returns, stats {stats}: {'ok' if ok.all() else 'FAILS'}")
    return bool(ok.all())


def free_case(gp):
    v = lift(FLIP_V)
    target = v + torch.tensor([0.02, -0.01, 0.03])
    out, stats = gp(v, STRIP, target, 0.9)
    good = torch.allclose(out, v + 0.9 * (target - v))
    print(f"  common shift: every vertex moves 0.9 of the way, stats {stats}: {'ok' if good else 'FAILS'}")
    return bool(good)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--remeshing", default=None)
    a = ap.parse_args()
    module = load(a.remeshing)
    if not hasattr(module, "_guarded_projection"):
        sys.exit("FAIL: this cumesh.remeshing has no _guarded_projection (patches/cumesh-06 not applied)")
    gp = module._guarded_projection
    ok = all([flip_case(gp), random_case(gp), degenerate_case(gp), free_case(gp)])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
