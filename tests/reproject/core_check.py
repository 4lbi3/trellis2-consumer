"""Photo reprojection (stages/reproject/core.py), synthetic cases on the CPU (review 05/12, C1).

python tests/reproject/core_check.py [--part perspective|poisson|landmarks ...]

1. perspective: the camera rasterizer must give perspective-correct barycentrics and clip at the near plane.
   - round trip: every pixel center covered by an oblique triangle (depth 0.8 to 3.4), lifted to 3-D with the
     rasterizer's barycentrics (unproject) and projected again, must come back to its center (1e-3 px);
   - a triangle entirely behind the camera must not appear, the face in front of it must keep every pixel;
   - a triangle crossing the near plane must cover exactly the pixels whose ray meets it at depth >= NEAR (ray
     casting; pixels within 1e-4 of an edge are not counted), and its round trip must hold too;
   - a texel behind the camera that projects inside the image must not count as seen by the photo.
   Control: screen-space (affine) barycentrics on the same triangle must miss the round trip, or the test proves
   nothing. With no face at the near plane, coverage, face ids and depth must stay bitwise as before.
2. poisson: the blend solver must give a finite solution: the texture itself for a constant 5 x 5 RGB texture with
   confidence zero (the initial blend already solves the system), the dense solution of the same energy on a general
   case, the same result when the photo samples of unseen texels are NaN/inf, and no 0/0 on a texture constant up to
   rounding.
3. landmarks: the camera refit must keep the MediaPipe ids of the render points that hit the mesh and measure the
   error in the photo's inter-ocular distance (eye corners 33 and 263): with 263 hits (no IndexError) and with the
   first ids missed (the right eyes, not the ones at positions 33 and 263 of the shortened list), the refit must
   bring the landmarks within 0.02 IOD. With an eye corner missing from the photo or too few hits the refit is
   skipped, the reason given and the camera kept.
The rasterizer is the fork's pure-PyTorch nvdiffrast shim (the one the reprojection uses). No GPU is used. Prints
PASS or FAIL per check; exit status 0 when every check passes.
"""
import argparse
import os
import sys
from pathlib import Path

for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_var] = ""

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import nvdiffrast.torch as dr  # noqa: E402
from stages.reproject import core  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


# ----------------------------------------------------------------------------- 1. perspective and near plane

W = H = 64
CAM = dict(yaw=0.25, pitch=-0.15, roll=0.05, dist=2.0, cx=0.0, cy=0.0, fov=45.0)


def to_object(cam, Zc):
    """Camera-space depth Z along the ray of each pixel center -> object coordinates [H, W, 3] (float64)."""
    f = 0.5 * H / np.tan(np.radians(cam["fov"]) / 2)
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    a = (px - W / 2 - cam["cx"] * W) / f
    b = -(py - H / 2 - cam["cy"] * H) / f
    R = core.rot(cam["yaw"], cam["pitch"], cam["roll"])
    origin = R.T @ np.array([0.0, 0.0, cam["dist"]])
    d = np.stack([a, b, -np.ones_like(a)], -1) @ R            # R^T (a, b, -1) per pixel
    return origin, d                                            # X(Z) = origin + Z d


def ray_cast(tri, cam):
    """Ground truth: per pixel center, does the ray meet the triangle at depth >= NEAR, and how far from an edge."""
    origin, d = to_object(cam, None)
    A, B, C = tri
    n = np.cross(B - A, C - A)
    den = d @ n
    Z = (n @ (A - origin)) / np.where(np.abs(den) > 1e-12, den, np.nan)
    P = origin + Z[..., None] * d
    # barycentrics of P in the triangle
    v0, v1, v2 = B - A, C - A, P - A
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den2 = d00 * d11 - d01 * d01
    l1 = (d11 * d20 - d01 * d21) / den2
    l2 = (d00 * d21 - d01 * d20) / den2
    lam = np.stack([1 - l1 - l2, l1, l2], -1)
    inside = (lam.min(-1) >= 0) & (Z >= core.NEAR)
    margin = np.minimum(np.abs(lam).min(-1), np.abs(Z - core.NEAR))
    return inside, margin


def round_trip(X, F, rast, cam):
    """Pixel centers covered by the raster -> unproject -> project; the error in pixels per covered pixel."""
    hit = rast[..., 3] > 0
    rows, cols = torch.nonzero(hit, as_tuple=True)
    pts = np.stack([cols.numpy() + 0.5, rows.numpy() + 0.5], 1).astype(np.float64)
    P3, ok = core.unproject(X, F, rast, pts)
    x, y, Z = core.project(P3, cam, W, H)
    err = np.hypot(x.numpy() - pts[:, 0], y.numpy() - pts[:, 1])
    return pts, err, ok


def part_perspective():
    # oblique triangle: depth 0.8 to 3.4 from the camera (yaw/pitch/roll not zero)
    R = core.rot(CAM["yaw"], CAM["pitch"], CAM["roll"])

    def at(xc, yc, Z):            # camera-space point at depth Z -> object coordinates
        return R.T @ np.array([xc, yc, CAM["dist"] - Z])
    tri = np.stack([at(-0.30, -0.35, 0.8), at(1.6, -0.9, 3.4), at(-0.7, 1.3, 2.6)])
    X = torch.from_numpy(tri).double()
    F = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    rast = core.raster(dr, X, F, CAM, W, H, W, H)
    pts, err, ok = round_trip(X, F, rast, CAM)
    i = int(np.argmin(np.abs(pts - 20.5).sum(1)))
    xr, yr, _ = core.project(core.unproject(X, F, rast, pts[i:i + 1])[0], CAM, W, H)
    check("perspective: round trip of every covered pixel center within 1e-3 px", ok.all() and err.max() < 1e-3,
          f"{len(pts)} pixels, max error {err.max():.4f} px, mean {err.mean():.4f} px; "
          f"pixel (20.5, 20.5) -> ({xr.item():.3f}, {yr.item():.3f})")
    # control: affine (screen-space) barycentrics of the same triangle must fail the round trip
    x, y, Z = core.project(X, CAM, W, H)
    affine, _ = dr.rasterize(None, core.to_clip(x, y, Z, W, H).contiguous(), F, (H, W))
    _, err_aff, _ = round_trip(X, F, affine[0], CAM)
    check("perspective control: affine barycentrics miss the round trip", err_aff.max() > 0.5,
          f"max error {err_aff.max():.2f} px")

    # a face entirely behind the camera (depth -0.4 to -1.2) and a face in front of it (depth 1.5)
    front = np.stack([at(-2, -2, 1.5), at(2, -2, 1.5), at(2, 2, 1.5), at(-2, 2, 1.5)])
    back = np.stack([at(-0.3, -0.3, -0.4), at(0.6, -0.2, -1.2), at(-0.2, 0.5, -0.8)])
    X = torch.from_numpy(np.concatenate([front, back])).double()
    F = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=torch.int32)
    fid = core.raster(dr, X, F, CAM, W, H, W, H)[..., 3].long()
    check("near plane: a face behind the camera does not appear", (fid == 3).sum().item() == 0 and (fid > 0).all(),
          f"{(fid == 3).sum().item()} pixels of the face behind, {(fid == 0).sum().item()} pixels empty")

    # triangles crossing the near plane: one vertex behind the camera, then two
    for label, tri in (("one vertex behind", np.stack([at(-0.2, -0.1, -0.6), at(0.9, -0.7, 2.0), at(-0.8, 0.9, 1.6)])),
                       ("two vertices behind", np.stack([at(0.3, -0.4, -0.5), at(-0.05, -0.02, 0.4),
                                                         at(-0.6, 0.7, -0.9)]))):
        X = torch.from_numpy(tri).double()
        F = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        rast = core.raster(dr, X, F, CAM, W, H, W, H)
        gt, margin = ray_cast(tri, CAM)
        got = (rast[..., 3] > 0).numpy()
        wrong = (got != gt) & (margin > 1e-4)
        check(f"near plane ({label}): the triangle covers exactly the pixels it reaches at depth >= NEAR",
              wrong.sum() == 0 and gt.sum() > 100,
              f"{gt.sum()} pixels expected, {got.sum()} rasterized, {wrong.sum()} wrong away from the edges")
        pts, err, ok = round_trip(X, F, rast, CAM)
        check(f"near plane ({label}): round trip within 1e-3 px", ok.all() and len(err) and err.max() < 1e-3,
              f"{len(pts)} pixels, max error {err.max() if len(err) else float('nan'):.4f} px")

    # nothing crosses the near plane: coverage, face ids and depth as the plain rasterizer gives them
    g = torch.Generator().manual_seed(1)
    X = (torch.rand(300, 3, generator=g, dtype=torch.float64) - 0.5) * 1.2
    F = torch.randint(0, 300, (400, 3), generator=g, dtype=torch.int32)
    x, y, Z = core.project(X, CAM, W, H)
    plain, _ = dr.rasterize(None, core.to_clip(x, y, Z, W, H).contiguous(), F, (H, W))
    new = core.raster(dr, X, F, CAM, W, H, W, H)
    same = torch.equal(new[..., 2:], plain[0, ..., 2:])
    check("in front of the near plane: coverage, face ids and depth unchanged (bitwise)", same,
          f"{(plain[0, ..., 3] > 0).sum().item()} pixels covered")

    # a texel behind the camera, projecting inside the image where the depth buffer is empty
    Pt = torch.from_numpy(np.stack([at(0.1, 0.05, -0.5), at(0.1, 0.05, 1.0)])).double().view(1, 2, 3)
    covered = torch.ones(1, 2, dtype=torch.bool)
    Zbuf = torch.full((H, W), 1e9, dtype=torch.float64)
    if hasattr(core, "texel_visibility"):
        _, _, _, vis = core.texel_visibility(Pt, covered, CAM, Zbuf, W, H)
    else:   # the starting code, inline in reproject()
        xs, ys, Zt = core.project(Pt.reshape(-1, 3), CAM, W, H)
        xs, ys, Zt = xs.view(1, 2), ys.view(1, 2), Zt.view(1, 2)
        inimg = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1) & covered
        xi, yi = xs.round().long().clamp(0, W - 1), ys.round().long().clamp(0, H - 1)
        vis = inimg & (Zt - Zbuf[yi, xi] < 0.01)
    check("visibility: a texel behind the camera is not seen, one in front is", vis.tolist() == [[False, True]],
          f"visible {vis.tolist()}")


# ----------------------------------------------------------------------------- 2. Poisson solver

def edges(h, w, holes=()):
    valid_r, valid_d = torch.ones(h, w), torch.ones(h, w)
    valid_r[:, -1] = 0
    valid_d[-1, :] = 0
    for i, j in holes:                      # cut a few edges, as the surface-neighbour test does
        valid_r[i, j] = 0
        valid_d[j % h, i % w] = 0
    return valid_r, valid_d


def dense_solution(T, P, c, valid_r, valid_d, covered, alpha, beta):
    """The minimizer of the energy in solve_poisson's docstring, by a dense solve in float64 (independent of the CG)."""
    h, w = c.shape
    n = h * w
    T, P, c, covered = T.double(), P.double(), c.double(), covered.double()
    a = ((alpha * (1 - c) ** 2 + 1e-3) * covered + (1 - covered) * 1e3).flatten()
    b = (beta * c).flatten()
    M = torch.diag(a + b)
    rhs = a[:, None] * T.reshape(n, 3) + b[:, None] * P.reshape(n, 3)
    for (di, dj), valid in (((0, 1), valid_r), ((1, 0), valid_d)):
        for i in range(h):
            for j in range(w):
                if not valid[i, j]:
                    continue
                p, q = i * w + j, ((i + di) % h) * w + (j + dj) % w
                cij = min(c[i, j].item(), c[(i + di) % h, (j + dj) % w].item())
                g = cij * (P.reshape(n, 3)[p] - P.reshape(n, 3)[q]) + (1 - cij) * (T.reshape(n, 3)[p] - T.reshape(n, 3)[q])
                M[p, p] += 1
                M[q, q] += 1
                M[p, q] -= 1
                M[q, p] -= 1
                rhs[p] += g
                rhs[q] -= g
    return torch.linalg.solve(M, rhs).reshape(h, w, 3)


def part_poisson():
    log = []
    # a constant RGB texture with confidence zero: the initial solution already solves the system
    T = torch.tensor([0.4, 0.5, 0.6]).expand(5, 5, 3).contiguous()
    P = torch.rand(5, 5, 3)
    c = torch.zeros(5, 5)
    valid_r, valid_d = edges(5, 5)
    R = core.solve_poisson(T, P, c, valid_r, valid_d, torch.ones(5, 5), 1.0, 1.0, 600, log.append)
    fin = int(torch.isfinite(R).sum())
    check("poisson: constant texture, confidence zero -> the texture itself", fin == 75 and torch.equal(R, T),
          f"{fin}/75 finite, max |R - T| {(R - T).abs().nan_to_num(9.0).max().item():.2e}; log {log[-1:]}")

    # a general case must match a dense solve of the same energy (the iteration converges, no NaN)
    g = torch.Generator().manual_seed(2)
    h, w = 9, 11
    T, P = torch.rand(h, w, 3, generator=g), torch.rand(h, w, 3, generator=g)
    c = torch.rand(h, w, generator=g) * (torch.rand(h, w, generator=g) > 0.4)
    covered = (torch.rand(h, w, generator=g) > 0.15).float()
    c = c * covered                         # as in reproject(): no confidence outside the atlas charts
    valid_r, valid_d = edges(h, w, holes=((2, 3), (5, 7), (7, 1)))
    valid_r, valid_d = valid_r * covered * covered.roll(-1, 1), valid_d * covered * covered.roll(-1, 0)
    log = []
    R = core.solve_poisson(T, P, c, valid_r, valid_d, covered, 1.0, 1.0, 600, log.append)
    ref = dense_solution(T, P, c, valid_r, valid_d, covered, 1.0, 1.0)
    err = (R.double() - ref).abs().max().item() if torch.isfinite(R).all() else float("inf")
    check("poisson: a general case matches the dense solve within 1e-4", err < 1e-4, f"max error {err:.2e}; {log[-1:]}")

    # texels the photo does not see (c = 0) may carry NaN or inf in P: the solution must not change
    P2 = P.clone()
    unseen = (c == 0)
    P2[unseen] = float("nan")
    P2[unseen.nonzero()[:3].unbind(1)] = float("inf")
    R2 = core.solve_poisson(T, P2, c, valid_r, valid_d, covered, 1.0, 1.0, 600, lambda s: None)
    check("poisson: NaN/inf in P where the confidence is zero leave the solution unchanged",
          torch.isfinite(R2).all().item() and torch.equal(R2, R),
          f"{int(torch.isfinite(R2).sum())}/{R2.numel()} finite")

    # a texture that is constant up to rounding: the iteration must stop, not divide 0 by 0
    T = torch.full((6, 6, 3), 0.3) + torch.randn(6, 6, 3, generator=g) * 1e-7
    valid_r, valid_d = edges(6, 6)
    R = core.solve_poisson(T, T.clone(), torch.zeros(6, 6), valid_r, valid_d, torch.ones(6, 6), 1.0, 1.0, 600,
                           lambda s: None)
    check("poisson: a texture constant up to rounding stays finite and in place",
          torch.isfinite(R).all().item() and (R - T).abs().max().item() < 1e-5,
          f"{int(torch.isfinite(R).sum())}/{R.numel()} finite")


# ----------------------------------------------------------------------------- 3. landmark identity

LW = LH = 128
EYES = (33, 263)                            # MediaPipe outer eye corners


def face_scene():
    """A flat 'face' (20 x 20 quads in the plane z = 0.3) in front of a box, 478 landmarks on it (the eye corners at
    known places), the camera of the photo and a start camera a few degrees off."""
    n = 20
    u = np.linspace(-0.5, 0.5, n + 1)
    gx, gy = np.meshgrid(u, u)
    V = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.3)], 1)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    Fq = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    rng = np.random.default_rng(3)
    L3 = np.concatenate([rng.uniform(-0.35, 0.35, (478, 2)), np.full((478, 1), 0.3)], 1)
    L3[EYES[0], :2], L3[EYES[1], :2] = (-0.22, 0.12), (0.22, 0.12)
    X = torch.from_numpy(V).double()
    F = torch.from_numpy(Fq).int()
    cam_true = dict(yaw=0.08, pitch=-0.05, roll=0.02, dist=2.2, cx=0.01, cy=-0.02, fov=30.0)
    cam0 = dict(cam_true, yaw=cam_true["yaw"] + np.radians(3), dist=cam_true["dist"] * 1.04, cx=0.02)
    x, y, _ = core.project(torch.from_numpy(L3), cam_true, LW, LH)
    Lp = np.stack([x.numpy(), y.numpy()], 1).astype(np.float32)
    fg = (core.raster(dr, X, F, cam_true, LW, LH, LW, LH)[..., 3] > 0).numpy()
    rast0 = core.raster(dr, X, F, cam0, LW, LH, LW, LH)
    x, y, _ = core.project(torch.from_numpy(L3), cam0, LW, LH)
    Lr = np.stack([x.numpy(), y.numpy()], 1).astype(np.float32)
    true_iod = float(np.linalg.norm(Lp[EYES[0]] - Lp[EYES[1]]))
    return X, F, L3, cam0, Lp, Lr, fg, rast0, true_iod


def refit(X, F, cam0, rast0, Lr, Lp, fg):
    """The landmark refit of reproject() on one render. -> (camera, info) or the exception it raises."""
    log = []
    if hasattr(core, "refit_with_landmarks"):
        cam, med, iou, info = core.refit_with_landmarks(dr, X, F, dict(cam0), rast0, Lr, Lp, fg, LW, LH, log.append)
        return cam, info
    # the starting code, inline in reproject(): the points without a hit are dropped, then landmark_refit
    P3, okp = core.unproject(X, F, rast0, Lr)
    used = core.iod(Lp[okp])
    cam, med, iou = core.landmark_refit(dr, X, F, dict(cam0), P3[torch.from_numpy(okp)], Lp[okp], fg, LW, LH,
                                        log.append)
    return cam, {"refit": "done", "hits": int(okp.sum()), "iod_px": used}


def lm_error(cam, L3, Lp, true_iod):
    """Median distance, in true inter-ocular units, between the photo's landmarks and the 3-D ones seen by `cam`."""
    x, y, _ = core.project(torch.from_numpy(L3), cam, LW, LH)
    return float(np.median(np.hypot(x.numpy() - Lp[:, 0], y.numpy() - Lp[:, 1]))) / true_iod


def part_landmarks():
    X, F, L3, cam0, Lp, Lr, fg, rast0, true_iod = face_scene()
    off = np.float32([1.0, 1.0])                # a render pixel the mesh does not cover: no hit
    assert not (rast0[1, 1, 3] > 0)

    cases = []
    # 263 hits: the points 263..477 of the render miss the mesh (the eye corner 263 among them)
    Lr_a = Lr.copy()
    Lr_a[263:] = off
    cases.append(("263 hits, render eye 263 missed", Lr_a, Lp))
    # 400 hits, the first ten missed: positions 33 and 263 of the shortened list are the ids 43 and 273
    Lr_b = Lr.copy()
    Lr_b[:10] = off
    Lr_b[400 + 10:] = off
    cases.append(("400 hits, ids 0-9 missed", Lr_b, Lp))
    for label, Lr_, Lp_ in cases:
        try:
            cam, info = refit(X, F, cam0, rast0, Lr_, Lp_, fg)
        except Exception as e:  # noqa: BLE001
            check(f"landmarks ({label}): refit on the photo's eye corners", False, f"{type(e).__name__}: {e}")
            continue
        used = info.get("iod_px")
        ok = (info.get("refit") == "done" and used is not None and abs(used - true_iod) < 1e-3
              and lm_error(cam, L3, Lp, true_iod) < 0.02)
        check(f"landmarks ({label}): refit on the photo's eye corners", ok,
              f"hits {info.get('hits')}, inter-ocular {used if used is None else round(used, 3)} px "
              f"(true {true_iod:.3f}), landmark error {lm_error(cam, L3, Lp, true_iod):.4f} IOD (start "
              f"{lm_error(cam0, L3, Lp, true_iod):.4f})")

    # an eye corner missing from the photo's landmarks (non-finite), and too few hits: refit skipped and declared
    Lp_c = Lp.copy()
    Lp_c[EYES[1]] = np.nan
    Lr_d = Lr.copy()
    Lr_d[5:] = off
    for label, Lr_, Lp_ in (("photo eye 263 missing", Lr, Lp_c), ("5 hits", Lr_d, Lp)):
        try:
            cam, info = refit(X, F, cam0, rast0, Lr_, Lp_, fg)
        except Exception as e:  # noqa: BLE001
            check(f"landmarks ({label}): refit skipped and declared, camera kept", False, f"{type(e).__name__}: {e}")
            continue
        ok = info.get("refit") == "skipped" and bool(info.get("reason")) and cam == cam0
        check(f"landmarks ({label}): refit skipped and declared, camera kept", ok, f"info {info}")


PARTS = {"perspective": part_perspective, "poisson": part_poisson, "landmarks": part_landmarks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", choices=sorted(PARTS), default=list(PARTS))
    args = ap.parse_args()
    torch.manual_seed(0)
    for name in args.part:
        print(f"== {name}")
        PARTS[name]()
    print("FAIL" if FAILED else "PASS", f"({len(FAILED)} failed)" if FAILED else "")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
