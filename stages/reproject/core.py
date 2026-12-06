"""Photo reprojection onto the base-color atlas of a textured GLB (opt-in, after the texture stage).

Works on any GLB the texture stage exports, plus the input photo and its foreground mask. Only permissive parts:
PyTorch, OpenCV (Farneback flow, distance transform, blur), trimesh, Pillow, NumPy and the fork's pure-PyTorch
rasterizer (shims/nvdiffrast). Face landmarks (optional) come from MediaPipe Face Landmarker (Apache-2.0 code and
model), run in its own environment as a subprocess (landmarks_worker.py).

1. Camera: perspective camera (yaw, pitch, roll, distance, principal point, fov 15/30/45). A grid of views on the
   silhouette alone, then a local search maximizing silhouette IoU + w_ncc x NCC between the band-passed photo and
   the base color rendered from the camera, with a roll penalty and a preference for the mesh's front.
2. Landmarks (option): 478 face points on the photo and on a render of the base color; the render's points are
   lifted onto the mesh and the camera (fov included) is refit on the reprojection error, the silhouette IoU as a
   brake; the remaining non-rigid offset is a thin-plate spline from the render's points to the photo's, inside
   the face only (faded to zero over a 25% margin).
3. Registration: Farneback optical flow from the rendered base color to the photo, on band-passed, contrast-
   normalized images, with a forward-backward check (and the spline inside the face).
4. Back-projection to the visible texels of the atlas. Confidence = (n.v)^k x (no depth discontinuity nearby) x
   (alpha eroded at the silhouette) x (flow consistency), smoothed in image space.
5. Blend: confidence-weighted screened Poisson on the atlas (conjugate gradient on the GPU), edges only between
   texels that are neighbours on the surface too; gutters refilled by dilation. Only the base color image of the
   GLB is replaced; every other byte (geometry, tangents, metallic-roughness, normal map) stays.
6. Guard: if the camera is not trusted (IoU < min_iou or NCC < min_ncc, unless the landmarks agree within
   0.08 of the inter-ocular distance) the GLB is copied unchanged.
No delighting: the photo's lighting ends up in the albedo where the projection wins.
"""
import io
import json
import os
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

NEAR = 0.05
HERE = Path(__file__).resolve().parent


@dataclass
class Options:
    landmarks: bool = False         # MediaPipe face landmarks: camera refit + face warp
    k: float = 2.0                  # exponent of n.v
    alpha: float = 1.0              # pull to the generated texture where confidence is low
    beta: float = 1.0               # pull to the photo where confidence is high
    erode: float = 0.012            # alpha ramp width, fraction of the image's long side
    disc: float = 0.02              # depth discontinuity threshold (normalized units)
    iters: int = 600                # conjugate gradient iterations (it converges in ~25)
    w_ncc: float = 0.5              # photo-vs-texture term of the camera fit (0 = silhouette only)
    w_reg: float = 0.5              # penalty on roll^2 (rad^2)
    w_prior: float = 0.05           # penalty on yaw^2 + pitch^2 (rad^2): prefer the mesh front
    flow: bool = True               # register the photo to the rendered base color (optical flow)
    max_flow: float = 0.06          # flow clipped to this fraction of the image's long side
    conf_blur: float = 0.01         # blur of the image-space confidence, fraction of the long side
    min_iou: float = 0.88           # below this silhouette IoU the GLB is left unchanged
    min_ncc: float = 0.12           # below this photo/texture NCC the GLB is left unchanged
    lm_trust: float = 0.08          # landmark residual (fraction of the inter-ocular distance) that overrides the guard
    lm_max: float = 0.25            # above this residual the landmarks are ignored (no face warp, previous camera)
    full_frame: float = 0.97        # mask coverage above which the subject fills the frame (silhouette meaningless)


# ----------------------------------------------------------------------------- GLB image replacement

def read_glb(path):
    b = Path(path).read_bytes()
    magic, _, length = struct.unpack_from("<III", b, 0)
    assert magic == 0x46546C67, f"{path}: not a binary glTF"
    off, chunks = 12, []
    while off < length:
        cl, ct = struct.unpack_from("<II", b, off)
        chunks.append((ct, b[off + 8: off + 8 + cl]))
        off += 8 + cl
    return json.loads(chunks[0][1].decode("utf-8")), (chunks[1][1] if len(chunks) > 1 else b"")


def base_color_image_index(js):
    mat = js["materials"][0]
    tex = js["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    src = tex.get("source")
    for k in ("EXT_texture_webp", "KHR_texture_basisu"):
        if k in tex.get("extensions", {}):
            src = tex["extensions"][k]["source"]
    return src


def write_glb_with_image(js, bin_, img_index, new_bytes, out):
    js = json.loads(json.dumps(js))
    bvs = js["bufferViews"]
    target = js["images"][img_index]["bufferView"]
    newbin = bytearray()
    for i in sorted(range(len(bvs)), key=lambda i: bvs[i].get("byteOffset", 0)):
        bv = bvs[i]
        data = new_bytes if i == target else bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        while len(newbin) % 4:
            newbin += b"\0"
        bv["byteOffset"], bv["byteLength"] = len(newbin), len(data)
        newbin += data
    while len(newbin) % 4:
        newbin += b"\0"
    js["buffers"][0]["byteLength"] = len(newbin)
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(newbin)))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(struct.pack("<II", len(newbin), 0x004E4942))
        f.write(newbin)


# ----------------------------------------------------------------------------- camera

def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])   # yaw > 0 turns the object: the camera sees more of +X
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def project(X, cam, W, H):
    """X [N,3] normalized object coordinates -> pixel x, y and depth Z (> 0)."""
    R = torch.tensor(rot(cam["yaw"], cam["pitch"], cam["roll"]), dtype=X.dtype, device=X.device)
    Xc = X @ R.T
    Z = cam["dist"] - Xc[:, 2]
    f = 0.5 * H / np.tan(np.radians(cam["fov"]) / 2)
    return f * Xc[:, 0] / Z + W / 2 + cam["cx"] * W, -f * Xc[:, 1] / Z + H / 2 + cam["cy"] * H, Z


def to_clip(x, y, Z, W, H):
    zn = (1 - 2 * NEAR / Z.clamp(min=NEAR)).clamp(-1, 1)
    return torch.stack([x / W * 2 - 1, y / H * 2 - 1, zn, torch.ones_like(zn)], 1)[None]


def clip_near(X, F, Z):
    """Clip the faces at the camera's near plane Z = NEAR. Faces wholly in front are kept, faces wholly behind are
    dropped, a face crossing the plane becomes one or two triangles. Returns the points of the new triangles as
    barycentrics of their original face, B [T, 3, 3] (triangle, corner, original vertex slot), and the original face
    of each, or None when no face reaches behind the plane."""
    Fl = F.long()
    front = Z[Fl] >= NEAR                                   # [F, 3]
    n_in = front.sum(1)
    if bool((n_in == 3).all()):
        return None
    dev = X.device
    eye = torch.eye(3, dtype=X.dtype, device=dev)
    whole = torch.nonzero(n_in == 3).squeeze(1)
    Bs, fids = [eye.expand(len(whole), 3, 3)], [whole]
    for k_in in (1, 2):
        ids = torch.nonzero(n_in == k_in).squeeze(1)
        if not len(ids):
            continue
        # rotate the corners (winding kept) so that the vertex alone on its side comes first
        odd = front[ids] if k_in == 1 else ~front[ids]
        k = odd.float().argmax(1)
        slot = (k[:, None] + torch.arange(3, device=dev)) % 3   # [n, 3] original slots in the rotated order
        Zs = Z[Fl[ids]].gather(1, slot)
        e = eye[slot]                                           # [n, 3 corners, 3 slots]

        def cut(i, j):   # the point at Z = NEAR on the edge from corner i to corner j
            t = ((Zs[:, i] - NEAR) / (Zs[:, i] - Zs[:, j]))[:, None]
            return e[:, i] * (1 - t) + e[:, j] * t
        if k_in == 1:    # corner 0 in front: one triangle
            Bs.append(torch.stack([e[:, 0], cut(0, 1), cut(0, 2)], 1))
            fids.append(ids)
        else:            # corner 0 behind: the quad 1, 2, (2-0), (1-0) as two triangles
            c20, c10 = cut(2, 0), cut(1, 0)
            Bs += [torch.stack([e[:, 1], e[:, 2], c20], 1), torch.stack([e[:, 1], c20, c10], 1)]
            fids += [ids, ids]
    return torch.cat(Bs), torch.cat(fids)


def raster(dr, X, F, cam, W, H, rw, rh):
    """Rasterize at (rh, rw) a camera defined for an image of size (W, H). Same layout as nvdiffrast's output,
    (u, v, z_ndc, face id + 1), with the faces clipped at the near plane and (u, v) the perspective-correct
    barycentrics of the original face F, so that u * X0 + v * X1 + (1 - u - v) * X2 is the 3-D point seen by the
    pixel center. The rasterizer is given pre-divided positions (w = 1), so its own barycentrics are affine in
    screen space with every backend (the fork's shim or nvdiffrast), and corrected here."""
    x, y, Z = project(X, cam, W, H)
    clipped = clip_near(X, F, Z)
    if clipped is None:
        Fr, fmap, B = F, None, None
    else:
        B, fmap = clipped
        Xn = (B @ X[F.long()[fmap]]).reshape(-1, 3)             # [T * 3, 3] corners of the clipped triangles
        x, y, Z = project(Xn, cam, W, H)
        Z = Z.clamp(min=NEAR)                                   # the cut points sit on the plane up to rounding
        Fr = torch.arange(len(Xn), dtype=torch.int32, device=X.device).view(-1, 3)
    rast, _ = dr.rasterize(None, to_clip(x, y, Z, W, H).contiguous(), Fr.int().contiguous(), (rh, rw))
    rast = rast[0]
    hit = rast[..., 3] > 0
    if not bool(hit.any()):
        return rast
    r = rast[hit]
    fid = r[:, 3].long() - 1
    Zc = Z[Fr.long()[fid]].to(r.dtype)                         # [n, 3] depth of the corners
    s = torch.stack([r[:, 0], r[:, 1], 1 - r[:, 0] - r[:, 1]], 1)
    lam = s / Zc
    lam = lam / lam.sum(1, keepdim=True)                        # perspective-correct barycentrics of the triangle
    if B is not None:
        lam = (lam[:, :, None] * B[fid].to(r.dtype)).sum(1)    # -> barycentrics of the original face
        fid = fmap[fid]
    out = rast.clone()
    out[hit] = torch.stack([lam[:, 0], lam[:, 1], r[:, 2], (fid + 1).to(r.dtype)], 1)
    return out


def bandpass(g, sigma):
    k = int(sigma * 3) * 2 + 1
    x = torch.arange(k, device=g.device, dtype=g.dtype) - k // 2
    w = torch.exp(-x ** 2 / (2 * sigma ** 2))
    w = w / w.sum()
    b = Fn.conv2d(g[None, None], w.view(1, 1, 1, k), padding=(0, k // 2))
    b = Fn.conv2d(b, w.view(1, 1, k, 1), padding=(k // 2, 0))[0, 0]
    return g - b


def fit_camera(dr, X, F, mask, log, img, UVt, tex, o):
    """mask: [H,W] bool (photo resolution). Silhouette IoU, then IoU + w_ncc x NCC (band-passed photo vs base color
    rendered from the camera) - w_reg x roll^2 - w_prior x (yaw^2 + pitch^2)."""
    dev = X.device
    H, W = mask.shape
    s = 384 / max(W, H)
    rw, rh = max(8, int(round(W * s))), max(8, int(round(H * s)))
    tgt = torch.from_numpy(cv2.resize(mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_AREA) > 0).to(dev)
    ys, xs = np.nonzero(mask)
    mb = (xs.min(), ys.min(), xs.max(), ys.max())
    use_photo = o.w_ncc > 0
    if use_photo:
        gi = torch.from_numpy(cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (rw, rh),
                                         interpolation=cv2.INTER_AREA)).to(dev).float() / 255
        bi = [bandpass(gi, 2.5), bandpass(gi, 6.0)]
        tg = tex.mean(-1)[None, None]

    def score(cam, photo):
        rast = raster(dr, X, F, cam, W, H, rw, rh)
        sil = rast[..., 3] > 0
        iou = ((sil & tgt).sum() / (sil | tgt).sum().clamp(min=1)).item()
        yw = (cam["yaw"] + np.pi) % (2 * np.pi) - np.pi
        val = iou - o.w_reg * cam["roll"] ** 2 - o.w_prior * (yw ** 2 + cam["pitch"] ** 2)
        if not photo:
            return val, iou, 0.0
        uv = dr.interpolate(UVt[None], rast[None], F)[0][0]
        grid = torch.stack([uv[..., 0] * 2 - 1, 1 - 2 * uv[..., 1]], -1)[None]
        gr = Fn.grid_sample(tg, grid, mode="bilinear", align_corners=False)[0, 0]
        filled = torch.where(sil, gr, gi)
        m = sil & tgt
        m = Fn.max_pool2d((~m).float()[None, None], 9, 1, 4)[0, 0] == 0   # no silhouette edges in the NCC
        if m.sum() < 50:
            return val, iou, 0.0
        ncc = 0.0
        for bi_, sg in zip(bi, (2.5, 6.0)):
            br = bandpass(filled, sg)
            a_, b_ = bi_[m] - bi_[m].mean(), br[m] - br[m].mean()
            ncc += 0.5 * ((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-8)).item()
        return val + o.w_ncc * ncc, iou, ncc

    def search(cam, photo, evals_max=300):
        cur, iou, ncc = score(cam, photo)
        steps = dict(yaw=np.radians(8), pitch=np.radians(6), roll=np.radians(3), dist=0.06, cx=0.02, cy=0.02)
        evals = 0
        while steps["yaw"] > np.radians(0.25) and evals < evals_max:
            improved = False
            for k in list(steps):
                for sgn in (1, -1):
                    c2 = dict(cam)
                    c2[k] = cam[k] * (1 + sgn * steps[k]) if k == "dist" else cam[k] + sgn * steps[k]
                    v, i2, n2 = score(c2, photo)
                    evals += 1
                    if v > cur + 1e-5:
                        cam, cur, iou, ncc, improved = c2, v, i2, n2, True
                        break
            if not improved:
                for k in steps:
                    steps[k] *= 0.5
        return cam, cur, iou, ncc, evals

    def bbox_init(cam):
        for _ in range(4):   # match the bounding-box height and center
            x, y, Z = project(X, cam, W, H)
            cam["dist"] = max(0.3, cam["dist"] * (y.max() - y.min()).item() / (mb[3] - mb[1] + 1))
            x, y, Z = project(X, cam, W, H)
            cam["cx"] += ((mb[0] + mb[2]) / 2 - (x.max() + x.min()).item() / 2) / W
            cam["cy"] += ((mb[1] + mb[3]) / 2 - (y.max() + y.min()).item() / 2) / H
        return cam

    def start(yd, pd, fov):
        return bbox_init(dict(yaw=np.radians(yd), pitch=np.radians(pd), roll=0.0, dist=2.5, cx=0.0, cy=0.0, fov=fov))

    if mask.mean() > o.full_frame:
        # the subject fills the frame (e.g. a face close-up): every camera that covers the image has IoU 1, and the
        # search only zooms in. Front view framed on the image; the face landmarks (if any) place the camera.
        cam = start(0, 0, 30.0)
        _, iou, ncc = score(cam, use_photo)
        log(f"mask covers {mask.mean():.3f} of the frame: silhouette search skipped, front view")
        return cam, iou, ncc

    # global view search: the photo's view is not always the mesh's +Z
    grid_scores = sorted(((score(start(yd, pd, 30.0), False)[1] - 0.02 * (yd != 0 or pd != 0), yd, pd)
                          for yd in range(-180, 180, 30) for pd in (-20, 0, 20, 40)), reverse=True)
    starts = [(0, 0)]
    for v, yd, pd in grid_scores:
        if all(min(abs(yd - y0), 360 - abs(yd - y0)) > 45 or abs(pd - p0) > 20 for y0, p0 in starts):
            starts.append((yd, pd))
        if len(starts) >= 3:
            break
    log(f"view grid: best {[(round(v, 3), yd, pd) for v, yd, pd in grid_scores[:4]]}, starts {starts}")
    sil_fits = []
    for yd, pd in starts:
        for fov in (15.0, 30.0, 45.0):
            cam, cur, iou, ncc, ev = search(start(yd, pd, fov), False)
            sil_fits.append((cur, cam, iou, ncc))
    sil_fits.sort(key=lambda t: -t[0])
    cands = sil_fits
    if use_photo:
        cands = []
        for cur, cam, iou, ncc in sil_fits[:4]:
            c2, cur2, iou2, ncc2, ev2 = search(dict(cam), True)
            cands.append((cur2, c2, iou2, ncc2))
    best = max(cands, key=lambda t: t[0])
    return best[1], best[2], best[3]


# ----------------------------------------------------------------------------- landmarks

def landmarks_python():
    """The interpreter of the landmark environment (tools/setup_landmarks.sh), or None."""
    env = os.environ.get("TRELLIS_LANDMARKS_PYTHON")
    if env:
        return env if Path(env).exists() else None
    root = HERE.parents[1]
    for cand in (root / ".venv-landmarks" / "bin" / "python", root / ".venv-landmarks" / "Scripts" / "python.exe"):
        if cand.exists():
            return str(cand)
    return None


def landmarks_model():
    env = os.environ.get("TRELLIS_LANDMARKS_MODEL")
    p = Path(env) if env else HERE.parents[1] / "models" / "face_landmarker.task"
    return p if p.exists() else None


def detect_landmarks(paths, tmpdir):
    py, model = landmarks_python(), landmarks_model()
    out = Path(tmpdir) / "landmarks_out.json"
    subprocess.run([py, "-I", str(HERE / "landmarks_worker.py"), str(model), str(out)] + [str(p) for p in paths],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    d = json.loads(out.read_text())
    return [None if d[str(p)] is None else np.array(d[str(p)], dtype=np.float32) for p in paths]


def render_base(dr, X, F, UVt, T_full, cam, W, H):
    rast = raster(dr, X, F, cam, W, H, W, H)
    uvi = dr.interpolate(UVt[None], rast[None], F)[0][0]
    g2 = torch.stack([uvi[..., 0] * 2 - 1, 1 - 2 * uvi[..., 1]], -1)[None]
    r = Fn.grid_sample(T_full.permute(2, 0, 1)[None], g2, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    r = torch.where((rast[..., 3] > 0)[..., None], r, torch.full_like(r, 0.94))
    return (r.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), rast


def unproject(X, F, rast, pts):
    """2-D pixel points -> 3-D points on the mesh (triangle id + barycentrics of the rasterizer)."""
    H, W = rast.shape[:2]
    xi = np.clip(np.round(pts[:, 0] - 0.5).astype(int), 0, W - 1)
    yi = np.clip(np.round(pts[:, 1] - 0.5).astype(int), 0, H - 1)
    r = rast[torch.from_numpy(yi).to(X.device), torch.from_numpy(xi).to(X.device)]
    ok = r[:, 3] > 0
    t = F.long()[(r[:, 3].long() - 1).clamp(min=0)]
    u, v = r[:, 0:1], r[:, 1:2]
    return u * X[t[:, 0]] + v * X[t[:, 1]] + (1 - u - v) * X[t[:, 2]], ok.cpu().numpy()


EYES = (33, 263)        # MediaPipe outer eye corners: their distance is the landmark unit
MIN_LANDMARK_HITS = 16  # fewer render landmarks on the mesh than this: no camera refit


def iod(L):
    """Inter-ocular distance of a landmark array indexed by MediaPipe id, or None when an eye corner is missing (array
    too short, non-finite point) or the two coincide."""
    if L is None or len(L) <= max(EYES):
        return None
    a, b = np.asarray(L[EYES[0]], np.float64), np.asarray(L[EYES[1]], np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    d = float(np.linalg.norm(a - b))
    return d if d > 1e-6 else None


def refit_with_landmarks(dr, X, F, cam, rast, Lr, Lp, fg, W, H, log):
    """Lr: landmarks found on the render made with `cam` (rast its raster), Lp: on the photo, both indexed by
    MediaPipe id. The render's points that hit the mesh are lifted to 3-D and the camera is refit on them, paired
    with the photo's points of the same ids, the error measured in the photo's inter-ocular distance.
    -> (camera, median error, IoU, info); info["refit"] is "done", or "skipped" with the reason (the camera then
    unchanged, median error and IoU None)."""
    n = min(len(Lr), len(Lp))
    ids = np.arange(n)
    D = iod(Lp)
    reason = None
    if D is None:
        reason = f"an eye corner ({EYES[0]} or {EYES[1]}) is missing from the photo's landmarks"
    else:
        finite = np.isfinite(Lr[:n]).all(1) & np.isfinite(Lp[:n]).all(1)
        P3, ok = unproject(X, F, rast, np.where(finite[:, None], Lr[:n], -1.0))
        ok = ok & finite
        ids = ids[ok]
        if len(ids) < MIN_LANDMARK_HITS:
            reason = f"{len(ids)} render landmarks on the mesh (< {MIN_LANDMARK_HITS})"
    info = dict(hits=int(len(ids)), iod_px=D)
    if reason is not None:
        log(f"landmarks: camera refit skipped: {reason}")
        return cam, None, None, dict(info, refit="skipped", reason=reason)
    sel = torch.from_numpy(ids).to(X.device)
    cam, med, iou = landmark_refit(dr, X, F, cam, P3[sel], Lp[ids], D, fg, W, H, log)
    return cam, med, iou, dict(info, refit="done")


def landmark_refit(dr, X, F, cam, P3, Lp, D, fg, W, H, log):
    """Camera search (fov included) on the landmark reprojection error, kept honest by the silhouette IoU.
    P3 [n,3] and Lp [n,2] are the same landmarks (3-D on the mesh, 2-D on the photo); D the photo's inter-ocular
    distance (pixels), the unit of the error."""
    dev = X.device
    s = 256 / max(W, H)
    rw, rh = max(8, int(round(W * s))), max(8, int(round(H * s)))
    tgt = torch.from_numpy(cv2.resize(fg.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_AREA) > 0).to(dev)
    Lpt = torch.from_numpy(Lp).to(dev)

    def score(c):
        x, y, Z = project(P3, c, W, H)
        e = torch.sqrt((x - Lpt[:, 0]) ** 2 + (y - Lpt[:, 1]) ** 2) / D
        sil = raster(dr, X, F, c, W, H, rw, rh)[..., 3] > 0
        iou = ((sil & tgt).sum() / (sil | tgt).sum().clamp(min=1)).item()
        return -e.clamp(max=0.5).mean().item() + 0.3 * iou, e.median().item(), iou

    def search(cam, fn, steps, max_evals):
        cur, med, iou = fn(cam)
        ev = 0
        while steps["yaw"] > np.radians(0.1) and ev < max_evals:
            improved = False
            for k in list(steps):
                for sg in (1, -1):
                    c2 = dict(cam)
                    c2[k] = cam[k] * (1 + sg * steps[k]) if k == "dist" else cam[k] + sg * steps[k]
                    if k == "fov" and not (8 <= c2[k] <= 60):
                        continue
                    v, m2, i2 = fn(c2)
                    ev += 1
                    if v > cur + 1e-6:
                        cam, cur, med, iou, improved = c2, v, m2, i2, True
                        break
            if not improved:
                for k in steps:
                    steps[k] *= 0.5
        return cam, med, iou, ev

    _, med, iou = score(cam)
    log(f"landmarks: before refit median error {med:.3f} IOD, IoU {iou:.3f}")
    if med > 0.4:
        # far from the photo (wrong silhouette camera, frame-filling subject): every error is past the clamp of the
        # fine fit, so first a coarse fit on the landmarks alone with a loose clamp and larger steps
        def coarse(c):
            x, y, Z = project(P3, c, W, H)
            e = torch.sqrt((x - Lpt[:, 0]) ** 2 + (y - Lpt[:, 1]) ** 2) / D
            return -e.clamp(max=5.0).mean().item(), e.median().item(), 0.0
        cam, med, _, ev = search(cam, coarse, dict(yaw=np.radians(15), pitch=np.radians(15), roll=np.radians(5),
                                                   dist=0.2, cx=0.05, cy=0.05, fov=8.0), 600)
        log(f"landmarks: coarse fit median error {med:.3f} IOD ({ev} evals)")
    cam, med, iou, ev = search(cam, score, dict(yaw=np.radians(4), pitch=np.radians(4), roll=np.radians(2), dist=0.04,
                                                cx=0.01, cy=0.01, fov=4.0), 600)
    log(f"landmarks: after refit median error {med:.3f} IOD, IoU {iou:.3f} ({ev} evals), fov {cam['fov']:.1f}")
    return cam, med, iou


def tps_field(src, dst, W, H, dev, reg=1e-3, scale=0.25):
    """Thin-plate spline src -> dst (pixels), evaluated as a displacement field [H,W,2]."""
    c = src.mean(0)
    sc = np.abs(src - c).max() + 1e-6
    S, Dd = (src - c) / sc, (dst - c) / sc
    n = len(S)
    r2 = ((S[:, None] - S[None]) ** 2).sum(-1)
    K = np.where(r2 > 0, r2 * np.log(r2 + 1e-12), 0) + reg * n * np.eye(n)
    P = np.hstack([np.ones((n, 1)), S])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n], A[:n, n:], A[n:, :n] = K, P, P.T
    b = np.zeros((n + 3, 2))
    b[:n] = Dd
    sol = np.linalg.solve(A, b)
    w, aff = torch.from_numpy(sol[:n]).float().to(dev), torch.from_numpy(sol[n:]).float().to(dev)
    hw, hh = max(8, int(W * scale)), max(8, int(H * scale))
    gx, gy = torch.meshgrid(torch.linspace(0, W, hw, device=dev), torch.linspace(0, H, hh, device=dev), indexing="xy")
    ct = torch.from_numpy(c).float().to(dev)
    G = (torch.stack([gx, gy], -1).reshape(-1, 2) - ct) / sc
    St = torch.from_numpy(S).float().to(dev)
    out = torch.empty(G.shape[0], 2, device=dev)
    for i in range(0, G.shape[0], 65536):
        g = G[i:i + 65536]
        r2g = ((g[:, None] - St[None]) ** 2).sum(-1)
        U = torch.where(r2g > 0, r2g * torch.log(r2g + 1e-12), torch.zeros_like(r2g))
        out[i:i + 65536] = U @ w + aff[0] + g @ aff[1:]
    disp = (out * sc - G * sc).reshape(hh, hw, 2)
    disp = Fn.interpolate(disp.permute(2, 0, 1)[None], size=(H, W), mode="bilinear", align_corners=True)[0]
    return disp.permute(1, 2, 0).cpu().numpy()


def face_weight(L, W, H, margin_frac=0.25):
    hull = cv2.convexHull(L.astype(np.float32)).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    size = max(np.ptp(L[:, 0]), np.ptp(L[:, 1]))
    d = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(1 - d / (margin_frac * size + 1), 0, 1).astype(np.float32)


def texel_visibility(Pt, covered, cam, Zbuf, W, H):
    """Texel 3-D points Pt [TH,TW,3] -> photo pixel x, y, depth and the texels the photo sees: covered, in front of
    the near plane (a point behind the camera projects mirrored into the image), inside the image and not behind the
    depth buffer Zbuf [H,W]."""
    TH, TW = Pt.shape[:2]
    xs, ys, Zt = project(Pt.reshape(-1, 3), cam, W, H)
    xs, ys, Zt = xs.view(TH, TW), ys.view(TH, TW), Zt.view(TH, TW)
    inimg = (Zt >= NEAR) & (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1) & covered
    xi = torch.where(inimg, xs, torch.zeros_like(xs)).round().long().clamp(0, W - 1)
    yi = torch.where(inimg, ys, torch.zeros_like(ys)).round().long().clamp(0, H - 1)
    return xs, ys, Zt, inimg & (Zt - Zbuf[yi, xi] < 0.01)


# ----------------------------------------------------------------------------- blend

def solve_poisson(T, P, c, valid_r, valid_d, covered, alpha, beta, iters, log):
    """E = sum a_i |R_i - T_i|^2 + b_i |R_i - P_i|^2 + sum_edges |(R_i - R_j) - g_ij|^2, a = alpha (1-c)^2 + eps,
    b = beta c, g = c_ij grad(P) + (1 - c_ij) grad(T); T, P [H,W,3], c [H,W], valid_r/valid_d edge masks.
    Preconditioned conjugate gradient from the confidence blend, stopped at 1e-4 of the initial residual. It returns
    the blend when that residual is already at rounding level, and stops early if the curvature or the preconditioned
    residual reaches zero (no 0/0). The result is always finite: P only counts where c > 0 (texels the photo does not
    see may project to inf/NaN), and a non-finite iterate falls back to the blend."""
    P = torch.where((c > 0)[..., None] & torch.isfinite(P), P, T)   # same system: P enters only with weight c
    a = (alpha * (1 - c) ** 2 + 1e-3) * covered + (~covered.bool()).float() * 1e3
    b = beta * c
    cr, cd = torch.minimum(c, torch.roll(c, -1, 1)), torch.minimum(c, torch.roll(c, -1, 0))
    g_r = (cr[..., None] * (P - torch.roll(P, -1, 1)) + (1 - cr[..., None]) * (T - torch.roll(T, -1, 1))) * valid_r[..., None]
    g_d = (cd[..., None] * (P - torch.roll(P, -1, 0)) + (1 - cd[..., None]) * (T - torch.roll(T, -1, 0))) * valid_d[..., None]
    rhs = a[..., None] * T + b[..., None] * P + g_r - torch.roll(g_r, 1, 1) + g_d - torch.roll(g_d, 1, 0)
    diag = (a + b + valid_r + torch.roll(valid_r, 1, 1) + valid_d + torch.roll(valid_d, 1, 0))[..., None]

    def A(x):
        Lx = (valid_r[..., None] * (x - torch.roll(x, -1, 1)) + torch.roll(valid_r, 1, 1)[..., None] * (x - torch.roll(x, 1, 1))
              + valid_d[..., None] * (x - torch.roll(x, -1, 0)) + torch.roll(valid_d, 1, 0)[..., None] * (x - torch.roll(x, 1, 0)))
        return (a + b)[..., None] * x + Lx

    x0 = c[..., None] * P + (1 - c[..., None]) * T
    x = x0.clone()
    r = rhs - A(x)
    r0 = r.norm()
    # an initial residual at rounding level (float32 on |rhs|): the blend already solves the system, and the first
    # step would divide 0 by 0
    if not bool(r0 > 1e-7 * rhs.norm()):
        log(f"CG 0 iterations: the blend already solves the system (residual {r0.item():.2e})")
        return x
    tol = 1e-4 * r0
    z = r / diag
    p = z.clone()
    rz = (r * z).sum()
    it, rn = 0, r0
    for it in range(iters):
        Ap = A(p)
        pAp = (p * Ap).sum()
        if not bool(pAp > 0):                       # A is positive definite: only p = 0 (or rounding) gets here
            break
        al = rz / pAp
        x += al * p
        r -= al * Ap
        rn = r.norm()
        if rn < tol:
            break
        z = r / diag
        rz2 = (r * z).sum()
        if not bool(rz2 > 0):
            break
        p = z + (rz2 / rz) * p
        rz = rz2
    if not bool(torch.isfinite(x).all()):
        log(f"CG diverged after {it + 1} iterations: confidence blend kept")
        return x0
    log(f"CG {it + 1} iterations, residual {(rn / r0).item():.2e}")
    return x


def dilate_into(img, covered, n):
    """Fill texels outside `covered` up to n texels away (mean of the filled neighbours)."""
    cov = covered.float()[None, None]
    x = (img * covered[..., None]).permute(2, 0, 1)[None]
    k = torch.ones(1, 1, 3, 3, device=img.device)
    out, filled = img.clone(), covered.clone()
    for _ in range(n):
        s = Fn.conv2d(x, k.repeat(x.shape[1], 1, 1, 1), padding=1, groups=x.shape[1])
        w = Fn.conv2d(cov, k, padding=1)
        new = (w[0, 0] > 0) & ~filled
        val = (s / w.clamp(min=1))[0].permute(1, 2, 0)
        out[new] = val[new]
        filled = filled | new
        x = (out * filled[..., None]).permute(2, 0, 1)[None]
        cov = filled.float()[None, None]
    return out, filled


# ----------------------------------------------------------------------------- entry point

def reproject(glb_in, photo, fg, glb_out, o: Options, workdir, log=print):
    """photo: [H,W,3] uint8 RGB; fg: [H,W] bool foreground. Writes glb_out; returns a report dict."""
    import trimesh
    from PIL import Image
    import nvdiffrast.torch as dr   # shims/nvdiffrast: pure PyTorch, MIT (not NVIDIA's nvdiffrast)
    dev = torch.device("cuda")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    report = {"applied": False, "reason": "", "landmarks": {}}

    scene = trimesh.load(str(glb_in))
    (g,) = scene.geometry.values()
    Vn, Fa = g.vertices.astype(np.float32), g.faces.astype(np.int32)
    UV, Nv = g.visual.uv.astype(np.float32), g.vertex_normals.astype(np.float32)
    js, bin_ = read_glb(glb_in)
    img_idx = base_color_image_index(js)
    bv = js["bufferViews"][js["images"][img_idx]["bufferView"]]
    tex_img = Image.open(io.BytesIO(bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]))
    mime = js["images"][img_idx].get("mimeType", "image/png")
    tex_rgba = np.array(tex_img.convert("RGBA"))
    TH, TW = tex_rgba.shape[:2]
    lo, hi = Vn.min(0), Vn.max(0)
    X = torch.from_numpy((Vn - (lo + hi) / 2) / (hi - lo).max()).to(dev)
    F = torch.from_numpy(Fa).to(dev)
    N = torch.from_numpy(Nv).to(dev)
    UVt = torch.from_numpy(UV).to(dev)
    img = np.ascontiguousarray(photo)
    H, W = img.shape[:2]
    log(f"mesh {len(Vn)} v / {len(Fa)} f, base color {TW}x{TH} {mime}; photo {W}x{H}, mask coverage {fg.mean():.3f}")
    if fg.sum() < 64:
        shutil.copyfile(glb_in, glb_out)
        return {**report, "reason": "empty foreground mask"}

    # 1. camera
    t = time.time()
    T_full = torch.from_numpy(tex_rgba[..., :3]).to(dev).float() / 255
    T_small = Fn.interpolate(T_full.permute(2, 0, 1)[None], size=(512, 512), mode="area")[0].permute(1, 2, 0)
    cam, iou, ncc = fit_camera(dr, X, F, fg, log, img, UVt, T_small, o)
    log(f"camera: IoU {iou:.4f} NCC {ncc:.3f} fov {cam['fov']} yaw {np.degrees(cam['yaw']):.1f} "
        f"pitch {np.degrees(cam['pitch']):.1f} roll {np.degrees(cam['roll']):.1f} ({time.time() - t:.1f} s)")

    # 2. landmarks
    lm_disp = lm_w = None
    cam0, iou0 = dict(cam), iou
    full = fg.mean() > o.full_frame
    if o.landmarks:
        if landmarks_python() is None or landmarks_model() is None:
            raise RuntimeError("face landmarks requested but not installed (run tools/setup_landmarks.sh)")
        photo_png = workdir / "photo.png"
        Image.fromarray(img).save(photo_png)
        (Lp,) = detect_landmarks([photo_png], workdir)
        if Lp is None:
            log("landmarks: no face in the photo, landmark stage skipped")
            report["landmarks"]["photo"] = "no face"
        else:
            Lr = None
            for it in range(2):
                rimg, rast_l = render_base(dr, X, F, UVt, T_full, cam, W, H)
                Image.fromarray(rimg).save(workdir / f"lm_render{it}.png")
                (Lr,) = detect_landmarks([workdir / f"lm_render{it}.png"], workdir)
                if Lr is None:
                    log(f"landmarks: no face in the render (pass {it})")
                    report["landmarks"]["render"] = "no face"
                    break
                cam, med, iou_l, info = refit_with_landmarks(dr, X, F, cam, rast_l, Lr, Lp, fg, W, H, log)
                report["landmarks"][f"refit_pass{it}"] = info
                if info["refit"] != "done":
                    break                           # camera unchanged; the residual below still decides the warp
                iou = iou_l
            D = iod(Lp)
            if Lr is not None and D is None:
                log("landmarks: an eye corner is missing from the photo's landmarks: no residual, no face warp")
                report["landmarks"]["ignored"] = True
            elif Lr is not None:
                rimg, _ = render_base(dr, X, F, UVt, T_full, cam, W, H)
                Image.fromarray(rimg).save(workdir / "lm_render_final.png")
                (Lr,) = detect_landmarks([workdir / "lm_render_final.png"], workdir)
                if Lr is not None:
                    n = min(len(Lr), len(Lp))          # the same ids on both sides, finite points only
                    keep = np.isfinite(Lr[:n]).all(1) & np.isfinite(Lp[:n]).all(1)
                    Lr_k, Lp_k = Lr[:n][keep], Lp[:n][keep]
                    res = np.linalg.norm(Lr_k - Lp_k, axis=1) / D
                if Lr is not None and len(res) >= MIN_LANDMARK_HITS:
                    report["landmarks"].update(residual_median_iod=float(np.median(res)),
                                               residual_p90_iod=float(np.percentile(res, 90)))
                    (workdir / "landmarks.json").write_text(json.dumps(dict(photo=Lp.tolist(), render=Lr.tolist())))
                    if np.median(res) <= o.lm_max:
                        log(f"landmarks: residual after the camera, median {np.median(res):.3f} IOD -> thin-plate warp")
                        lm_disp, lm_w = tps_field(Lr_k, Lp_k, W, H, dev), face_weight(Lr_k, W, H)
                    else:
                        log(f"landmarks: residual {np.median(res):.3f} IOD > {o.lm_max}: landmarks ignored")
                        report["landmarks"]["ignored"] = True
                else:
                    why = "no face in the final render" if Lr is None else f"{len(res)} finite landmark pairs"
                    log(f"landmarks: {why}: no residual, no face warp")
                    report["landmarks"].update(ignored=True, final=why)
            if lm_disp is None:
                cam, iou = cam0, iou0               # back to the silhouette camera

    agree = lm_disp is not None and report["landmarks"].get("residual_median_iod", 1) < o.lm_trust
    skipped = iou < o.min_iou or (o.w_ncc > 0 and ncc < o.min_ncc)
    if full and not agree:
        skipped = True                              # IoU says nothing when the subject fills the frame
    if skipped and agree:
        log(f"guard overridden: the landmarks agree although IoU {iou:.3f} / NCC {ncc:.3f}")
        skipped = False
    report.update(camera={k: float(v) for k, v in cam.items()}, iou=float(iou), ncc=float(ncc))
    if skipped:
        shutil.copyfile(glb_in, glb_out)
        report["reason"] = ("the subject fills the frame and no face landmarks place the camera: GLB unchanged" if full
                            else f"camera not trusted (IoU {iou:.3f} < {o.min_iou} or NCC {ncc:.3f} < {o.min_ncc}): "
                                 "GLB unchanged")
        log(report["reason"])
        report["seconds"] = round(time.time() - t_all, 1)
        return report

    # 3-4. registration and back-projection
    clip_uv = torch.stack([UVt[:, 0] * 2 - 1, 1 - 2 * UVt[:, 1], torch.zeros_like(UVt[:, 0]), torch.ones_like(UVt[:, 0])], 1)[None]
    rast_uv, _ = dr.rasterize(None, clip_uv.contiguous(), F, (TH, TW))
    covered = rast_uv[0, ..., 3] > 0
    Pt = dr.interpolate(X[None], rast_uv, F)[0][0]
    Nt = Fn.normalize(dr.interpolate(N[None], rast_uv, F)[0][0], dim=-1)
    rast_img = raster(dr, X, F, cam, W, H, W, H)
    zbuf_ndc, hit = rast_img[..., 2], rast_img[..., 3] > 0
    Zbuf = torch.where(hit, 2 * NEAR / (1 - zbuf_ndc).clamp(min=1e-6), torch.full_like(zbuf_ndc, 1e9))
    xs, ys, Zt, vis = texel_visibility(Pt, covered, cam, Zbuf, W, H)
    R = torch.tensor(rot(cam["yaw"], cam["pitch"], cam["roll"]), dtype=X.dtype, device=dev)
    C = R.T @ torch.tensor([0, 0, cam["dist"]], dtype=X.dtype, device=dev)   # camera center, object coordinates
    ndv = (Nt * Fn.normalize(C - Pt, dim=-1)).sum(-1)
    if ndv[vis].numel() and ndv[vis].median() < 0:
        ndv = -ndv
    conf_n = ndv.clamp(min=0) ** o.k
    Zw = torch.where(hit, Zbuf, torch.full_like(Zbuf, 1e3))[None, None]
    span = Fn.max_pool2d(Zw, 5, 1, 2) + Fn.max_pool2d(-Zw, 5, 1, 2)
    ok_disc = 1 - Fn.max_pool2d((span[0, 0] > o.disc).float()[None, None], 5, 1, 2)[0, 0]
    dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
    aw = torch.from_numpy(np.clip(dist / (o.erode * max(W, H) + 2), 0, 1).astype(np.float32)).to(dev)
    gridc = torch.stack([xs / (W - 1) * 2 - 1, ys / (H - 1) * 2 - 1], -1)[None]
    grid = gridc
    im_t = torch.from_numpy(img).to(dev).float().permute(2, 0, 1)[None] / 255
    fbw_img = None
    if o.flow:
        uvi = dr.interpolate(UVt[None], rast_img[None], F)[0][0]
        g2 = torch.stack([uvi[..., 0] * 2 - 1, 1 - 2 * uvi[..., 1]], -1)[None]
        rend = Fn.grid_sample(T_full.permute(2, 0, 1)[None], g2, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        rend = torch.where(hit[..., None], rend, im_t[0].permute(1, 2, 0))
        rend_u8 = (rend.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

        def bpn(gray, sg=6.0):   # band-pass + local contrast normalization: albedo vs shaded photo
            gray = gray.astype(np.float32)
            x = gray - cv2.GaussianBlur(gray, (0, 0), sg)
            x = x / (np.sqrt(cv2.GaussianBlur(x * x, (0, 0), sg * 2)) + 2)
            return np.clip(x * 40 + 128, 0, 255).astype(np.uint8)
        sc = 320 / max(W, H)
        sz = (max(8, int(W * sc)), max(8, int(H * sc)))
        A_ = cv2.resize(bpn(cv2.cvtColor(rend_u8, cv2.COLOR_RGB2GRAY)), sz, interpolation=cv2.INTER_AREA)
        B_ = cv2.resize(bpn(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)), sz, interpolation=cv2.INTER_AREA)
        fw = cv2.calcOpticalFlowFarneback(A_, B_, None, 0.5, 4, 25, 5, 7, 1.5, 0)
        bw = cv2.calcOpticalFlowFarneback(B_, A_, None, 0.5, 4, 25, 5, 7, 1.5, 0)
        gx, gy = np.meshgrid(np.arange(sz[0], dtype=np.float32), np.arange(sz[1], dtype=np.float32))
        fb = np.linalg.norm(fw + cv2.remap(bw, gx + fw[..., 0], gy + fw[..., 1], cv2.INTER_LINEAR), axis=-1)
        fbw = np.clip(1 - (fb - 1.0) / 3.0, 0, 1).astype(np.float32)   # 1 px (at 320 px) fine, 4 px rejected
        fw, fbw = cv2.resize(fw, (W, H)) / sc, cv2.resize(fbw, (W, H))
        mag = np.linalg.norm(fw, axis=-1)
        fw = fw * np.minimum(1, o.max_flow * max(W, H) / np.maximum(mag, 1e-6))[..., None]
        if lm_disp is not None:
            fw = lm_w[..., None] * lm_disp + (1 - lm_w[..., None]) * fw
            fbw = lm_w + (1 - lm_w) * fbw
        fs = Fn.grid_sample(torch.from_numpy(fw).to(dev).permute(2, 0, 1)[None], gridc, mode="bilinear",
                            align_corners=True)[0]
        grid = torch.stack([(xs + fs[0]) / (W - 1) * 2 - 1, (ys + fs[1]) / (H - 1) * 2 - 1], -1)[None]
        fbw_img = torch.from_numpy(fbw).to(dev)
    P = Fn.grid_sample(im_t, grid, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    # image-space confidence, smoothed in the image so that it does not break into patches on the atlas
    ci = ok_disc * aw * (fbw_img if fbw_img is not None else 1.0)
    sg = o.conf_blur * max(W, H)
    k = int(sg * 3) * 2 + 1
    if k >= 3:
        ci = torch.from_numpy(cv2.GaussianBlur(ci.float().cpu().numpy(), (k, k), sg)).to(dev)
    c = (conf_n * Fn.grid_sample(ci[None, None], gridc, mode="bilinear", align_corners=True)[0, 0] * vis.float()).clamp(0, 1)
    log(f"projection: {vis.sum().item()} visible texels of {covered.sum().item()}, confidence > 0.5 on {(c > 0.5).sum().item()}")

    # 5. blend
    T = T_full
    d_r, d_d = (Pt - torch.roll(Pt, -1, 1)).norm(dim=-1), (Pt - torch.roll(Pt, -1, 0)).norm(dim=-1)
    both_r, both_d = covered & torch.roll(covered, -1, 1), covered & torch.roll(covered, -1, 0)
    med = torch.cat([d_r[both_r], d_d[both_d]]).median()
    valid_r, valid_d = (both_r & (d_r < 3 * med)).float(), (both_d & (d_d < 3 * med)).float()
    valid_r[:, -1] = 0
    valid_d[-1, :] = 0
    Rb = solve_poisson(T, P, c, valid_r, valid_d, covered.float(), o.alpha, o.beta, o.iters, log)
    Rb = torch.where(covered[..., None], Rb, T)
    bad = ~torch.isfinite(Rb).all(-1)
    if bad.any():                                   # never reached with the guards of solve_poisson; kept as a net
        log(f"blend: {int(bad.sum())} non-finite texels replaced by the generated texture")
        report["nonfinite_texels"] = int(bad.sum())
        Rb = torch.where(bad[..., None], T, Rb)
    Rb, _ = dilate_into(Rb, covered, 8)
    out_rgba = tex_rgba.copy()
    out_rgba[..., :3] = (Rb.clamp(0, 1) * 255).round().byte().cpu().numpy()
    hc = c > 0.5
    if hc.any():
        lum = lambda q: 0.2126 * q[..., 0] + 0.7152 * q[..., 1] + 0.0722 * q[..., 2]
        report["luminance_photo_vs_texture"] = [round(lum(P)[hc].mean().item(), 3), round(lum(T)[hc].mean().item(), 3)]
    buf = io.BytesIO()
    if mime == "image/webp":
        Image.fromarray(out_rgba).save(buf, "WEBP", quality=95)
    elif mime == "image/jpeg":
        Image.fromarray(out_rgba[..., :3]).save(buf, "JPEG", quality=95)
    else:
        Image.fromarray(out_rgba).save(buf, "PNG")
    write_glb_with_image(js, bin_, img_idx, buf.getvalue(), glb_out)
    Image.fromarray((c.cpu().numpy() * 255).astype(np.uint8)).save(workdir / "confidence.png")
    report.update(applied=True, reason="photo reprojected", seconds=round(time.time() - t_all, 1),
                  confident_texels=int(hc.sum().item()))
    return report
