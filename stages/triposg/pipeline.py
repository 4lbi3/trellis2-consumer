"""TripoSG image -> mesh, our own pipeline around stages/triposg/model.py.

Steps (same maths as the reference so that results can be compared; see tests/triposg/):
1. image: RGBA cut-out -> crop to the alpha box, composite on white, pad to a square with a 10% margin;
2. DINOv2-large (TripoSG's fine-tuned weights, run with transformers' Dinov2Model) on a 224 px centre crop;
3. 50 Euler steps of rectified flow from t=1000 to 20 (sigma = t/1000), classifier-free guidance 7.0 against a
   zero image embedding;
4. shape decoding: signed distances on a 256^3 grid, refined on a 512^3 grid in the band around the surface, then
   marching cubes (scikit-image, CPU). No FlashVDM and no CUDA-only kernels, so it also runs on ROCm.
Weights stay on the CPU (or on the meta device when streamed) and go to the GPU one module at a time.
"""
import contextlib
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import model as M

BOUNDS = 1.005


def prepare_image(rgba, alpha_min=13, pad_ratio=0.1):
    """RGBA (whole frame) -> RGB square on white, cropped to the foreground with a 10% margin.
    alpha_min: pixels with alpha below it are ignored for the box (soft mattes have a faint haze)."""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255
    alpha = a[..., 3]
    ys, xs = np.nonzero(alpha > alpha_min / 255)
    if len(xs) == 0:
        raise ValueError("empty foreground")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgb = a[..., :3] * alpha[..., None] + (1 - alpha[..., None])
    crop = rgb[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    if w > h:
        px = int(w * pad_ratio); py = int(px + (w - h) / 2)
    else:
        py = int(h * pad_ratio); px = int(py + (h - w) / 2)
    crop = np.pad(crop, ((py, py), (px, px), (0, 0)), constant_values=1.0)
    return Image.fromarray((crop * 255).astype(np.uint8))


def dino_pixels(img):
    """DINOv2 preprocessing of the reference: shortest side 256 (bicubic), centre crop 224, ImageNet normalisation."""
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = int(round((w - 224) / 2.0)), int(round((h - 224) / 2.0))
    img = img.crop((l, t, l + 224, t + 224))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return ((x - mean) / std)[None]


def timesteps(steps):
    """t = 1000, 980, ..., 20 for 50 steps; sigma = t / 1000 then 0. Computed in float64 and cast to float32,
    like the reference, so that the fp16 sampling matches it bit for bit."""
    sig = torch.from_numpy(np.array([1.0 - i / steps for i in range(steps)])).to(torch.float32)
    return sig * 1000.0, torch.cat([sig, torch.zeros(1)])


def read_safetensors(path, device, dtype, keep=lambda k: True):
    """Tensor by tensor with plain reads (no mmap, so the file does not count in the process RSS), cast and moved to
    `device` at once: host memory peak = one fp32 tensor. The header is checked against the file size first (only the
    header is read) and every read must return the whole tensor: a truncated or damaged file raises ValueError naming
    the file and the tensor instead of leaving zeros in the weights."""
    import os
    from .stfile import BadSafetensors, read_header
    dt = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    name = os.path.basename(str(path))
    out = {}
    with open(path, "rb") as f:
        header, base = read_header(path)
        for k, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if not keep(k):
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            buf = bytearray(b - a)
            got = f.readinto(buf) if b > a else 0
            if got != b - a:       # the file changed or shrank after the check, or the read came back short
                raise BadSafetensors(f"{name}: tensor {k!r} read {got} of {b - a} bytes (file truncated)")
            t = torch.frombuffer(buf, dtype=dt[info["dtype"]]).reshape(info["shape"]) if b > a else \
                torch.empty(info["shape"], dtype=dt[info["dtype"]])
            # cast on the CPU first: no float32 temporary on the device (less fragmentation without expandable
            # segments, e.g. on Windows); same values (IEEE round-to-nearest either way)
            out[k] = t.to(dtype).to(device)
            del buf, t
    return out


def _release():
    """Return the allocator's cached free blocks to the device. Allocation only, same output bytes. Measured on one
    face close-up in the staged app, 5.0 GiB cap: reserved peak 4.96 -> 4.76 GiB on the Radeon 780M (3.19 GiB allocated
    both times), 3.11 GiB unchanged on an RTX 3060 12 GB. Why reserved stays above allocated is not identified."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TripoSG:
    """Each network is read from its file straight to `device` for its stage and dropped afterwards (one model on
    the GPU at a time, nothing kept in RAM). `device` = 'cuda' on NVIDIA and on AMD (ROCm) builds of PyTorch."""

    def __init__(self, weights_dir, device="cuda", dtype=torch.float16, log=print):
        self.dir, self.device, self.dtype, self.log = weights_dir, device, dtype, log

    def _dino(self):
        # transformers' own loader: the checkpoint's key names differ between transformers versions and it maps them.
        # The fp16 CPU copy (0.6 GB) lives only until it is moved to the device.
        from transformers import Dinov2Model
        m = Dinov2Model.from_pretrained(os.path.join(self.dir, "image_encoder_dinov2"), torch_dtype=self.dtype)
        return m.to(self.device).eval()

    def _dit(self):
        with torch.device("meta"):
            m = M.FlowTransformer()
        m.load_state_dict(read_safetensors(os.path.join(self.dir, "transformer", "diffusion_pytorch_model.safetensors"),
                                           self.device, self.dtype), assign=True)
        return m.eval()

    def _vae(self):
        with torch.device("meta"):
            m = M.ShapeVAE()
        m.load_state_dict(read_safetensors(os.path.join(self.dir, "vae", "diffusion_pytorch_model.safetensors"),
                                           self.device, self.dtype, keep=lambda k: k.startswith(("post_quant.", "decoder."))),
                          assign=True)
        return m.eval()

    @contextlib.contextmanager
    def _stage_model(self, build):
        m = build()
        try:
            yield m
        finally:
            del m
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload(self):
        """Nothing is kept between calls."""

    # ---------------------------------------------------------------- steps
    def _pixels(self, img):
        """transformers' BitImageProcessor with the config shipped with the weights (exactly the reference input;
        our own dino_pixels() differs by up to one grey level after the bicubic resize)."""
        try:
            from transformers import BitImageProcessor
            proc = BitImageProcessor.from_pretrained(os.path.join(self.dir, "feature_extractor_dinov2"))
            return proc(img, return_tensors="pt").pixel_values
        except Exception:
            return dino_pixels(img)

    @torch.no_grad()
    def encode_image(self, img):
        with self._stage_model(self._dino) as dino:
            emb = dino(self._pixels(img).to(self.device, self.dtype)).last_hidden_state
        return emb

    @torch.no_grad()
    def sample(self, emb, seed=42, steps=50, guidance=7.0, latents=None, generator_device=None):
        gen = torch.Generator(device=generator_device or self.device).manual_seed(int(seed))
        if latents is None:
            latents = torch.randn((1, 2048, 64), generator=gen, device=generator_device or self.device, dtype=self.dtype)
        latents = latents.to(self.device, self.dtype)
        cond = torch.cat([torch.zeros_like(emb), emb], 0)           # [uncond, cond]
        ts, sig = timesteps(steps)
        ts, sig = ts.to(self.device), sig.to(self.device)
        with self._stage_model(self._dit) as dit:
            for i, t in enumerate(ts):
                x = torch.cat([latents, latents], 0)
                v = dit(x, t.expand(2), cond)
                v_u, v_c = v.chunk(2)
                v = v_u + guidance * (v_c - v_u)
                # Euler step: the 0-dim float32 step times the fp16 velocity stays fp16; added to the float32
                # upcast of the latents, then cast back (same arithmetic as the reference)
                latents = (latents.to(torch.float32) + (sig[i] - sig[i + 1]) * v).to(v.dtype)
        return latents

    @torch.no_grad()
    def decode(self, latents, dense_depth=8, fine_depth=9, chunk=50000, band=1.0):
        """Signed distance grid (hierarchical, like the reference's non-flash path) -> (verts, faces) numpy."""
        dev = self.device
        with self._stage_model(self._vae) as vae:
            tokens = vae.decoder.tokens(latents.to(dev, self.dtype), vae.post_quant)
            kv = vae.decoder.blocks[-1].attn2.project_kv(tokens)
            del tokens

            def sdf(points):                                  # points [P, 3] -> [P] (float16 like the reference)
                out = []
                for i in range(0, points.shape[0], chunk):
                    out.append(vae.decoder.query(kv, points[None, i:i + chunk].to(self.dtype))[0, :, 0].to(torch.float16))
                return torch.cat(out)

            n = 2 ** dense_depth
            lin = torch.linspace(-BOUNDS, BOUNDS, n, dtype=torch.float16, device=dev)
            xs, ys, zs = torch.meshgrid(lin, lin, lin, indexing="ij")
            grid = sdf(torch.stack([xs, ys, zs], -1).view(-1, 3)).view(n, n, n)
            del xs, ys, zs
            _release()
            for d in range(dense_depth + 1, fine_depth + 1):
                size = 2 ** d; half = size / 2
                fine = F.interpolate(grid[None, None], scale_factor=2)[0, 0]
                core = torch.sigmoid(grid[1:-1, 1:-1, 1:-1]) * 2 - 1
                cand = torch.nonzero(core.abs() < band) + 1
                mark = torch.zeros(size // 2, size // 2, size // 2, device=dev, dtype=torch.float16)
                mark[cand[:, 0], cand[:, 1], cand[:, 2]] = 1
                k = 5 if size // 2 < 512 else 3
                mark = F.max_pool3d(mark[None, None], kernel_size=k, stride=1, padding=k // 2)[0, 0]
                low = torch.nonzero(mark).to(torch.int16)
                del mark, cand, core
                _release()
                offs = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=dev, dtype=torch.int16)
                # same ordering as the reference: offset-major (all points with offset 0, then offset 1, ...)
                hi = torch.cat([low * 2 + o for o in offs], 0).to(torch.float16)
                pts = (hi - half) * (BOUNDS / half)
                vals = sdf(pts)
                idx = (pts * (half / BOUNDS) + half).to(torch.int32)
                fine[idx[:, 0].long(), idx[:, 1].long(), idx[:, 2].long()] = vals
                grid = fine
                del pts, vals, idx, hi, low
                _release()
        from skimage import measure
        g = grid.float().cpu().numpy()
        del grid
        verts, faces, _, _ = measure.marching_cubes(g, 0, method="lewiner")
        del g
        verts = verts / (2 ** fine_depth) * (2 * BOUNDS) - BOUNDS
        return verts.astype(np.float32), np.ascontiguousarray(faces), None

    def generate(self, rgba, seed=42, steps=50, guidance=7.0):
        t0 = time.time()
        img = prepare_image(rgba)
        emb = self.encode_image(img)
        lat = self.sample(emb, seed=seed, steps=steps, guidance=guidance)
        v, f, _ = self.decode(lat)
        self.log(f"[triposg] {len(f)} faces in {time.time() - t0:.1f}s")
        return v, f, lat
