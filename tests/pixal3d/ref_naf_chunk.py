"""Memory patch for the ORIGINAL Pixal3D code ("NAF chunked"), used only by ref_dump.py: exact, applied from outside
Pixal3D's files (the port itself never builds the NAF map, see models/pixal3d/neighborhood.py).

Problem (12 GB RTX 3060, --low_vram, 1024_cascade): the texture conditioning upsamples DINOv3 features with NAF
(valeoai/NAF, neighborhood attention, natten) to 1024x1024 x 1024 channels in fp32: the resized values (4 GiB) and
the output (4 GiB) are materialised in full, and the only consumer (ProjGrid) then samples that map per channel
with grid_sample at grid_res^3 points. OOM at ~10.2 GiB in use + 4 GiB.

Patch: NAF's attention weights depend only on the guide image (q = image encoder, k = pooled image encoder);
values are the DINOv3 features, split by head (channel c belongs to head c // (C/heads)). For each head and each
slice of that head's value channels we run the SAME natten call on (q_h, k_h, v_h[slice]) and immediately sample
the slice with ProjGrid; the sampled slices are concatenated in the original channel order. Heads are independent
and grid_sample is per-channel, so the result is mathematically identical; the full hr map never exists.
Peak extra memory: q and k at target resolution (256 ch) + one value slice.

apply(chunk): patch DinoV3ProjFeatureExtractor._load_naf so each lazily loaded NAF + ProjGrid pair is wrapped.
"""
import sys
import torch
import torch.nn.functional as F
from einops import rearrange

STATS = {"calls": 0, "chunk": None}


class _Deferred:
    def __init__(self, naf, image, features, size):
        self.naf, self.image, self.features, self.size = naf, image, features, size


def naf_chunks(naf, image, features, output_size, chunk):
    """Yield (c0, c1, fmap[B, c1-c0, H, W]) slices of NAF's output, in channel order."""
    mod = sys.modules[type(naf.upsampler).__module__]
    up = naf.upsampler
    x = naf.image_encoder(image, output_size=output_size)
    q = naf.query_encoder(x)
    k = naf.key_encoder(x, features)
    v = features
    hq, wq = q.shape[-2:]
    hk, wk = k.shape[-2:]
    dil = (hq // hk, wq // wk)
    H = up.num_heads
    qr = rearrange(q, "b (n d) h w -> b h w n d", n=H)
    kr = up._resize(k, size=(hq, wq), dtype=q.dtype)
    del x, q, k
    C = v.shape[1]
    dv = C // H
    for h in range(H):
        qh = qr[..., h:h + 1, :].contiguous()
        kh = kr[..., h:h + 1, :].contiguous()
        for d0 in range(0, dv, chunk):
            c0, c1 = h * dv + d0, h * dv + min(d0 + chunk, dv)
            vh = F.interpolate(v[:, c0:c1], size=(hq, wq), mode="nearest-exact")
            vh = rearrange(vh, "b d h w -> b h w 1 d").to(qh.dtype).contiguous()
            if getattr(mod, "NATTEN_RECENT", False):
                o = mod.na2d(qh, kh, vh, kernel_size=up.kernel_size, dilation=dil, stride=1, backend="cutlass-fna")
            else:
                o = mod.legacy_attention(qh, kh, vh, up.kernel_size, dil, scale=up.scale)
            yield c0, c1, rearrange(o, "b h w n d -> b (n d) h w")
            del vh, o


def apply(chunk=64):
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp
    STATS["chunk"] = chunk
    orig_load = icp.DinoV3ProjFeatureExtractor._load_naf

    def _load_naf(self):
        orig_load(self)
        if getattr(self, "_naf_chunk_patched", False) or self.naf_model is None:
            return
        naf, pg = self.naf_model, self.proj_grid
        pg_forward = pg.forward

        def naf_forward(image, features, output_size, *a, **k):
            return _Deferred(naf, image, features, output_size)

        def pg_chunked(features_map, *a, BHWC=True, **k):
            if not isinstance(features_map, _Deferred):
                return pg_forward(features_map, *a, BHWC=BHWC, **k)
            STATS["calls"] += 1
            d = features_map
            outs = [pg_forward(fm, *a, BHWC=False, **k)
                    for _, _, fm in naf_chunks(d.naf, d.image, d.features, d.size, chunk)]
            return torch.cat(outs, dim=-1)

        naf.forward = naf_forward
        pg.forward = pg_chunked
        self._naf_chunk_patched = True

    icp.DinoV3ProjFeatureExtractor._load_naf = _load_naf
