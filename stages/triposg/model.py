"""TripoSG networks, written for this fork (pure PyTorch, no CUDA-only kernels).

Our own implementation of the two networks that TripoSG's published weights (VAST-AI/TripoSG, MIT) describe:
- the flow transformer that denoises 2048 shape tokens conditioned on DINOv2 image features;
- the decoder of the shape VAE, which turns the tokens into signed distances at query points.
Parameter names follow the weight files, so the state dicts load as they are. The structure (time token, plain
pre-norm blocks, per-head query/key normalisation, long skips in the second half) was derived from the weight
shapes and checked against the reference implementation's outputs, not copied from its source.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Matched against the reference activations (tests/triposg/test_equivalence.py): max abs diff <= 1e-5 per module.
TIME_FLIP_SIN_COS = False     # sinusoidal time embedding = [sin, cos]
TIME_FREQ_SHIFT = 0.0         # exponent denominator: half_dim - shift
TIME_TOKEN_FIRST = True       # the time token goes in front of the shape tokens
QK_NORM = "rms"               # per-head RMS normalisation of queries and keys
QK_EPS = 1e-6
NORM_EPS = 1e-5
GELU_APPROX = "none"          # exact GELU in the MLPs and in the time MLP
SKIP_ORDER = "skip_hidden"    # [skip, hidden] before skip_linear


_HIP = getattr(torch.version, "hip", None) is not None


class _Linear(nn.Linear):
    """nn.Linear that runs in the dtype of its weight (inputs cast on the fly)."""

    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class _LayerNorm(nn.LayerNorm):
    """LayerNorm computed in float32 and cast back (as the weights expect)."""

    def forward(self, x):
        w = None if self.weight is None else self.weight.float()
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


class _HeadNorm(nn.Module):
    """Normalisation over the head dimension with a learned scale (no bias)."""

    def __init__(self, dim, eps=QK_EPS, kind=QK_NORM):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps, self.kind = eps, kind

    def forward(self, x):
        # normalise in float32, cast back, THEN scale in the input dtype (matches the reference bit for bit in fp16)
        xf = x.float()
        if self.kind == "rms":
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        else:
            y = F.layer_norm(xf, (xf.shape[-1],), None, None, self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class _Out(nn.ModuleList):
    """Holds the output projection at index 0 (weight-file layout `to_out.0`)."""


class Attention(nn.Module):
    """Head layout of the published weights: for self-attention the projections are concatenated [q | k | v] and
    split per head into consecutive (q_h, k_h, v_h) chunks; for cross-attention q is split plainly and [k | v] is
    split per head into (k_h, v_h)."""

    def __init__(self, dim, heads, kv_dim=None, qk_norm=False, norm_cross=False, bias=False):
        super().__init__()
        self.is_cross = kv_dim is not None
        kv_dim = kv_dim or dim
        self.heads, self.head_dim = heads, dim // heads
        self.to_q = _Linear(dim, dim, bias=bias)
        self.to_k = _Linear(kv_dim, dim, bias=bias)
        self.to_v = _Linear(kv_dim, dim, bias=bias)
        self.to_out = _Out([_Linear(dim, dim, bias=True)])
        if qk_norm:
            self.norm_q = _HeadNorm(self.head_dim)
            self.norm_k = _HeadNorm(self.head_dim)
        else:
            self.norm_q = self.norm_k = None
        self.norm_cross = _LayerNorm(kv_dim, eps=1e-5) if norm_cross else None

    def forward(self, x, context=None, kv=None):
        """kv: optional precomputed (k, v) in [B, heads, M, head_dim] (cross-attention, reused across query chunks)."""
        B, N, _ = x.shape
        H, hd = self.heads, self.head_dim
        if not self.is_cross:
            qkv = torch.cat([self.to_q(x), self.to_k(x), self.to_v(x)], -1).view(B, N, H, 3 * hd)
            q, k, v = (t.transpose(1, 2) for t in qkv.split(hd, -1))
            if self.norm_k is not None:
                k = self.norm_k(k)
        else:
            q = self.to_q(x).view(B, N, H, hd).transpose(1, 2)
            k, v = kv if kv is not None else self.project_kv(context)
        if self.norm_q is not None:
            q = self.norm_q(q)
        k, v = k.to(q.dtype), v.to(q.dtype)
        if _HIP:  # ROCm: contiguous q/k/v before SDPA (same reason as the fork's patch trellis2-13); same values
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        o = F.scaled_dot_product_attention(q, k, v)
        return self.to_out[0](o.transpose(1, 2).reshape(B, N, -1))

    def project_kv(self, context):
        """Cross-attention keys/values [B, heads, M, head_dim] for a context (normalised first if norm_cross)."""
        if self.norm_cross is not None:
            context = self.norm_cross(context)
        B, M, _ = context.shape
        H, hd = self.heads, self.head_dim
        kv = torch.cat([self.to_k(context), self.to_v(context)], -1).view(B, M, H, 2 * hd)
        k, v = (t.transpose(1, 2) for t in kv.split(hd, -1))
        if self.norm_k is not None:
            k = self.norm_k(k)
        return k, v


class _GeluProj(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.proj = _Linear(dim, hidden, bias=True)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate=GELU_APPROX)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        # weight-file layout: net.0.proj (in + GELU), net.1 (dropout, no weights), net.2 (out)
        self.net = nn.ModuleList([_GeluProj(dim, dim * mult), nn.Identity(), _Linear(dim * mult, dim, bias=True)])

    def forward(self, x):
        for m in self.net:
            x = m(x)
        return x


class Block(nn.Module):
    """Pre-norm transformer block: self-attention, optional cross-attention, MLP; optional long skip input."""

    def __init__(self, dim, heads, self_attn=True, cross_dim=None, qk_norm=True, skip=False,
                 norm_eps=NORM_EPS, norm_cross=False, has_norm2=True):
        super().__init__()
        if self_attn:
            self.norm1 = _LayerNorm(dim, eps=norm_eps)
            self.attn1 = Attention(dim, heads, qk_norm=qk_norm)
        if cross_dim is not None:
            self.norm2 = _LayerNorm(dim, eps=norm_eps)
            self.attn2 = Attention(dim, heads, kv_dim=cross_dim, qk_norm=qk_norm, norm_cross=norm_cross)
        self.norm3 = _LayerNorm(dim, eps=norm_eps)
        self.ff = FeedForward(dim)
        if skip:
            self.skip_linear = _Linear(2 * dim, dim, bias=True)
            self.skip_norm = _LayerNorm(dim, eps=norm_eps)
        self.has_self, self.has_cross, self.has_skip = self_attn, cross_dim is not None, skip

    def forward(self, h, context=None, skip=None, cross_kv=None):
        if self.has_skip:
            cat = torch.cat([h, skip] if SKIP_ORDER == "hidden_skip" else [skip, h], dim=-1)
            h = self.skip_norm(self.skip_linear(cat))
        if self.has_self:
            h = h + self.attn1(self.norm1(h))
        if self.has_cross:
            h = h + self.attn2(self.norm2(h), context=context, kv=cross_kv)
        h = h + self.ff(self.norm3(h))
        return h


def timestep_embedding(t, dim, flip=None, shift=None):
    flip = TIME_FLIP_SIN_COS if flip is None else flip
    shift = TIME_FREQ_SHIFT if shift is None else shift
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - shift)
    args = t.float()[:, None] * torch.exp(exponent)[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if flip:
        emb = torch.cat([emb[:, half:], emb[:, :half]], dim=-1)
    return emb


class _TimeMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.linear_1 = _Linear(dim, hidden, bias=True)
        self.linear_2 = _Linear(hidden, dim, bias=True)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(x)))


class FlowTransformer(nn.Module):
    """Denoiser: 2048 latent tokens (64 ch) + one time token, 21 blocks with cross-attention to image features,
    long skips from block i to block 20 - i for the second half."""

    def __init__(self, in_channels=64, width=2048, heads=16, layers=21, cross_dim=1024):
        super().__init__()
        self.width, self.layers = width, layers
        self.proj_in = _Linear(in_channels, width, bias=True)
        self.time_proj = _TimeMLP(width, width * 4)
        self.blocks = nn.ModuleList([Block(width, heads, cross_dim=cross_dim, qk_norm=True, skip=i > layers // 2)
                                     for i in range(layers)])
        self.norm_out = _LayerNorm(width, eps=NORM_EPS)
        self.proj_out = _Linear(width, in_channels, bias=True)

    def embed_time(self, t):
        return self.time_proj(timestep_embedding(t, self.width).to(self.proj_in.weight.dtype))

    def forward(self, x, t, context, block_hook=None):
        """x [B, 2048, 64], t [B] in the scheduler's units (0..1000), context [B, 257, 1024].
        block_hook(i, block) -> context manager, used to stream a block's weights in just before it runs."""
        h = self.proj_in(x)
        temb = self.embed_time(t)[:, None].to(h.dtype)
        h = torch.cat([temb, h], 1) if TIME_TOKEN_FIRST else torch.cat([h, temb], 1)
        skips = []
        mid = self.layers // 2
        for i, blk in enumerate(self.blocks):
            ctx = block_hook(i, blk) if block_hook is not None else _null()
            with ctx:
                skip = skips.pop() if i > mid else None
                h = blk(h, context=context, skip=skip)
            if i < mid:
                skips.append(h)
        h = self.norm_out(h)
        h = h[:, 1:] if TIME_TOKEN_FIRST else h[:, :-1]
        return self.proj_out(h)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def frequency_embed(x, num_freqs=8):
    """[x, sin(2^i x), cos(2^i x)] for i < num_freqs, per coordinate (51 channels for xyz)."""
    freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32, device=x.device)
    e = (x[..., None].float() * freqs).flatten(-2)
    return torch.cat([x.float(), e.sin(), e.cos()], dim=-1)


class ShapeDecoder(nn.Module):
    """Decoder of the shape VAE: 16 self-attention blocks over the latent tokens, then one cross-attention block
    from embedded query points to those tokens; output = signed distance (negated logit)."""

    def __init__(self, latent=64, width=1024, heads=8, layers=16, num_freqs=8):
        super().__init__()
        self.num_freqs = num_freqs
        q_dim = 3 * (2 * num_freqs + 1)
        self.blocks = nn.ModuleList([Block(width, heads, self_attn=True, cross_dim=None, qk_norm=False, norm_eps=1e-5)
                                     for _ in range(layers)]
                                    + [Block(width, heads, self_attn=False, cross_dim=width, qk_norm=False,
                                             norm_eps=1e-5, norm_cross=True)])
        self.proj_query = _Linear(q_dim, width, bias=True)
        self.norm_out = _LayerNorm(width, eps=1e-5)
        self.proj_out = _Linear(width, 1, bias=True)

    def tokens(self, z, post_quant, block_hook=None):
        h = post_quant(z)
        for i, blk in enumerate(self.blocks[:-1]):
            with (block_hook(i, blk) if block_hook is not None else _null()):
                h = blk(h)
        return h

    def query(self, tokens_kv, points):
        """tokens_kv = self.blocks[-1].attn2.project_kv(tokens); points [B, P, 3] in [-1, 1]."""
        q = self.proj_query(frequency_embed(points, self.num_freqs).to(self.proj_query.weight.dtype))
        out = self.blocks[-1](q, cross_kv=tokens_kv)
        return -self.proj_out(self.norm_out(out))


class ShapeVAE(nn.Module):
    """Only the parts needed to decode (encoder and quant are not loaded)."""

    def __init__(self, latent=64, width=1024, heads=8, layers=16, num_freqs=8):
        super().__init__()
        self.post_quant = _Linear(latent, width, bias=True)
        self.decoder = ShapeDecoder(latent, width, heads, layers, num_freqs)
