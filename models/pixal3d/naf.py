"""NAF feature upsampler (valeoai/NAF, Apache-2.0), as Pixal3D uses it, without torch.hub and without natten.

Vendored from github.com/valeoai/NAF @ 37f2dfc: src/model/naf.py (ImageEncoder, QueryEncoder, KeyEncoder, NAF) and
src/layers/convolutions.py (EncBlock, encoder), Copyright the NAF authors, Apache License 2.0 (see
THIRD_PARTY_NOTICES.md). Changes: imports; the attention layer keeps only its parameters (num_heads, kernel_size,
scale) -- the attention itself is models/pixal3d/neighborhood.py (plain PyTorch) or natten for the equivalence tests;
the axial RoPE is a re-implementation of the same formula (base 100, "separate" coordinate normalization, inference
only; upstream's file comes from DINOv3), keeping the `periods` buffer name so the released weights load.
Weights: naf_release.pth from the NAF GitHub release "model" (Apache-2.0), see download_models.py.
"""
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

NAF_WEIGHTS_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"
NAF_WEIGHTS_SHA256 = None  # filled in download_models.py (PINNED_FILES)


# --- src/layers/convolutions.py (Apache-2.0) ---
class EncBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, norm_kwargs={}, pad_mode="zeros", norm_fn=None,
                 activation_fn=nn.SiLU, use_conv_shortcut=False, bias=True, residual=False):
        super().__init__()
        self.use_conv_shortcut = use_conv_shortcut
        self.norm1 = norm_fn(**norm_kwargs)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2,
                               padding_mode=pad_mode, bias=bias)
        self.norm2 = norm_fn(**norm_kwargs)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2,
                               padding_mode=pad_mode, bias=bias)
        self.activation_fn = activation_fn()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, padding_mode=pad_mode,
                                      bias=bias)
        self.residual = residual

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.activation_fn(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.activation_fn(x)
        x = self.conv2(x)
        if self.use_conv_shortcut or residual.shape != x.shape:
            residual = self.shortcut(residual)
        if self.residual:
            return x + residual
        return x


def encoder(in_dim, hidden_dim, kernel_size=1, ks_res=1, num_layers=2, bias=True, num_groups=8, residual=False):
    return nn.Sequential(
        nn.Conv2d(in_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode="reflect",
                  bias=bias),
        *[EncBlock(hidden_dim, hidden_dim, kernel_size=ks_res, pad_mode="reflect", norm_fn=nn.GroupNorm,
                   norm_kwargs={"num_groups": num_groups, "num_channels": hidden_dim}, activation_fn=nn.SiLU,
                   use_conv_shortcut=False, bias=bias, residual=residual)
          for _ in range(num_layers)],
    )


# --- axial RoPE (same formula as NAF's, inference only) ---
class RoPE(nn.Module):
    def __init__(self, embed_dim, *, num_heads, base=100.0, rescale_coords=None, **_):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        self.num_heads = num_heads
        self.D_head = embed_dim // num_heads
        periods = base ** (2 * torch.arange(self.D_head // 4, dtype=torch.float32) / (self.D_head // 2))
        self.register_buffer("periods", periods, persistent=True)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = rearrange(x, "b (n d) h w -> b n (h w) d", n=self.num_heads)
        dd = {"device": self.periods.device, "dtype": self.periods.dtype}
        ch = torch.arange(0.5, h, **dd) / h
        cw = torch.arange(0.5, w, **dd) / w
        coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).flatten(0, 1) * 2.0 - 1.0  # [HW, 2]
        angles = (2 * math.pi * coords[:, :, None] / self.periods[None, None, :]).flatten(1, 2).tile(2)  # [HW, D]
        cos, sin = torch.cos(angles), torch.sin(angles)
        x1, x2 = x.chunk(2, dim=-1)
        x = x * cos + torch.cat([-x2, x1], dim=-1) * sin
        return rearrange(x, "b n (h w) d -> b (n d) h w", h=h, w=w)


# --- src/model/naf.py (Apache-2.0) ---
class ImageEncoder(nn.Module):
    def __init__(self, in_channels=3, out_channels=256, heads_rope=1, use_encoder=True, rope_base=None,
                 rope_rescale=None, img_layers=2):
        super().__init__()
        self.use_encoder = use_encoder
        self.out_channels = out_channels
        self.encoder = encoder(in_channels, out_channels // 2, kernel_size=1, ks_res=1, num_layers=img_layers)
        self.sem_encoder = encoder(in_channels, out_channels // 2, kernel_size=3, ks_res=3, num_layers=img_layers)
        self.rope = RoPE(embed_dim=out_channels, num_heads=heads_rope, base=rope_base, rescale_coords=rope_rescale)

    def forward_encoder(self, x, output_size):
        if self.use_encoder:
            x = torch.cat([self.encoder(x), self.sem_encoder(x)], dim=1)
        x = F.adaptive_avg_pool2d(x, output_size=output_size)
        return x

    def forward(self, x, output_size):
        o_size = output_size
        if x.shape[-2] > 4 * o_size[0] or x.shape[-1] > 4 * o_size[1]:
            x = F.interpolate(x, size=(min(x.shape[-2], 4 * o_size[0], 4 * o_size[1]),
                                       min(x.shape[-1], 4 * o_size[1], 4 * o_size[0])),
                              mode="bilinear", align_corners=False)
        x = self.forward_encoder(x, o_size)
        x = self.rope(x)
        return x


class QueryEncoder(nn.Module):
    def forward(self, x):
        return x


class KeyEncoder(nn.Module):
    def forward(self, x, features):
        return F.adaptive_avg_pool2d(x, output_size=features.shape[-2:])


class NeighborhoodAttention(nn.Module):
    """Parameters of NAF's CrossAttention (it has no weights). forward() = upstream's natten path (tests only)."""

    def __init__(self, dim, num_heads, kernel_size=(9, 9)):
        super().__init__()
        self.num_heads, self.kernel_size = num_heads, kernel_size
        self.scale = (dim // num_heads) ** -0.5

    def forward(self, q, k, v):
        from natten import na2d
        hq, wq = q.shape[-2:]
        hk, wk = k.shape[-2:]
        q = rearrange(q, "b (n d) h w -> b h w n d", n=self.num_heads)
        k = rearrange(F.interpolate(k, size=(hq, wq), mode="nearest-exact"), "b (n d) h w -> b h w n d",
                      n=self.num_heads).to(q.dtype)
        v = rearrange(F.interpolate(v, size=(hq, wq), mode="nearest-exact"), "b (n d) h w -> b h w n d",
                      n=self.num_heads).to(q.dtype)
        out = na2d(q, k, v, kernel_size=self.kernel_size, dilation=(hq // hk, wq // wk), stride=1,
                   backend="cutlass-fna")
        return rearrange(out, "b h w n d -> b (n d) h w")


class NAF(nn.Module):
    def __init__(self, dim=256, heads_attn=4, heads_rope=4, kernel_size=9, use_encoder=True, rope_base=100.0,
                 rope_rescale=2.0, img_layers=2, **kwargs):
        super().__init__()
        self.image_encoder = ImageEncoder(in_channels=3, out_channels=dim, heads_rope=heads_rope,
                                          use_encoder=use_encoder, rope_base=rope_base, img_layers=img_layers,
                                          rope_rescale=rope_rescale)
        self.query_encoder = QueryEncoder()
        self.key_encoder = KeyEncoder()
        self.upsampler = NeighborhoodAttention(dim=dim, num_heads=heads_attn, kernel_size=(kernel_size, kernel_size))

    def forward(self, image, features, output_size):
        """Full map with natten (reference, CUDA only). The pipeline uses neighborhood.sample_naf instead."""
        x = self.image_encoder(image, output_size=output_size)
        return self.upsampler(self.query_encoder(x), self.key_encoder(x, features), features)


def load_naf(weights_path, device="cpu"):
    model = NAF()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=True), None
    model.requires_grad_(False)
    model.eval()
    return model.to(device)
