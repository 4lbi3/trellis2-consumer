"""NAF's neighborhood attention in plain PyTorch, evaluated only where it is read (any GPU: CUDA, ROCm, CPU).

NAF (valeoai/NAF) upsamples a low-resolution feature map (n x n, here DINOv3 patch tokens) to H x W with one 2-D
neighborhood attention: kernel 9x9, dilation d = H / n, queries from an image encoder at H x W, keys from the same
encoder pooled to n x n, values = the features; keys and values are resized to H x W with nearest-exact before the
attention (natten.na2d, backend cutlass-fna; CUDA only, no ROCm).

Because keys and values are nearest-exact copies of an n x n grid and the dilation is H / n, the dilated neighborhood
of a query at (i, j) is exactly the 9x9 window of the n x n grid around its cell (i // d, j // d), clamped inside the
grid as natten clamps windows at the borders: rows [clamp(i // d - 4, 0, n - 9), +9), same for columns. So

    out[i, j] = softmax_w(q[i, j] . k_low[w] * scale) v_low[w],  w in window(i // d, j // d)

which needs no full-resolution keys/values and can be computed for any subset of query pixels.

Pixal3D reads NAF's output only through bilinear grid_sample (align_corners=False, padding "border") at the 3-D grid
points projected into the image. `sample_naf` evaluates the attention only at the (at most 4) pixels around each
point and interpolates, so the H x W x C map (4 GiB at 1024^2 x 1024 fp32) never exists.
"""
import math

import torch
import torch.nn.functional as F

KERNEL = 9


def window_index(n, kernel=KERNEL, device=None):
    """[n, kernel] grid indices of the clamped window around each of n positions (natten's border handling)."""
    r = kernel // 2
    start = (torch.arange(n, device=device) - r).clamp(0, n - kernel)
    return start[:, None] + torch.arange(kernel, device=device)


CHUNK = 4096  # query pixels per gather: 4096 x 81 x 4 heads x 64 channels x 4 B = 340 MB


def pixel_attention(q_pix, cell_i, cell_j, k_low, scale, kernel=KERNEL, chunk=CHUNK):
    """Attention weights of a list of query pixels over their windows.

    q_pix: [P, h, dq]; cell_i, cell_j: [P] low-res cell of each pixel (pixel // dilation); k_low: [n, n, h, dq].
    Returns (attn [P, h, kernel^2] fp32 softmax, like natten; window rows wi [P, k]; window columns wj [P, k])."""
    n = k_low.shape[0]
    win = window_index(n, kernel, k_low.device)
    wi, wj = win[cell_i], win[cell_j]
    attn = torch.empty(q_pix.shape[0], q_pix.shape[1], kernel * kernel, dtype=torch.float32, device=q_pix.device)
    for s in range(0, q_pix.shape[0], chunk):
        e = min(s + chunk, q_pix.shape[0])
        kw = k_low[wi[s:e, :, None], wj[s:e, None, :]].flatten(1, 2)          # [p, k*k, h, dq]
        logits = torch.einsum("phc,pwhc->phw", q_pix[s:e].float(), kw.float()) * scale
        attn[s:e] = logits.softmax(dim=-1)
    return attn, wi, wj


def apply_attention(attn, wi, wj, v_low, chunk=CHUNK):
    """attn [P, h, k*k] over v_low [n, n, h, dv] windows -> [P, h, dv] fp32."""
    out = torch.empty(attn.shape[0], v_low.shape[2], v_low.shape[3], dtype=torch.float32, device=v_low.device)
    for s in range(0, attn.shape[0], chunk):
        e = min(s + chunk, attn.shape[0])
        vw = v_low[wi[s:e, :, None], wj[s:e, None, :]].flatten(1, 2)          # [p, k*k, h, dv]
        out[s:e] = torch.einsum("phw,pwhc->phc", attn[s:e], vw.float())
    return out


def attend_pixels(q_pix, cell_i, cell_j, k_low, v_low, scale, kernel=KERNEL, chunk_channels=64):
    """Neighborhood attention for a list of query pixels: [P, h, dv] (batch 1)."""
    attn, wi, wj = pixel_attention(q_pix, cell_i, cell_j, k_low, scale, kernel)
    out = torch.empty(q_pix.shape[0], v_low.shape[2], v_low.shape[3], dtype=torch.float32, device=v_low.device)
    for c0 in range(0, v_low.shape[3], chunk_channels):
        out[..., c0:c0 + chunk_channels] = apply_attention(attn, wi, wj, v_low[..., c0:c0 + chunk_channels])
    return out


def bilinear_taps(points_ndc, H, W):
    """grid_sample(align_corners=False, padding_mode="border") as 4 taps per point.

    points_ndc: [N, 2] (x, y) in [-1, 1]. Returns (iy [N, 4], ix [N, 4], w [N, 4])."""
    x = ((points_ndc[:, 0].float() + 1) * W - 1) / 2
    y = ((points_ndc[:, 1].float() + 1) * H - 1) / 2
    x = x.clamp(0, W - 1)
    y = y.clamp(0, H - 1)
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    iy = torch.stack([y0, y0, y1, y1], 1)
    ix = torch.stack([x0, x1, x0, x1], 1)
    w = torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
    return iy, ix, w


def _lean_block(block, hold):
    """EncBlock forward (no residual, no shortcut: NAF's encoders) consuming its input: same values, in-place SiLU,
    inputs released as soon as they are dead (two maps alive instead of five)."""
    assert not block.residual and not block.use_conv_shortcut and not hasattr(block, "shortcut")
    x = hold.pop()
    h = block.norm1(x)
    del x
    h = block.conv1(F.silu(h, inplace=True))
    y = block.norm2(h)
    del h
    return block.conv2(F.silu(y, inplace=True))


def encoder_pooled(image_encoder, image, output_size):
    """ImageEncoder.forward_encoder(image) (both branches, adaptive-avg-pooled to output_size), before the RoPE.
    Each branch runs alone with _lean_block and is pooled into its half of the output: cat(pool(a), pool(b)) =
    pool(cat(a, b)) channel by channel. Requires image <= 4 x output_size (no bilinear pre-resize; true here)."""
    H, W = output_size
    assert image.shape[-2] <= 4 * H and image.shape[-1] <= 4 * W
    half = image_encoder.out_channels // 2
    out = torch.empty(image.shape[0], 2 * half, H, W, dtype=torch.float32, device=image.device)
    for i, branch in enumerate((image_encoder.encoder, image_encoder.sem_encoder)):
        hold = [branch[0](image)]
        for block in branch[1:]:
            hold = [_lean_block(block, hold)]
        out[:, i * half:(i + 1) * half] = F.adaptive_avg_pool2d(hold.pop(), (H, W))
    return out


def rope_pixels(rope, vals, py, px, H, W):
    """NAF's axial RoPE applied to the channels of single pixels: vals [P, heads*D] at (py, px) of an H x W map."""
    nh, D = rope.num_heads, rope.D_head
    ch = (py.to(rope.periods.dtype) + 0.5) / H * 2.0 - 1.0
    cw = (px.to(rope.periods.dtype) + 0.5) / W * 2.0 - 1.0
    coords = torch.stack([ch, cw], dim=-1)                                     # [P, 2]
    angles = (2 * math.pi * coords[:, :, None] / rope.periods[None, None, :]).flatten(1, 2).tile(2)  # [P, D]
    cos, sin = torch.cos(angles)[:, None], torch.sin(angles)[:, None]
    x = vals.reshape(-1, nh, D)
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos + torch.cat([-x2, x1], dim=-1) * sin).reshape(vals.shape)


def keys_pooled(rope, pre, n, rows=None):
    """adaptive_avg_pool2d(RoPE(pre), (n, n)) for pre [1, C, H, W] with H = W = d * n, block-row by block-row."""
    _, C, H, W = pre.shape
    d = H // n
    k = torch.empty(1, C, n, n, dtype=pre.dtype, device=pre.device)
    ys = torch.arange(H, device=pre.device)
    xs = torch.arange(W, device=pre.device)
    step = rows or max(1, 2**24 // (C * W * d)) * d
    for r0 in range(0, H, step):
        r1 = min(r0 + step, H)
        py = ys[r0:r1, None].expand(r1 - r0, W).reshape(-1)
        px = xs[None, :].expand(r1 - r0, W).reshape(-1)
        vals = pre[0, :, r0:r1].permute(1, 2, 0).reshape(-1, C)
        roped = rope_pixels(rope, vals, py, px, H, W).reshape(r1 - r0, W, C).permute(2, 0, 1)[None]
        k[:, :, r0 // d:r1 // d] = F.avg_pool2d(roped, d)
    return k


def sample_naf(naf, image, features, output_size, points_ndc, chunk_points=16384, chunk_channels=64):
    """NAF(image, features, output_size) sampled at points_ndc (bilinear, border), without the full-resolution map.

    naf: the NAF module (models/pixal3d/naf.py); image: [1, 3, Hi, Wi] in [0, 1]; features: [1, C, n, n];
    points_ndc: [N, 2] (x, y) in [-1, 1]. Returns [N, C] fp32 (same as grid_sample of the NAF map, up to rounding).
    Memory: the pooled encoder map [1, 256, H, W] fp32 (1 GiB at 1024^2) plus one encoder branch while it runs;
    per chunk of points 4 * chunk_points * (dq + chunk_channels) * heads floats; the output [N, C]."""
    H, W = output_size
    up = naf.image_encoder.rope
    pre = encoder_pooled(naf.image_encoder, image, (H, W))                   # [1, dq*h, H, W], before RoPE
    h = naf.upsampler.num_heads
    n = features.shape[-1]
    assert H % n == 0 and W % features.shape[-2] == 0 and H // n == W // features.shape[-2], "NAF needs H = W = d * n"
    d = H // n
    dq = pre.shape[1] // h
    k = keys_pooled(up, pre, n)                                               # KeyEncoder: pool of the RoPE map
    k_low = k[0].reshape(h, dq, n, n).permute(2, 3, 0, 1).contiguous()     # [n, n, h, dq] = rearrange "(n d)"
    del k
    C = features.shape[1]
    dv = C // h
    v_all = features[0].reshape(h, dv, n, n).permute(2, 3, 0, 1)            # [n, n, h, dv]
    out = torch.empty(points_ndc.shape[0], C, dtype=torch.float32, device=features.device)
    for s in range(0, points_ndc.shape[0], chunk_points):
        e = min(s + chunk_points, points_ndc.shape[0])
        iy, ix, w = bilinear_taps(points_ndc[s:e], H, W)
        pix, inv = torch.unique((iy * W + ix).reshape(-1), return_inverse=True)  # pixels read by the taps
        py, px = pix // W, pix % W
        q_pix = rope_pixels(up, pre[0, :, py, px].T, py, px, H, W).reshape(-1, h, dq)  # QueryEncoder = identity
        attn, wi, wj = pixel_attention(q_pix, py // d, px // d, k_low, naf.upsampler.scale)
        del q_pix
        wt = w.float()[:, :, None, None]
        for c0 in range(0, dv, chunk_channels):
            c1 = min(c0 + chunk_channels, dv)
            o = apply_attention(attn, wi, wj, v_all[..., c0:c1])              # [P, h, c]
            o = (o[inv].reshape(-1, 4, h, c1 - c0) * wt).sum(1)               # [n_pts, h, c]
            for head in range(h):                                              # channel = head * dv + c
                out[s:e, head * dv + c0: head * dv + c1] = o[:, head]
    return out


def naf_full_map(naf, image, features, output_size, kernel=KERNEL, rows=None):
    """Reference: the whole NAF output map [1, C, H, W] with the plain-PyTorch attention (tests only)."""
    H, W = output_size
    ys, xs = torch.meshgrid(torch.arange(H, device=features.device), torch.arange(W, device=features.device),
                            indexing="ij")
    x = naf.image_encoder(image, output_size=(H, W))
    q, k = naf.query_encoder(x), naf.key_encoder(x, features)
    h = naf.upsampler.num_heads
    n = k.shape[-1]
    d = H // n
    dq = q.shape[1] // h
    q_pix = q[0].reshape(h * dq, -1).T.reshape(-1, h, dq)
    k_low = k[0].reshape(h, dq, n, n).permute(2, 3, 0, 1)
    C = features.shape[1]
    v_low = features[0].reshape(h, C // h, n, n).permute(2, 3, 0, 1)
    o = attend_pixels(q_pix, ys.reshape(-1) // d, xs.reshape(-1) // d, k_low, v_low, naf.upsampler.scale)
    return o.reshape(H, W, C).permute(2, 0, 1)[None]
