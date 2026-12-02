"""Spatially tiled inference for TRELLIS.2's sparse U-Net VAE decoders (shape and texture), same output.

The decoders are local: every block is a per-voxel operation (LayerNorm over the channels, Linear, SiLU,
channel-to-spatial upsampling of a voxel into its children) or a 3x3x3 submanifold convolution. There
is no attention, no normalization over the voxel set and no global statistic. So the features of a
voxel only depend on the voxels within a fixed distance of it (the receptive field of the remaining
convolutions), and the last levels, where memory grows with the object, can be decoded region by
region:

- the first levels run on the whole object, as before (lean_decoder.decoder_forward), up to the
  upsampling block of level T = len(blocks) - 3 (the 256^3 level at 1024);
- from there each tile takes a cube of level-T voxels (its core) plus a border (halo) as wide as the
  receptive field of the remaining blocks, runs the remaining blocks, and keeps only the voxels that
  descend from its core. The working set is cropped after every upsampling to the border that the
  remaining blocks still need (7 voxels at 512^3, 1 at 1024^3), so the overhead is a thin shell;
- every voxel descends from exactly one core, and descendants of a voxel stay inside its cube, so the
  kept voxels of the tiles partition the output;
- the output order of the decoder is the order in which the upsampling creates children: parents in
  order, children by slot. A tile keeps its voxels in that relative order, so each kept voxel's global
  row is (start of its parent's children) + (its rank among them). The starts are prefix sums of the
  child counts. In the texture decoder every subdivision is given, so a tile writes its output rows in
  place; in the shape decoder the subdivisions of the later levels are predicted inside the tiles, so
  the tiles record (parent, rank, slot) and the rows are resolved once all tiles are done.

Exactness (tests/tiling/decode_check.py compares with the whole-object decoder bit for bit). The
subdivision logits of level T are computed on the whole level, as before. Inside a tile the same
kernels run on fewer rows, and two of them pick their algorithm by row count:
- FlexGEMM's sparse convolution sums each output row over its neighbours in a fixed kernel-offset
  order, but its split-K variant (the default) splits that sum by an amount upstream autotunes per row
  count; inside the tiles split-K is turned off (masked_implicit_gemm: the kernel the whole-object run
  uses at these sizes). patches/flexgemm-03 fixes the split to 1 everywhere, so this is now a guard
  that keeps tiles exact if the split ever depends on the row count again;
- cuBLAS picks another GEMM kernel below ~8k rows for some decoder shapes; inside the tiles every
  Linear runs on at least lean_decoder.MIN_GEMM_ROWS rows (zero-padded), which gives the bits of the
  large row counts (tests/tiling/gemm_pad_sweep.py, RTX 3060 and Radeon 780M).
LayerNorm, SiLU and the residual additions are per row.

Starting the tiles earlier (TRELLIS_DECODE_TILE_FROM="-3:0": inside the ConvNeXt blocks of level T, or
"-4:up") lowers the whole-object part further, for a wider halo to recompute (13 voxels at level T).

Controls: TRELLIS_DECODE_TILES = "auto" (default: tile when the estimated last-level voxel count is
above the tile size), "off" (whole-object decoding, the previous behavior) or "force" (always tile,
for tests). The tile size (estimated last-level voxels) follows the usable GPU memory (tile_voxels;
250k-2M), or TRELLIS_DECODE_TILE_VOXELS.
"""
import os

import torch
import torch.nn.functional as F

# Tile size from the GPU memory this process can still use (tile_voxels). Measured on bonsai at 1024
# (RTX 3060): the decoders' peak grows by ~300 bytes per last-level voxel of the largest tile on top of
# ~1.3 GiB (the whole-object levels, the outputs and the allocator's slack); 2M voxels per tile was the
# fastest size measured (decoder peak 1.9 GiB), smaller tiles cost time (100k: 2x).
MAX_TILE_VOXELS = 2_000_000
MIN_TILE_VOXELS = 250_000
BYTES_PER_TILE_VOXEL = 300
FIXED_GIB = 2.0
MIN_TILE = 8          # smallest tile edge, in level-T voxels (the halo is ~5)

STATS = []            # per decode: dict with tile count, voxels, halo overhead (for reports and tests)
PROFILE = os.environ.get("TRELLIS_DECODE_PROFILE") == "1"   # per-phase GPU peaks (resets the peak counter)


def _phase(stat, name):
    """With PROFILE: record the allocator peak since the previous phase mark under `name`."""
    if PROFILE:
        stat.setdefault("peaks_gib", {})[name] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        torch.cuda.reset_peak_memory_stats()


def mode():
    return os.environ.get("TRELLIS_DECODE_TILES", "auto").strip().lower()


def usable_gib():
    """GPU memory this process can still allocate: its allocator cap (set_per_process_memory_fraction:
    engine.py on WSL2/Windows, the 6 GB emulation) or what the device has free plus what PyTorch already
    holds, whichever is smaller, minus what is allocated."""
    if not torch.cuda.is_available():
        return 0.0
    total = torch.cuda.get_device_properties(0).total_memory
    cap = torch.cuda.get_per_process_memory_fraction() * total
    free, _ = torch.cuda.mem_get_info()
    usable = min(cap, free + torch.cuda.memory_reserved())
    return max(0.0, (usable - torch.cuda.memory_allocated()) / 2**30)


def tile_voxels():
    """Estimated last-level voxels per tile: TRELLIS_DECODE_TILE_VOXELS, or from the usable GPU memory
    (between MIN_TILE_VOXELS and MAX_TILE_VOXELS)."""
    v = os.environ.get("TRELLIS_DECODE_TILE_VOXELS")
    if v:
        return int(float(v))
    n = int((usable_gib() - FIXED_GIB) * 2**30 / BYTES_PER_TILE_VOXEL)
    return max(MIN_TILE_VOXELS, min(MAX_TILE_VOXELS, n))


def _is_up(decoder, i, j):
    return i < len(decoder.blocks) - 1 and j == len(decoder.blocks[i]) - 1


def tile_start(decoder):
    """(level, block) where tiling starts. Default: the upsampling block of level len(blocks) - 3.
    TRELLIS_DECODE_TILE_FROM="level:block" (block "up" = the upsampling block) overrides it."""
    L = len(decoder.blocks)
    spec = os.environ.get("TRELLIS_DECODE_TILE_FROM", "")
    if spec:
        lv, bl = spec.split(":")
        T = int(lv) if int(lv) >= 0 else L + int(lv)
        j0 = len(decoder.blocks[T]) - 1 if bl == "up" else int(bl)
        return T, j0
    T = L - 3
    return T, len(decoder.blocks[T]) - 1


def halo_plan(decoder, T, j0):
    """Borders (in voxels of each level) that the blocks from block j0 of level T on
    need, walking back from the output: a 3x3x3 convolution adds 1; an upsampling block needs r + 1
    at the fine level before its conv2, ceil((r + 1) / 2) at its input level, + 1 for its conv1."""
    L = len(decoder.blocks)
    before_up, after_up = {}, {}
    r = 0
    for i in range(L - 1, T - 1, -1):
        res = decoder.blocks[i]
        for j in range(len(res) - 1, -1, -1):
            if i == T and j < j0:
                break
            if _is_up(decoder, i, j):
                after_up[i] = r + 1
                r = -(-(r + 1) // 2) + 1
                before_up[i] = r
            else:
                r += 1
    return r, before_up, after_up


def _dist(coords, lo, hi):
    """Chebyshev distance of each voxel (coords[:, 1:]) to the box [lo, hi)."""
    c = coords[:, 1:]
    return torch.maximum((lo - c).clamp_min(0), (c - (hi - 1)).clamp_min(0)).amax(dim=1)


def _subset(h, idx):
    from trellis2.modules.sparse import SparseTensor
    out = SparseTensor(h.feats[idx], h.coords[idx], h._shape)
    out._scale = h._scale
    return out


def _excl_cumsum(n):
    out = torch.zeros(n.shape[0] + 1, dtype=torch.int64, device=n.device)
    torch.cumsum(n, dim=0, out=out[1:])
    return out


def plan_tiles(coords, R, budget_vox, growth):
    """Octree split of the level-T bounding cube until each tile's estimated last-level voxel count
    (level-T voxels within the core box grown by a small margin, times `growth`) fits the budget.
    Returns a list of (lo, hi) int tensors; only boxes with voxels are kept."""
    c = coords[:, 1:]
    dev = c.device
    lo0 = c.amin(dim=0)
    size = int((c.amax(dim=0) - lo0).max().item()) + 1
    size = 1 << max(0, (size - 1).bit_length())
    margin = 2
    boxes, todo = [], [(lo0, size)]
    while todo:
        lo, s = todo.pop()
        hi = lo + s
        inside = _dist(coords, lo, hi) == 0
        n_core = int(inside.sum().item())
        if n_core == 0:
            continue
        est = int((_dist(coords, lo, hi) <= margin).sum().item()) * growth
        if est <= budget_vox or s <= MIN_TILE:
            boxes.append((lo.clone(), hi.clone()))
            continue
        h = s // 2
        for dx in (0, h):
            for dy in (0, h):
                for dz in (0, h):
                    todo.append((lo + torch.tensor([dx, dy, dz], device=dev, dtype=lo.dtype), h))
    # stable order: by box corner (the output does not depend on it)
    boxes.sort(key=lambda b: tuple(b[0].tolist()))
    return boxes


class _NoSplitK:
    """Turn off FlexGEMM's split-K inside the tiles (upstream autotunes its split count per row count)."""

    def __enter__(self):
        from trellis2.modules.sparse.conv import config
        self.config, self.algo = config, config.FLEX_GEMM_ALGO
        if self.algo.endswith("_splitk"):
            config.FLEX_GEMM_ALGO = self.algo[:-len("_splitk")]

    def __exit__(self, *exc):
        self.config.FLEX_GEMM_ALGO = self.algo


def _c2s_tile(block, x, subdiv_bool, lo, hi, R):
    """SparseResBlockC2S3d on a tile (as lean_decoder.c2s_forward with conv1 per child slot), keeping
    only the children within R of the fine box [lo, hi). Returns (h, parent row, rank among the
    parent's children, child slot)."""
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.sparse.conv import config as conv_config
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    h = x.replace(block.norm1(x.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    updown, conv = block.updown, block.conv1
    f = updown.factor
    DIM = x.coords.shape[-1] - 1
    K = f ** DIM
    sub = subdiv_bool
    N_leaf = sub.sum(dim=-1)
    subidx = sub.nonzero()[:, -1]
    M = subidx.shape[0]
    parent = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.device), N_leaf, dim=0, output_size=M)
    rank = torch.arange(M, device=x.device) - torch.repeat_interleave(_excl_cumsum(N_leaf)[:-1], N_leaf, dim=0,
                                                                         output_size=M)
    new_coords = x.coords[parent]
    new_coords[:, 1:] *= f
    for i in range(DIM):
        new_coords[:, i + 1] += (subidx // f ** i % f).int()
    keep = (_dist(new_coords, lo, hi) <= R).nonzero().squeeze(1)
    parent, subidx, rank, new_coords = parent[keep], subidx[keep], rank[keep], new_coords[keep]
    del keep, N_leaf, sub
    # conv1, one child slot at a time (output channels [k*C, (k+1)*C) are the features of child k)
    flex_gemm.ops.spconv.set_algorithm(conv_config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(conv_config.FLEX_GEMM_HASHMAP_RATIO)
    Co, Kd, Kh, Kw, Ci = conv.weight.shape
    C = Co // K
    key = f'SubMConv3d_neighbor_cache_{Kw}x{Kh}x{Kd}_dilation{conv.dilation}'
    shape = torch.Size([*h.shape, *h.spatial_shape])
    out = torch.empty((subidx.shape[0], C), dtype=h.feats.dtype, device=h.device)
    for k in range(K):
        rows = (subidx == k).nonzero().squeeze(1)
        if rows.numel() == 0:
            continue
        cache = h.get_spatial_cache(key)
        y, cache_ = sparse_submanifold_conv3d(h.feats, h.coords, shape, conv.weight[k * C:(k + 1) * C],
                                              None if conv.bias is None else conv.bias[k * C:(k + 1) * C],
                                              cache, conv.dilation)
        if cache is None:
            h.register_spatial_cache(key, cache_)
        out[rows] = y[parent[rows]]
        del y, rows
    del h
    hn = SparseTensor(out, new_coords, None if x._shape is None else torch.Size([x._shape[0], Co // K]))
    hn._scale = tuple([s / f for s in x._scale])
    del out
    # skip branch: the channel-to-spatial rearrangement of x, repeated r times per channel
    xs = x.feats.reshape(x.feats.shape[0] * K, -1)[parent * K + subidx]
    hn = hn.replace(block.norm2(hn.feats))
    hn = hn.replace(F.silu(hn.feats, inplace=True))
    hn = block.conv2(hn)
    a = hn.feats
    r = a.shape[1] // xs.shape[1]
    if a.shape[1] != xs.shape[1] * r or a.dtype != xs.dtype or block.out_channels // (block.channels // 8) != r:
        hn = hn.replace(a + xs.repeat_interleave(r, dim=1))
    else:
        a.view(a.shape[0], xs.shape[1], r).add_(xs.unsqueeze(-1))
    del a, xs
    return hn, parent, rank, subidx


def decode_tiles(decoder, hold, T, j0, guide_subs, subs_T, x_dtype, budget_vox):
    """Blocks from block j0 of level T on, tile by tile. hold: one-element list with the whole level-T
    tensor (input of that block), released once the tiles are done. subs_T: subdivision logits of level T computed on the whole level (shape decoder starting
    at the upsampling block) or None (computed in the tiles, or given by guide_subs). Returns (output SparseTensor, list of subdivision tensors for levels T..L-2
    (shape decoder) or None)."""
    from trellis2.modules.sparse import SparseTensor
    from lean_decoder import _head, _without_caches, _RowInvariantLinear
    hT = hold[0]
    L = len(decoder.blocks)
    pred = decoder.pred_subdiv
    R0, before_up, after_up = halo_plan(decoder, T, j0)
    growth = 4 ** (L - 1 - T)
    boxes = plan_tiles(hT.coords, R0, budget_vox, growth)
    dev = hT.device
    subs_given = {}
    for i in range(T, L - 1):
        if pred:
            subs_given[i] = subs_T.feats if i == T and subs_T is not None else None
        else:
            subs_given[i] = guide_subs[i].feats
    offsets = {i: _excl_cumsum((s > 0).sum(dim=-1)) for i, s in subs_given.items() if s is not None}
    records = []
    direct = None   # texture decoder: output written in place
    stat = {"tiles": len(boxes), "tile_voxels": budget_vox, "usable_gib": round(usable_gib(), 2), "start": [T, j0], "level_T_voxels": int(hT.coords.shape[0]), "halo": R0,
            "processed_last_level": 0, "kept_last_level": 0, "max_tile_last_level": 0}
    _phase(stat, "whole_levels")
    with _NoSplitK(), _RowInvariantLinear():
        for lo, hi in boxes:
            rec = {"core": {}, "par": {}, "rank": {}, "sub": {}, "subc": {}}
            idx = (_dist(hT.coords, lo, hi) <= R0).nonzero().squeeze(1)
            h = _subset(hT, idx)
            g = idx                      # global rows at level T (known)
            for i in range(T, L):
                s = 1 << (i - T)
                blo, bhi = lo * s, hi * s
                for j, block in enumerate(decoder.blocks[i]):
                    if i == T and j < j0:
                        continue
                    if not _is_up(decoder, i, j):
                        h = block(h)
                        continue
                    d = _dist(h.coords, blo, bhi)
                    if bool((d > before_up[i]).any()):
                        k = (d <= before_up[i]).nonzero().squeeze(1)
                        h = _subset(h, k)
                        if g is not None:
                            g = g[k]
                        d = d[k]
                    core = (d == 0)
                    corepos = torch.cumsum(core, dim=0) - 1
                    if i == T:
                        rec["core"][i] = g[core]
                    if subs_given[i] is not None:
                        logits = None
                        sub = subs_given[i][g] > 0
                    else:
                        logits = block.to_subdiv(h).feats
                        rec["sub"][i] = logits[core]
                        rec["subc"][i] = h.coords[core]
                        sub = logits > 0
                        del logits
                    del d
                    h, parent, rank, slot = _c2s_tile(block, h, sub, blo * 2, bhi * 2, after_up[i])
                    del sub
                    ccore = _dist(h.coords, blo * 2, bhi * 2) == 0
                    rec["par"][i + 1] = corepos[parent[ccore]].int()
                    rec["rank"][i + 1] = rank[ccore].to(torch.uint8)
                    if i + 1 == L - 1:
                        # the output coordinates follow from the parent's and the slot
                        rec["slot"] = slot[ccore].to(torch.uint8)
                    del slot
                    # texture decoder: every subdivision is given, so the global rows of the
                    # children are known here (and the output is written in place)
                    if not pred:
                        g = offsets[i][g[parent]] + rank
                    else:
                        g = None
                    del parent, rank, ccore, corepos, core
            # last level: keep the core, then the output head (no convolution follows)
            d = _dist(h.coords, lo * (1 << (L - 1 - T)), hi * (1 << (L - 1 - T)))
            core = (d == 0).nonzero().squeeze(1)
            stat["processed_last_level"] += int(h.coords.shape[0])
            stat["max_tile_last_level"] = max(stat["max_tile_last_level"], int(h.coords.shape[0]))
            h = _subset(h, core)
            stat["kept_last_level"] += int(core.shape[0])
            if g is not None:
                g = g[core]
            del d, core
            h._spatial_cache = {}
            h = _head(decoder, h, x_dtype)
            out_shape, out_scale = h._shape, h._scale
            if pred:
                rec["out"] = h.feats
                records.append(rec)
            else:
                if direct is None:
                    n_out = int(offsets[L - 2][-1].item())
                    direct = (torch.empty((n_out, h.feats.shape[1]), dtype=h.feats.dtype, device=dev),
                              torch.empty((n_out, h.coords.shape[1]), dtype=h.coords.dtype, device=dev))
                    written = 0
                direct[0][g] = h.feats
                direct[1][g] = h.coords
                written += int(g.shape[0])
            del h, g
    hold.clear()
    del hT
    STATS.append(stat)
    _phase(stat, "tiles")

    if not pred:
        assert written == direct[0].shape[0], f"tiles cover {written} of {direct[0].shape[0]} output voxels"
        _phase(stat, "assemble")
        res = SparseTensor(*direct, out_shape)
        res._scale = out_scale
        return res, None

    # shape decoder: resolve the global rows level by level
    sub_full = {}
    G = [r["core"][T] for r in records]
    for i in range(T, L - 1):
        if subs_given[i] is not None:
            sub_feats = subs_given[i]
        else:
            n = sum(r["sub"][i].shape[0] for r in records)
            sub_feats = torch.empty((n, records[0]["sub"][i].shape[1]), dtype=records[0]["sub"][i].dtype, device=dev)
            sub_coords = torch.empty((n, records[0]["subc"][i].shape[1]), dtype=records[0]["subc"][i].dtype, device=dev)
            for r, gi in zip(records, G):
                sub_feats[gi] = r["sub"].pop(i)
                sub_coords[gi] = r["subc"].pop(i)
            sub_full[i] = (sub_feats, sub_coords)
        n_leaf = (sub_feats > 0).sum(dim=-1)
        off = _excl_cumsum(n_leaf)
        parents = [gi[r["par"].pop(i + 1).long()] for r, gi in zip(records, G)]
        G = [off[p] + r["rank"].pop(i + 1).long() for r, p in zip(records, parents)]
        n_next = int(off[-1].item())
        del n_leaf, off
        if i < L - 2:
            del parents
    parent_coords = sub_full[L - 2][1] if (L - 2) in sub_full else subs_T.coords
    n = sum(r["out"].shape[0] for r in records)
    assert n == n_next, f"tiles cover {n} of {n_next} output voxels"
    out = torch.empty((n, records[0]["out"].shape[1]), dtype=records[0]["out"].dtype, device=dev)
    coords = torch.empty((n, parent_coords.shape[1]), dtype=parent_coords.dtype, device=dev)
    for r, gi, p in zip(records, G, parents):
        out[gi] = r.pop("out")
        # as SparseChannel2Spatial: parent coordinates * 2 + the slot's offset on each axis
        c = parent_coords[p]
        c[:, 1:] *= 2
        slot = r.pop("slot").long()
        for a in range(c.shape[1] - 1):
            c[:, a + 1] += (slot // 2 ** a % 2).int()
        coords[gi] = c
        del c, slot
    del records, G, parents
    _phase(stat, "assemble")
    res = SparseTensor(out, coords, out_shape)
    res._scale = out_scale
    subs = None
    if pred:
        subs = [subs_T] if subs_T is not None else []
        for i in range(T + (subs_T is not None), L - 1):
            feats, c = sub_full[i]
            t = SparseTensor(feats, c, torch.Size([out_shape[0], feats.shape[1]]))
            t._scale = tuple(s * (1 << (L - 1 - i)) for s in out_scale)
            subs.append(_without_caches(t))
    return res, subs
