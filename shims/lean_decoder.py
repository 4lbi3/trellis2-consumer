"""Lower-memory inference for TRELLIS.2's sparse U-Net VAE decoders (shape and texture), same output.

At 1024 the last decoder level holds up to ~11M voxels, and the original forward keeps many full-size
temporaries alive at once: the 4x-wide ConvNeXt MLP hidden tensor twice (Linear output and SiLU
output), the block input while the upsampling block runs, the 8x-wide conv1 output next to its
upsampled copy, a repeated copy of the skip connection, two FP32 copies of the output features, the
weights of the levels already done, and the neighbour maps of the shape decoder while the texture
decoder runs. On a large object (bonsai, 10.8M output voxels) the texture decoder peaked at 8.5 GiB.

Everything here only changes when memory is allocated and freed, not what is computed (decoder
outputs verified bitwise equal, on the RTX 3060 and on the 780M, for the bonsai latents at 1024).
The one place where a kernel sees a different shape is conv1 run per child slot (below): upstream
FlexGEMM autotunes per shape, so that slice could pick a different tiling and move the last bit of an
fp16 value; with patches/flexgemm-03 every shape uses the same fixed configuration.
- ConvNeXt blocks: the row-wise MLP runs in row blocks with SiLU in place, the residual added in place;
- upsampling (C2S) blocks: the input is released once the skip branch has been upsampled, SiLU runs
  in place, and the repeated skip connection is added as a broadcast view instead of a copy;
- the output head (FP32 cast, LayerNorm, Linear) runs in row blocks;
- with weight streaming, the weights of each level are released as soon as the level is done (they
  are read again from the file on the next use, as before);
- the subdivision tensors that the shape decoder returns for the texture decoder carry no spatial
  caches (the texture decoder only reads their features), and the last level's neighbour maps are
  dropped before the output head (no convolution follows);
- mesh extraction (flexible dual grid) builds neighbour voxels only for the intersected edges, in
  blocks;
- conv1 of the upsampling blocks runs once per child slot (its output channels [k*C, (k+1)*C) are the
  features of child k), so the 8 x C-wide output never exists in full;
- the shape decoder's meshes wait in RAM while the texture decoder runs (install_pipeline);
- 1024_cascade's upsampling pass (decoder.upsample) stops the last block once its output coordinates
  are known: they depend only on the predicted subdivision, the features are never used.

Applied to inference only (torch.no_grad and not training); otherwise the original code runs.
"""
import torch
import torch.nn.functional as F

MLP_CHUNK_ELEMENTS = 1 << 27   # hidden values per MLP row block (256 MiB in fp16)
HEAD_CHUNK_ELEMENTS = 1 << 25  # output-head input values per row block (128 MiB in fp32)

_ORIG = {}


def _inference(module):
    return not module.training and not torch.is_grad_enabled()


def convnext_forward(block, x):
    """SparseConvNeXtBlock3d._forward: h = conv(x); h = norm(h); h = mlp(h); return h + x."""
    lin1, act, lin2 = block.mlp
    if (not _inference(block) or not isinstance(act, torch.nn.SiLU)
            or x.feats.shape[0] * lin1.out_features <= MLP_CHUNK_ELEMENTS):
        return _ORIG["convnext"](block, x)
    h = block.conv(x)
    h = h.replace(block.norm(h.feats))
    feats = h.feats
    rows = max(1, MLP_CHUNK_ELEMENTS // lin1.out_features)
    out = None
    for s in range(0, feats.shape[0], rows):
        y = lin2(F.silu(lin1(feats[s:s + rows]), inplace=True))
        if out is None:
            out = torch.empty((feats.shape[0], y.shape[1]), dtype=y.dtype, device=y.device)
        out[s:s + rows] = y
        del y
    h = h.replace(out)  # drops the normalized input
    del feats, out
    if h.feats.dtype != x.feats.dtype or h.feats.shape != x.feats.shape:
        return h + x
    # `h + x` (same add, same spatial-cache merge), written into the MLP output
    return h.__elemwise__(x, torch.Tensor.add_)


def c2s_forward(block, hold, subdiv=None):
    """SparseResBlockC2S3d._forward; `hold` is a one-element list with the input, so that the input
    can be freed inside the block."""
    x = hold.pop()
    if block.pred_subdiv:
        # returned to the caller (and to the texture decoder), which only reads its features: without
        # the spatial caches this level's neighbour maps can go once conv1 is done
        subdiv = _without_caches(block.to_subdiv(x))
    h = x.replace(block.norm1(x.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
    # skip branch first (it only needs x), so that x can go before the wide conv1 output exists
    x = block.updown(x, subdiv_binarized)
    if (GROUPED_CONV1 and subdiv_binarized is not None and _flex_gemm_conv()
            and h.feats.shape[0] * block.conv1.out_channels > CONV1_GROUP_ELEMENTS):
        h = _conv1_upsample_by_child(block, h, subdiv_binarized)
    else:
        h = block.conv1(h)
        h = block.updown(h, subdiv_binarized)
    h = h.replace(block.norm2(h.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    h = block.conv2(h)
    # h + skip_connection(x), where skip_connection repeats every channel of x r times
    r = h.feats.shape[1] // x.feats.shape[1]
    if (h.feats.shape[1] != x.feats.shape[1] * r or h.feats.dtype != x.feats.dtype
            or block.out_channels // (block.channels // 8) != r):
        h = h + block.skip_connection(x)
    else:
        h = h.__elemwise__(x, lambda a, b: a.view(a.shape[0], b.shape[1], r).add_(b.unsqueeze(-1)).view(a.shape))
    if block.pred_subdiv:
        return h, subdiv
    return h


GROUPED_CONV1 = True
CONV1_GROUP_ELEMENTS = 1 << 28


def _flex_gemm_conv():
    from trellis2.modules.sparse import config
    return config.CONV == "flex_gemm"


def _conv1_upsample_by_child(block, h, subdivision):
    """updown(conv1(h), subdivision) without the full 8 x C conv1 output: output channels
    [k*C, (k+1)*C) of conv1 are the features of child k, so conv1 runs once per child slot with that
    slice of its weights and only the rows of existing children are kept."""
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.sparse.conv import config as conv_config
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d
    conv, updown = block.conv1, block.updown
    f = updown.factor
    DIM = h.coords.shape[-1] - 1
    K = f ** DIM
    # SparseChannel2Spatial.forward, no-cache branch
    sub = subdivision.feats
    N_leaf = sub.sum(dim=-1)
    subidx = sub.nonzero()[:, -1]
    new_coords = h.coords.clone().detach()
    new_coords[:, 1:] *= f
    new_coords = torch.repeat_interleave(new_coords, N_leaf, dim=0, output_size=subidx.shape[0])
    for i in range(DIM):
        new_coords[:, i + 1] += subidx // f ** i % f
    idx = torch.repeat_interleave(torch.arange(h.coords.shape[0], device=h.device), N_leaf, dim=0,
                                  output_size=subidx.shape[0])
    # sparse_conv3d_forward with a slice of the output channels
    flex_gemm.ops.spconv.set_algorithm(conv_config.FLEX_GEMM_ALGO)
    flex_gemm.ops.spconv.set_hashmap_ratio(conv_config.FLEX_GEMM_HASHMAP_RATIO)
    Co, Kd, Kh, Kw, Ci = conv.weight.shape
    C = Co // K
    key = f'SubMConv3d_neighbor_cache_{Kw}x{Kh}x{Kd}_dilation{conv.dilation}'
    shape = torch.Size([*h.shape, *h.spatial_shape])
    out = None
    for k in range(K):
        rows = (subidx == k).nonzero().squeeze(1)
        cache = h.get_spatial_cache(key)
        y, cache_ = sparse_submanifold_conv3d(h.feats, h.coords, shape, conv.weight[k * C:(k + 1) * C],
                                              None if conv.bias is None else conv.bias[k * C:(k + 1) * C],
                                              cache, conv.dilation)
        if cache is None:
            h.register_spatial_cache(key, cache_)
        if out is None:
            out = torch.empty((subidx.shape[0], C), dtype=y.dtype, device=y.device)
        out[rows] = y[idx[rows]]
        del y, rows
    res = SparseTensor(out, new_coords, None if h._shape is None else torch.Size([h._shape[0], Co // K]))
    res._scale = tuple([s / f for s in h._scale])
    return res


def _head(decoder, h, dtype):
    """h.type(dtype) -> layer_norm -> output_layer, in row blocks."""
    feats = h.feats
    lin = decoder.output_layer
    rows = max(1, HEAD_CHUNK_ELEMENTS // feats.shape[1])
    out = None
    for s in range(0, feats.shape[0], rows):
        y = feats[s:s + rows].type(dtype)
        y = F.layer_norm(y, y.shape[-1:])
        y = F.linear(y, lin.weight, lin.bias)
        if out is None:
            out = torch.empty((feats.shape[0], y.shape[1]), dtype=y.dtype, device=y.device)
        out[s:s + rows] = y
        del y
    del feats
    return h.replace(out)


def _without_caches(t):
    t = t.replace(t.feats)
    t._spatial_cache = {}
    return t


PROFILE_MARKS = []   # with TRELLIS_DECODE_PROFILE=1: (mark, GPU peak since the previous mark, GiB)


def _profile_mark(name):
    import os
    if os.environ.get("TRELLIS_DECODE_PROFILE") == "1":
        PROFILE_MARKS.append((name, round(torch.cuda.max_memory_allocated() / 2**30, 3)))
        torch.cuda.reset_peak_memory_stats()


MIN_GEMM_ROWS = 16384


def _linear_min_rows(input, weight, bias=None):
    """F.linear with at least MIN_GEMM_ROWS rows (zero-padded, then sliced back). Used inside the
    decoder tiles (tiled_decoder.py): cuBLAS picks another kernel below ~8k rows for some of the
    decoder's shapes (on the RTX 3060: 1024->256 and 2048->512 at 4096 rows, 512->8 at 4097), which
    changes the last bits of a row; padded, a tile's rows get the bits of the large row counts that
    the whole-object decoder uses at these levels (tests/tiling/gemm_pad_sweep.py). The whole-object
    code is not padded, so its output stays as before."""
    m = input.shape[0] if input.ndim == 2 else 0
    if 0 < m < MIN_GEMM_ROWS:
        padded = input.new_zeros((MIN_GEMM_ROWS, input.shape[1]))
        padded[:m] = input
        return _ORIG["linear"](padded, weight, bias)[:m]
    return _ORIG["linear"](input, weight, bias)


class _RowInvariantLinear:
    def __enter__(self):
        F.linear = _linear_min_rows

    def __exit__(self, *exc):
        F.linear = _ORIG["linear"]


def decoder_forward(self, x, guide_subs=None, return_subs=False):
    """SparseUnetVaeDecoder.forward for inference."""
    if not _inference(self):
        return _ORIG["decoder"](self, x, guide_subs=guide_subs, return_subs=return_subs)
    return _decoder_forward(self, x, guide_subs, return_subs)


def _decoder_forward(self, x, guide_subs, return_subs):
    assert guide_subs is None or self.pred_subdiv == False, "Only decoders with pred_subdiv=False can be used with guide_subs"
    assert return_subs == False or self.pred_subdiv == True, "Only decoders with pred_subdiv=True can be used with return_subs"
    streamed = getattr(self, "_streamed_module", None)
    h = self.from_latent(x)
    h = h.type(self.dtype)
    subs = []
    import tiled_decoder
    L = len(self.blocks)
    T, j0 = tiled_decoder.tile_start(self)  # from there on, decoded tile by tile when the object is large
    for i, res in enumerate(self.blocks):
        for j, block in enumerate(res):
            if i == T and j == j0:
                _profile_mark(f"level{i}_block{j}")
                hold = [h]
                del h
                tiled = _tiled_rest(self, hold, x, T, j0, guide_subs)
                if tiled is None:
                    h = hold.pop()
                else:
                    out, tsubs = tiled
                    if streamed is not None:
                        for k in range(T, L):
                            streamed.release(f"blocks.{k}.")
                    if return_subs:
                        return out, subs + tsubs
                    return out
            if i < len(self.blocks) - 1 and j == len(res) - 1:
                hold = [h]
                del h
                if self.pred_subdiv:
                    h, sub = c2s_forward(block, hold)
                    subs.append(sub)
                    del sub
                else:
                    h = c2s_forward(block, hold, guide_subs[i] if guide_subs is not None else None)
            else:
                h = block(h)
        if streamed is not None:
            streamed.release(f"blocks.{i}.")
        _profile_mark(f"level{i}")
    # no convolution follows: the neighbour maps of the last level (1.2 GiB at 11M voxels) are dead,
    # and the pipeline clears the output's caches anyway
    h._spatial_cache = {}
    h = _head(self, h, x.dtype)
    if return_subs:
        return h, subs
    return h


def _tiled_rest(self, hold, x, T, j0, guide_subs):
    """Decode from block j0 of level T on, tile by tile (shims/tiled_decoder.py), when the object is
    large. `hold` is a one-element list with the level-T tensor, so that the tiled decoder can free it
    once the tiles are done. Returns (output, subdivisions of levels T..) or None to go on with the
    whole object."""
    import tiled_decoder as td
    mode = td.mode()
    if T < 0 or mode == "off" or (not self.pred_subdiv and guide_subs is None):
        return None
    h = hold[0]
    budget = td.tile_voxels()
    est = h.coords.shape[0] * 4 ** (len(self.blocks) - 1 - T)
    if mode != "force" and est <= budget:
        return None
    subs_T = None
    if self.pred_subdiv and j0 == len(self.blocks[T]) - 1:
        # on the whole level, as in c2s_forward
        subs_T = _without_caches(self.blocks[T][-1].to_subdiv(h))
    # the level-T neighbour maps are dead: each tile builds its own
    h._spatial_cache = {}
    del h
    return td.decode_tiles(self, hold, T, j0, guide_subs, subs_T, x.dtype, budget)


def decoder_upsample(self, x, upsample_times):
    """SparseUnetVaeDecoder.upsample (1024_cascade: the coordinates after `upsample_times` levels).

    Only the coordinates of the last upsampling block's output are used, and they depend only on its
    input coordinates and predicted subdivision, so that block stops there (no conv1/conv2 on the
    largest level); the levels before it run as in decoder_forward."""
    if not _inference(self) or not self.pred_subdiv:
        return _ORIG["upsample"](self, x, upsample_times)
    streamed = getattr(self, "_streamed_module", None)
    h = self.from_latent(x)
    h = h.type(self.dtype)
    for i, res in enumerate(self.blocks):
        if i == upsample_times:
            return h.coords
        for j, block in enumerate(res):
            if i < len(self.blocks) - 1 and j == len(res) - 1:
                if i == upsample_times - 1:
                    subdiv = block.to_subdiv(h)
                    return block.updown(h, subdiv.replace(subdiv.feats > 0)).coords
                hold = [h]
                del h
                h, _ = c2s_forward(block, hold)
            else:
                h = block(h)
        if streamed is not None:
            streamed.release(f"blocks.{i}.")
    return _ORIG["upsample"](self, x, upsample_times)  # unreachable for upsample_times < len(blocks)


MESH_CHUNK_VOXELS = 1 << 19   # voxels per block of mesh extraction (up to 3 quads each)


def fdg_to_mesh(coords, dual_vertices, intersected_flag, split_weight, aabb, voxel_size=None, grid_size=None,
                train=False):
    """o_voxel flexible_dual_grid_to_mesh, inference path (split weights given): the per-edge neighbour
    voxels are built only for the intersected edges, which are taken MESH_CHUNK_VOXELS voxels at a
    time, in the original order; the triangles are counted in a first pass and written into their final
    tensor in a second one (no concatenation of blocks). The original builds N x 3 x 4 x 3 int32
    neighbour coordinates for every voxel (1.6 GiB at 11M voxels) and keeps every temporary alive to
    the end."""
    import numpy as np
    from o_voxel.convert import flexible_dual_grid as fdg
    if (train or split_weight is None or voxel_size is not None or not isinstance(grid_size, int)
            or not isinstance(aabb, (list, tuple)) or coords.shape[0] == 0):
        return _ORIG["fdg"](coords, dual_vertices, intersected_flag, split_weight, aabb, voxel_size=voxel_size,
                            grid_size=grid_size, train=train)
    orig = _ORIG["fdg"]
    dev = coords.device
    if not hasattr(orig, "edge_neighbor_voxel_offset"):
        orig.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=dev).unsqueeze(0)
    if not hasattr(orig, "quad_split_1"):
        orig.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=dev)
    if not hasattr(orig, "quad_split_2"):
        orig.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=dev)
    offset = orig.edge_neighbor_voxel_offset[0]                                       # (3, 4, 3)
    aabb = torch.tensor(np.array(aabb), dtype=torch.float32, device=dev)
    grid_size = torch.tensor(np.array([grid_size] * 3), dtype=torch.int32, device=dev)
    voxel_size = (aabb[1] - aabb[0]) / grid_size
    N = dual_vertices.shape[0]
    hashmap = fdg._init_hashmap(grid_size, 2 * N, device=dev)
    fdg._C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
                                             *grid_size.tolist())
    lookup_size = grid_size.tolist()

    def quads():
        """Quads of the intersected edges, in blocks, in the order of intersected_flag.nonzero()."""
        for v0 in range(0, intersected_flag.shape[0], MESH_CHUNK_VOXELS):
            edges = intersected_flag[v0:v0 + MESH_CHUNK_VOXELS].nonzero()      # (m, 2): voxel, axis
            edges[:, 0] += v0
            voxel, axis = edges.unbind(1)
            connected_voxel = coords[voxel].reshape(-1, 1, 3) + offset[axis]  # (m, 4, 3)
            m = connected_voxel.shape[0]
            key = torch.cat([torch.zeros((m * 4, 1), dtype=torch.int, device=dev), connected_voxel.reshape(-1, 3)], dim=1)
            del edges, voxel, axis, connected_voxel
            idx = fdg._C.hashmap_lookup_3d_cuda(*hashmap, key, *lookup_size).reshape(m, 4).int()
            del key
            yield idx[(idx != 0xffffffff).all(dim=1)].int()
            del idx

    # two passes (count, then fill) so that the triangles are written into their final tensor
    n_quads = sum(q.shape[0] for q in quads())
    triangles = torch.empty((2 * n_quads, 3), dtype=torch.int32, device=dev)
    t0 = 0
    for quad_indices in quads():
        w = split_weight[quad_indices]
        n = 2 * quad_indices.shape[0]
        triangles[t0:t0 + n] = torch.where(w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3],
                                           quad_indices[:, orig.quad_split_1],
                                           quad_indices[:, orig.quad_split_2]).reshape(-1, 3)
        t0 += n
        del w, quad_indices
    assert t0 == triangles.shape[0]
    hashmap = None
    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
    return mesh_vertices, triangles


def fdg_decoder_forward(self, x, gt_intersected=None, **kwargs):
    """FlexiDualGridVaeDecoder.forward, inference with one object: as the original, but the decoder
    output is released once the vertex offsets, intersection flags and split weights are taken from it
    (the same expressions), before the mesh is extracted."""
    if not _inference(self) or x.shape[0] != 1:
        return _ORIG["fdg_forward"](self, x, gt_intersected=gt_intersected, **kwargs)
    from trellis2.models.sc_vaes import sparse_unet_vae as m
    from trellis2.models.sc_vaes import fdg_vae
    from trellis2.representations import Mesh
    decoded = m.SparseUnetVaeDecoder.forward(self, x, **kwargs)
    out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
    del decoded
    h = out_list[0]
    out_list[0] = None
    vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
    intersected = h.replace(h.feats[..., 3:6] > 0)
    quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
    del h
    coords = vertices.coords[:, 1:]
    v, i, q = vertices.feats, intersected.feats, quad_lerp.feats
    del vertices, intersected, quad_lerp
    mesh = [Mesh(*fdg_vae.flexible_dual_grid_to_mesh(
        coords, v, i, q,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        grid_size=self.resolution,
        train=False
    ))]
    out_list[0] = mesh
    return out_list[0] if len(out_list) == 1 else tuple(out_list)


def install_pipeline(pipe):
    """While the texture decoder runs inside decode_latent, keep the shape decoder's meshes in RAM
    (an exact copy, moved back right after; 0.4 GiB of GPU memory at 22M faces)."""
    if getattr(pipe, "_lean_decode", False):
        return
    pipe._lean_decode = True
    orig_latent, orig_shape, orig_tex = pipe.decode_latent, pipe.decode_shape_slat, pipe.decode_tex_slat
    state = {}

    def decode_latent(*args, **kwargs):
        state["active"] = True
        try:
            return orig_latent(*args, **kwargs)
        finally:
            for m, device in state.pop("meshes", []):
                m.vertices, m.faces = m.vertices.to(device), m.faces.to(device)
            state.clear()

    def decode_shape_slat(*args, **kwargs):
        meshes, subs = orig_shape(*args, **kwargs)
        if state.get("active") and pipe.low_vram:
            state["meshes"] = []
            for m in meshes:
                state["meshes"].append((m, m.vertices.device))
                m.vertices, m.faces = m.vertices.cpu(), m.faces.cpu()
        return meshes, subs

    def decode_tex_slat(*args, **kwargs):
        ret = orig_tex(*args, **kwargs)
        for m, device in state.pop("meshes", []):
            m.vertices, m.faces = m.vertices.to(device), m.faces.to(device)
        return ret

    pipe.decode_latent, pipe.decode_shape_slat, pipe.decode_tex_slat = decode_latent, decode_shape_slat, decode_tex_slat


def install():
    from trellis2.models.sc_vaes import sparse_unet_vae as m
    if "decoder" in _ORIG:
        return
    from trellis2.models.sc_vaes import fdg_vae
    _ORIG["convnext"] = m.SparseConvNeXtBlock3d._forward
    _ORIG["decoder"] = m.SparseUnetVaeDecoder.forward
    _ORIG["upsample"] = m.SparseUnetVaeDecoder.upsample
    _ORIG["fdg"] = fdg_vae.flexible_dual_grid_to_mesh
    _ORIG["linear"] = F.linear
    _ORIG["fdg_forward"] = fdg_vae.FlexiDualGridVaeDecoder.forward
    fdg_vae.FlexiDualGridVaeDecoder.forward = fdg_decoder_forward
    m.SparseConvNeXtBlock3d._forward = convnext_forward
    m.SparseUnetVaeDecoder.forward = decoder_forward
    m.SparseUnetVaeDecoder.upsample = decoder_upsample
    fdg_vae.flexible_dual_grid_to_mesh = fdg_to_mesh


def uninstall():
    from trellis2.models.sc_vaes import sparse_unet_vae as m
    if "decoder" in _ORIG:
        m.SparseConvNeXtBlock3d._forward = _ORIG.pop("convnext")
        m.SparseUnetVaeDecoder.forward = _ORIG.pop("decoder")
        m.SparseUnetVaeDecoder.upsample = _ORIG.pop("upsample")
        from trellis2.models.sc_vaes import fdg_vae
        fdg_vae.flexible_dual_grid_to_mesh = _ORIG.pop("fdg")
        F.linear = _ORIG.pop("linear")
        fdg_vae.FlexiDualGridVaeDecoder.forward = _ORIG.pop("fdg_forward")
