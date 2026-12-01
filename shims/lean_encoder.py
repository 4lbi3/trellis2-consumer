"""Lean inference for TRELLIS.2's shape encoder (FlexiDualGridVaeEncoder), used by the texture stage on external
meshes (stages/trellis2.py). Same values as the original forward, bit for bit; lower GPU peak.

The original encoder keeps everything it ever computed: SparseSpatial2Channel hands the same spatial-cache dict to
the downsampled tensor, so the neighbour maps and downsampling maps of every level (the full-resolution ones are
the largest) stay alive until the latent itself is dropped, and each block keeps its input alive while it computes
its output. Here, in inference only:
- the input features are built and the raw inputs released before the first layer;
- the downsampling block computes its skip branch straight from the fine voxels (the same means, without the
  zero-padded 8-children copy of its input), then normalizes and activates its input in place (one copy of the
  full-resolution features instead of two), drops it before the coarse level's convolution and adds the skip in place;
- after each downsampling the new level starts with an empty spatial cache (only maps of that level get built);
- streamed weights of a level are released as soon as the level is done (shims/streaming_models.py).
The ConvNeXt blocks use the lean forward of shims/lean_decoder.py (installed for the decoders already).
Nothing is installed globally: `encode()` is called explicitly.
"""
import torch
import torch.nn.functional as F


def _inference(module):
    return not module.training and not torch.is_grad_enabled()


def _skip_from_fine(block, x, cache):
    """skip_connection(updown(x)) without the zero-padded (coarse voxels x 8 children x channels) copy of x.

    updown(x) puts each fine voxel's features in slot (parent, child) of an all-zero (N_coarse * 8, C_in) tensor; the
    skip connection then views each coarse row (8 * C_in values) as (C_out, g) groups, g = 8 * C_in / C_out, and
    averages each group. With C_in a multiple of g a group lies inside one child, so the same means come from
    averaging each fine voxel's own groups and scattering them (absent children: mean of zeros = 0). Returns None
    when the channels do not divide that way (then the caller uses the original)."""
    new_coords, idx, subidx = cache
    c_in, c_out = block.channels, block.out_channels
    g = 8 * c_in // c_out
    if 8 * c_in % c_out or c_in % g:
        return None
    means = x.feats.reshape(x.feats.shape[0], c_in // g, g).mean(dim=-1)
    out = torch.zeros(new_coords.shape[0] * 8, c_in // g, device=means.device, dtype=means.dtype)
    out[idx * 8 + subidx] = means
    del means
    return out.reshape(new_coords.shape[0], c_out)


NORM_CHUNK_ELEMENTS = 8 * 1024 * 1024        # the row blocks of engine.chunked_layer_norm


def _norm_silu_inplace(norm, feats):
    """silu(norm(feats)) written over feats, in FP32 row blocks (the computation of engine.chunked_layer_norm and
    LayerNorm32, row by row); False when the input is not the 2-D half-precision case it covers."""
    if (feats.ndim != 2 or feats.dtype not in (torch.float16, torch.bfloat16)
            or tuple(norm.normalized_shape) != (feats.shape[1],) or not feats.is_contiguous()):
        return False
    rows = max(1, NORM_CHUNK_ELEMENTS // feats.shape[1])
    for s in range(0, feats.shape[0], rows):
        blk = feats[s:s + rows]
        blk.copy_(F.layer_norm(blk.float(), norm.normalized_shape, norm.weight, norm.bias, norm.eps))
        F.silu(blk, inplace=True)
    return True


def s2c_forward(block, hold):
    """SparseResBlockS2C3d._forward: h = conv2(silu(norm2(down(conv1(silu(norm1(x))))))) + skip(down(x)).
    `hold` is a one-element list with the input, so that it can be freed inside the block.

    The skip branch is computed first, straight from the fine voxels; then norm1 and silu overwrite the input in
    place (its values are not needed any more), so the full-resolution level holds one copy of the features
    instead of two."""
    x = hold.pop()
    # the downsampling maps (coordinates only), registered in the cache x shares with conv1's output
    block.updown(x.replace(x.feats[:, :1]))
    skip = _skip_from_fine(block, x, x.get_spatial_cache("spatial2channel_2"))
    if skip is not None and _norm_silu_inplace(block.norm1, x.feats):
        h = block.conv1(x)                     # full-resolution neighbour map (x's level)
    else:
        h = x.replace(block.norm1(x.feats))
        h = h.replace(F.silu(h.feats, inplace=True))
        h = block.conv1(h)
        if skip is None:
            xd = block.updown(x)
            skip = block.skip_connection(xd).feats
            del xd
    del x
    h = block.updown(h)
    shape = h.get_spatial_cache("shape")       # registered by the downsampling above (this level)
    h._spatial_cache = {}                      # the finer level's maps are dead from here on
    if shape is not None:
        h.register_spatial_cache("shape", shape)
    h = h.replace(block.norm2(h.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    h = block.conv2(h)
    if h.feats.shape != skip.shape or h.feats.dtype != skip.dtype:
        return h.replace(h.feats + skip)
    h.feats.add_(skip)                         # `h + skip`, written into h
    return h


def encode(encoder, hold, sample_posterior=False):
    """FlexiDualGridVaeEncoder.forward(vertices, intersected) for inference; `hold` = [vertices, intersected]
    (popped, so the caller keeps no reference). Returns the latent (the posterior mean), as the original."""
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseResBlockS2C3d
    assert _inference(encoder) and not sample_posterior
    vertices, intersected = hold.pop(0), hold.pop(0)
    x = vertices.replace(torch.cat([vertices.feats - 0.5, intersected.feats.float() - 0.5], dim=1))
    del vertices, intersected
    in_dtype = x.dtype
    streamed = getattr(encoder, "_streamed_module", None)
    h = encoder.input_layer(x)
    del x
    h = h.type(encoder.dtype)
    for i, res in enumerate(encoder.blocks):
        for block in res:
            if isinstance(block, SparseResBlockS2C3d):
                hold_h = [h]
                del h
                h = s2c_forward(block, hold_h)
            else:
                h = block(h)
        if streamed is not None:
            streamed.release(f"blocks.{i}.")
    h = h.type(in_dtype)
    h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
    h = encoder.to_latent(h)
    mean, _ = h.feats.chunk(2, dim=-1)
    return h.replace(mean)
