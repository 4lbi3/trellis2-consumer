"""Lean inference for TRELLIS.2's shape encoder (FlexiDualGridVaeEncoder), used by the texture stage on external
meshes (stages/trellis2.py). Same values as the original forward, bit for bit; lower GPU peak.

The original encoder keeps everything it ever computed: SparseSpatial2Channel hands the same spatial-cache dict to
the downsampled tensor, so the neighbour maps and downsampling maps of every level (the full-resolution ones are
the largest) stay alive until the latent itself is dropped, and each block keeps its input alive while it computes
its output. Here, in inference only:
- the input features are built and the raw inputs released before the first layer;
- the downsampling block computes its skip branch first and drops its input before the wide part of its residual
  branch, uses in-place activations and adds the skip in place;
- after each downsampling the new level starts with an empty spatial cache (only maps of that level get built);
- streamed weights of a level are released as soon as the level is done (shims/streaming_models.py).
The ConvNeXt blocks use the lean forward of shims/lean_decoder.py (installed for the decoders already).
Nothing is installed globally: `encode()` is called explicitly.
"""
import torch
import torch.nn.functional as F


def _inference(module):
    return not module.training and not torch.is_grad_enabled()


def s2c_forward(block, hold):
    """SparseResBlockS2C3d._forward: h = conv2(silu(norm2(down(conv1(silu(norm1(x))))))) + skip(down(x)).
    `hold` is a one-element list with the input, so that it can be freed inside the block."""
    x = hold.pop()
    xd = block.updown(x)                       # registers the downsampling maps (used again for h below)
    skip = block.skip_connection(xd)
    skip._spatial_cache = {}                   # only its features are used: no reference to the finer maps
    del xd
    h = x.replace(block.norm1(x.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    h = block.conv1(h)                         # full-resolution neighbour map (x's level)
    del x
    h = block.updown(h)
    shape = h.get_spatial_cache("shape")       # registered by the first downsampling above (this level)
    h._spatial_cache = {}                      # the finer level's maps are dead from here on
    if shape is not None:
        h.register_spatial_cache("shape", shape)
    h = h.replace(block.norm2(h.feats))
    h = h.replace(F.silu(h.feats, inplace=True))
    h = block.conv2(h)
    if h.feats.shape != skip.feats.shape or h.feats.dtype != skip.feats.dtype:
        return h + skip
    h.feats.add_(skip.feats)                   # `h + skip`, written into h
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
