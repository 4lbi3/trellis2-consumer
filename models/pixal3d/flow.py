"""Pixal3D flow models on TRELLIS.2's own classes.

Pixal3D's four flow DiTs are TRELLIS.2's SparseStructureFlowModel / SLatFlowModel with one change: each block's image
cross-attention becomes a "projection attention" -- the cross-attention output plus a per-block linear projection of
view-aligned image features (Pixal3D, image_attn_mode="proj"):

    cross_attn(x, (global, proj)) = cross_attn_block(x, global) + proj_linear(proj)

Instead of carrying Pixal3D's copy of the TRELLIS.2 modules, the model is built from the fork's (patched) trellis2
classes and every block's `cross_attn` is wrapped in `ProjAttention`, whose attribute names reproduce Pixal3D's state
dict keys (`blocks.N.cross_attn.cross_attn_block.*`, `blocks.N.cross_attn.proj_linear.*`). The conditioning travels
through the unchanged TRELLIS.2 forward as one `ProjCond` object: `manual_cast(cond, dtype)` calls `ProjCond.type`, and
the blocks hand it to `cross_attn` as the context. Everything else -- attention backends, chunked LayerNorm, weight
streaming -- is the fork's.
"""
import json
import os
from functools import partial

import torch
import torch.nn as nn

PROJ_KEYS = ("image_attn_mode", "proj_in_channels", "vae_in_channels")


class ProjCond:
    """Conditioning pair (global image tokens, view-aligned features) passed as TRELLIS.2's `cond`.

    global_: [B, T, C] tensor. proj: [B, N, Cp] tensor (dense models) or a SparseTensor / [N, Cp] tensor aligned with
    the sparse tokens (sparse models)."""

    def __init__(self, global_, proj):
        self.global_, self.proj = global_, proj

    def type(self, dtype):
        return ProjCond(self.global_.type(dtype), self.proj.type(dtype))

    def zeros_like(self):
        """Pixal3D's negative condition: zeros for both parts."""
        g = torch.zeros_like(self.global_)
        p = self.proj.replace(torch.zeros_like(self.proj.feats)) if hasattr(self.proj, "replace") else torch.zeros_like(self.proj)
        return ProjCond(g, p)


class ProjAttention(nn.Module):
    """Pixal3D's ProjectAttention / SparseProjectAttention around a TRELLIS.2 cross-attention module."""

    def __init__(self, cross_attn_block, channels, proj_in_channels):
        super().__init__()
        self.cross_attn_block = cross_attn_block
        self.proj_linear = nn.Linear(proj_in_channels, channels, bias=True)

    def forward(self, x, context):
        if not isinstance(context, ProjCond):
            raise TypeError("Pixal3D flow models need a ProjCond conditioning (global, proj)")
        out = self.cross_attn_block(x, context.global_)
        proj = context.proj
        if hasattr(out, "feats"):  # sparse: features of the tokens, same order as x (as in Pixal3D)
            feats = proj.feats if hasattr(proj, "feats") else proj
            return out.replace(self.proj_linear(feats) + out.feats)
        return self.proj_linear(proj) + out


def wrap_blocks(model, proj_in_channels):
    """Replace every block's cross_attn by ProjAttention and give the new layers the model's dtype."""
    from trellis2.modules.utils import convert_module_to
    for block in model.blocks:
        block.cross_attn = ProjAttention(block.cross_attn, model.model_channels, proj_in_channels)
    model.blocks.apply(partial(convert_module_to, dtype=model.dtype))
    return model


def construct(config, models_module):
    """Pixal3D flow model from its JSON config (no weights, no random init: the weights are streamed)."""
    import streaming_models
    name, args = config["name"], dict(config["args"])
    mode = args.pop("image_attn_mode", "cross")
    if mode != "proj":
        raise ValueError(f"unsupported image_attn_mode {mode!r} (Pixal3D single-view uses 'proj')")
    proj_in = args.pop("proj_in_channels", None) or args["cond_channels"]
    args.pop("vae_in_channels", None)
    with streaming_models.no_init_weights():
        model = getattr(models_module, name)(**args)
    return wrap_blocks(model, proj_in)


def load_streamed(path, name=None):
    """Build the model at `path` (.json + .safetensors) with weight streaming attached; the weights are read from the
    file straight to the GPU on `.to(cuda)` and dropped on `.cpu()` (shims/streaming_models.py).
    Fails if a parameter is missing from the file (its value would come from the skipped initialization)."""
    import streaming_models
    import trellis2.models as trellis_models
    with open(f"{path}.json") as f:
        config = json.load(f)
    model = construct(config, trellis_models)
    sm = streaming_models.StreamedModule(model, f"{path}.safetensors", name or os.path.basename(path))
    params = {k for k, _ in model.named_parameters()}
    missing = sorted(params & set(sm.resident_keys))
    if missing:
        raise RuntimeError(f"{path}: parameters not in the weights file: {missing[:5]}")
    model.requires_grad_(False)
    model.eval()
    return model


def load_resident(path):
    """Same model with the weights loaded into RAM (reference / tests): load_state_dict(strict) as Pixal3D's loader."""
    import trellis2.models as trellis_models
    from safetensors.torch import load_file
    with open(f"{path}.json") as f:
        config = json.load(f)
    model = construct(config, trellis_models)
    missing, unexpected = model.load_state_dict(load_file(f"{path}.safetensors"), strict=False)
    params = {k for k, _ in model.named_parameters()}
    if params & set(missing):
        raise RuntimeError(f"{path}: missing parameters {sorted(params & set(missing))[:5]}")
    model.requires_grad_(False)
    model.eval()
    return model
