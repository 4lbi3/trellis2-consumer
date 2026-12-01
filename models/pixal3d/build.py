"""Assemble the Pixal3D pipeline from local files with the fork's memory machinery.

- flows: Pixal3D's 4 DiTs as TRELLIS.2 classes + ProjAttention, weights streamed from their .safetensors (flow.py);
- decoders: TRELLIS.2's (Pixal3D's shape/texture/sparse-structure decoders are byte-identical to TRELLIS.2-4B's and
  TRELLIS-image-large's), built and streamed like the engine does, lean/tiled decoding installed;
- DINOv3: the fork's DinoV3FeatureExtractor on facebook/dinov3-vitl16 (same file as Pixal3D's mirror), streamed;
- BiRefNet (MIT) for background removal, fp16, streamed; NAF (2.6 MB) resident; MoGe-2 optional.
"""
import json
import os
from pathlib import Path

import torch

FLOWS = {
    "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
    "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
    "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
    "tex_slat_flow_model_1024": "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
}


def _streamed_trellis_model(path):
    """TRELLIS.2 model at `path` without weights in RAM (shims/streaming_models.construct_streamed)."""
    import streaming_models
    import trellis2.models as trellis_models
    orig = getattr(trellis_models, "_orig_from_pretrained", trellis_models.from_pretrained)
    m = streaming_models.construct_streamed(path, trellis_models, orig)
    m.requires_grad_(False)
    return m


def build_pipeline(pixal3d_dir, trellis2_dir, image_large_dir, dino_dir, birefnet_dir, naf_weights, moge_dir=None,
                   stream=True, rembg_fp16=True, chunk_norm=True):
    """Pixal3DPipeline on the GPU in low_vram mode (each model on the GPU only while it runs)."""
    from trellis2.pipelines import samplers, rembg
    from trellis2.modules import image_feature_extractor
    from trellis2.modules.norm import LayerNorm32
    import streaming_models
    from .flow import load_streamed, load_resident
    from .naf import load_naf
    from .cond import ProjConditioner
    from .pipeline import Pixal3DPipeline

    if chunk_norm:
        import engine
        if not getattr(LayerNorm32, "_chunked", False):
            original = LayerNorm32.forward
            LayerNorm32.forward = lambda self, x: engine.chunked_layer_norm(self, x, original)
            LayerNorm32._chunked = True
        import lean_decoder
        lean_decoder.install()

    args = json.loads((Path(pixal3d_dir) / "pipeline.json").read_text())["args"]
    models = {}
    for key, rel in FLOWS.items():
        path = str(Path(pixal3d_dir) / rel)
        models[key] = load_streamed(path) if stream else load_resident(path)
    for key, path in (("sparse_structure_decoder", Path(image_large_dir) / "ckpts/ss_dec_conv3d_16l8_fp16"),
                      ("shape_slat_decoder", Path(trellis2_dir) / "ckpts/shape_dec_next_dc_f16c32_fp16"),
                      ("tex_slat_decoder", Path(trellis2_dir) / "ckpts/tex_dec_next_dc_f16c32_fp16")):
        if stream:
            models[key] = _streamed_trellis_model(str(path))
        else:
            import trellis2.models as trellis_models
            models[key] = getattr(trellis_models, "_orig_from_pretrained", trellis_models.from_pretrained)(str(path))
            models[key].requires_grad_(False)

    dino = image_feature_extractor.DinoV3FeatureExtractor(model_name=str(dino_dir))
    rembg_model = rembg.BiRefNet(model_name=str(birefnet_dir))
    dino.model.requires_grad_(False)
    rembg_model.model.requires_grad_(False)
    if rembg_fp16:
        rembg_model.model.half()
    if stream:
        streaming_models.StreamedModule(dino.model, Path(dino_dir) / "model.safetensors", "image_cond_model")
        streaming_models.StreamedModule(rembg_model.model, Path(birefnet_dir) / "model.safetensors", "rembg_model")

    pipe = Pixal3DPipeline(
        models=models,
        sparse_structure_sampler=getattr(samplers, args["sparse_structure_sampler"]["name"])(**args["sparse_structure_sampler"]["args"]),
        shape_slat_sampler=getattr(samplers, args["shape_slat_sampler"]["name"])(**args["shape_slat_sampler"]["args"]),
        tex_slat_sampler=getattr(samplers, args["tex_slat_sampler"]["name"])(**args["tex_slat_sampler"]["args"]),
        sparse_structure_sampler_params=args["sparse_structure_sampler"]["params"],
        shape_slat_sampler_params=args["shape_slat_sampler"]["params"],
        tex_slat_sampler_params=args["tex_slat_sampler"]["params"],
        shape_slat_normalization=args["shape_slat_normalization"],
        tex_slat_normalization=args["tex_slat_normalization"],
        image_cond_model=dino, rembg_model=rembg_model, low_vram=True, default_pipeline_type="1024_cascade")
    pipe.cuda()  # low_vram: sets the device; models move to the GPU only while they run
    pipe.conditioner = ProjConditioner(dino, load_naf(naf_weights), pipe.device)
    if moge_dir is not None:
        from moge.model.v2 import MoGeModel
        pipe.moge = MoGeModel.from_pretrained(str(Path(moge_dir) / "model.pt") if Path(moge_dir).is_dir() else moge_dir)
        pipe.moge.eval()
        pipe.moge.requires_grad_(False)
    if chunk_norm:
        import lean_decoder
        lean_decoder.install_pipeline(pipe)
    return pipe
