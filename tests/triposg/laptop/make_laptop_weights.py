"""Smaller TripoSG weight set for laptops: fp16 copies of the three networks our loader uses, without the VAE encoder.

Usage: python make_laptop_weights.py SRC_DIR DST_DIR [--verify]
SRC_DIR: the snapshot of VAST-AI/TripoSG (fp32, 7.5 GB). DST_DIR gets (about 3.9 GB):
  model_index.json, README.md (model card, MIT), feature_extractor_dinov2/preprocessor_config.json,
  image_encoder_dinov2/{config.json, model.safetensors fp16}, transformer/{config.json, diffusion_pytorch_model.safetensors fp16},
  vae/{config.json, diffusion_pytorch_model.safetensors fp16, post_quant.* and decoder.* only}.
Not copied: scheduler/ (our sampler hard-codes the schedule), .gitattributes, the VAE encoder and quant layers.
The pipeline casts every weight to fp16 when it loads, so results are identical (--verify checks it tensor by tensor).
"""
import json, os, shutil, struct, sys
import torch
from safetensors.torch import save_file


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def tensors(path, keep=lambda k: True):
    dt = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    h, base = read_header(path); h.pop("__metadata__", None)
    with open(path, "rb") as f:
        for k, info in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if not keep(k):
                continue
            a, b = info["data_offsets"]; f.seek(base + a); buf = bytearray(b - a); f.readinto(buf)
            yield k, torch.frombuffer(buf, dtype=dt[info["dtype"]]).reshape(info["shape"]).clone()


src, dst = sys.argv[1], sys.argv[2]
verify = "--verify" in sys.argv
files = {"image_encoder_dinov2/model.safetensors": lambda k: True,
         "transformer/diffusion_pytorch_model.safetensors": lambda k: True,
         "vae/diffusion_pytorch_model.safetensors": lambda k: k.startswith(("post_quant.", "decoder."))}
for small in ("model_index.json", "README.md", "feature_extractor_dinov2/preprocessor_config.json",
              "image_encoder_dinov2/config.json", "transformer/config.json", "vae/config.json"):
    os.makedirs(os.path.dirname(os.path.join(dst, small)) or dst, exist_ok=True)
    shutil.copy2(os.path.join(src, small), os.path.join(dst, small))
for rel, keep in files.items():
    sd = {k: t.to(torch.float16).contiguous() for k, t in tensors(os.path.join(src, rel), keep)}
    save_file(sd, os.path.join(dst, rel), metadata={"format": "pt", "source": "VAST-AI/TripoSG@2c1c516d, cast to fp16"})
    print(rel, len(sd), "tensors", round(os.path.getsize(os.path.join(dst, rel)) / 2**30, 2), "GiB", flush=True)
    if verify:
        again = dict(tensors(os.path.join(dst, rel)))
        bad = [k for k in sd if not torch.equal(sd[k], again[k])]
        ref = {k: t.to(torch.float16) for k, t in tensors(os.path.join(src, rel), keep)}
        bad += [k for k in ref if not torch.equal(ref[k], again[k])]
        print("  verify: identical to the fp32 weights cast to fp16:", not bad, bad[:3], flush=True)
    del sd
