"""Pixal3D weights for the fork: download at pinned revisions and convert the flow models to their run dtype.

Pixal3D stores its four flow DiTs in fp32 (5.4-5.5 GB each) but runs their transformer blocks in bf16 (config
"dtype": "bfloat16"; TRELLIS.2's convert_to casts the blocks, the input/output layers stay fp32). Weight streaming
casts every tensor to the module's dtype when it reads it, so storing each tensor in that dtype is exact (the GPU gets
bitwise the same weights) and halves the files (2.7-2.8 GB), the disk reads per generation and the file pages the
process maps (which count in its RSS while a model loads).

Layout of the converted folder (default: <fork>/cache/pixal3d/<revision>/):
  pipeline.json, LICENSE, NOTICE        from the Pixal3D repository
  ckpts/<flow>.json, <flow>.safetensors the four single-view flows, converted
  naf_release.pth                       NAF weights (GitHub release), sha256-checked
The decoders, DINOv3 and BiRefNet come from the TRELLIS.2 downloads (byte-identical files).
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

REPO = "TencentARC/Pixal3D"
REVISION = "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"
FLOW_FILES = ("ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_512_bf16",
              "slat_flow_img2shape_dit_1_3B_1024_bf16", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")
NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"
NAF_SHA256 = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"
MOGE_REPO, MOGE_REVISION = "Ruicheng/moge-2-vitl", "39c4d5e957afe587e04eec59dc2bcc3be5ecd968"


def module_dtypes(config_path):
    """{state-dict key: dtype} of the flow model built from its config (meta device, no weights)."""
    import torch
    import trellis2.models as trellis_models
    from .flow import construct
    with open(config_path) as f:
        config = json.load(f)
    with torch.device("meta"):
        model = construct(config, trellis_models)
    return {k: t.dtype for k, t in list(model.named_parameters()) + list(model.named_buffers())}


def convert_flow(src, dst):
    """src/dst: paths without extension. Writes dst.safetensors with every tensor in its module dtype, copies the
    JSON. Keys the module does not have are kept as stored (streaming ignores them)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    dtypes = module_dtypes(f"{src}.json")
    out = {}
    with safe_open(f"{src}.safetensors", framework="pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            want = dtypes.get(key)
            out[key] = t.to(want) if want is not None and not t.is_complex() else t
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, f"{dst}.safetensors.tmp")
    os.replace(f"{dst}.safetensors.tmp", f"{dst}.safetensors")
    shutil.copyfile(f"{src}.json", f"{dst}.json")
    return {"tensors": len(out), "bytes": os.path.getsize(f"{dst}.safetensors")}


def convert_moge(model_pt, out_dir):
    """MoGe-2 checkpoint (torch pickle {"model_config", "model"}) -> moge.json + moge.safetensors, so the model can be
    built without initialization and its weights streamed (load_moge). Same tensors, exact."""
    import torch
    from safetensors.torch import save_file
    ckpt = torch.load(model_pt, map_location="cpu", weights_only=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "moge.json").write_text(json.dumps(ckpt["model_config"], indent=1))
    save_file({k: v.contiguous() for k, v in ckpt["model"].items()}, str(out / "moge.safetensors"))
    return out


def load_moge(folder):
    """MoGe-2 (moge.model.v2.MoGeModel) from convert_moge's files, weights streamed (on the GPU only while it runs)."""
    import streaming_models
    from moge.model.v2 import MoGeModel
    config = json.loads((Path(folder) / "moge.json").read_text())
    with streaming_models.no_init_weights():
        model = MoGeModel(**config)
    sm = streaming_models.StreamedModule(model, Path(folder) / "moge.safetensors", "moge")
    params = {k for k, _ in model.named_parameters()}
    if params & set(sm.resident_keys):
        raise RuntimeError(f"MoGe parameters missing from the file: {sorted(params & set(sm.resident_keys))[:5]}")
    model.requires_grad_(False)
    return model.eval()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(out_dir, keep_fp32=False):
    """Fetch the pinned Pixal3D files one flow at a time, convert, drop the fp32 file (peak disk: one fp32 file)."""
    from huggingface_hub import hf_hub_download
    out = Path(out_dir)
    tmp = out / "_fp32"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("pipeline.json", "LICENSE", "NOTICE"):
        shutil.copyfile(hf_hub_download(REPO, name, revision=REVISION, local_dir=tmp), out / name)
    for flow in FLOW_FILES:
        if (out / "ckpts" / f"{flow}.safetensors").exists():
            continue
        for ext in ("json", "safetensors"):
            hf_hub_download(REPO, f"ckpts/{flow}.{ext}", revision=REVISION, local_dir=tmp)
        print(flow, convert_flow(tmp / "ckpts" / flow, out / "ckpts" / flow), flush=True)
        if not keep_fp32:
            (tmp / "ckpts" / f"{flow}.safetensors").unlink()
    moge = out / "moge"
    if not (moge / "moge.safetensors").exists():
        pt = hf_hub_download(MOGE_REPO, "model.pt", revision=MOGE_REVISION, local_dir=tmp)
        convert_moge(pt, moge)
        os.remove(pt)
    if not keep_fp32:
        shutil.rmtree(tmp, ignore_errors=True)
    naf = out / "naf_release.pth"
    if not naf.exists():
        import urllib.request
        urllib.request.urlretrieve(NAF_URL, f"{naf}.tmp")
        digest = sha256(f"{naf}.tmp")
        if NAF_SHA256 is not None and digest != NAF_SHA256:
            raise RuntimeError(f"naf_release.pth sha256 {digest} != pinned {NAF_SHA256}")
        os.replace(f"{naf}.tmp", naf)
    return out
