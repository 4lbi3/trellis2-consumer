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
# What download() fetches, in its order: name in the pinned repository -> (bytes, SHA-256, bytes kept on disk). The
# kept sizes are the converted files, measured.
DOWNLOADS = {f"ckpts/{flow}.safetensors": row for flow, row in zip(FLOW_FILES, (
    (5359822584, "6d0147bb347eb61fa81c304cc68c7fd69d447e91870357a549b47e1d0fd77242", 2715997464),
    (5546764048, "63569838c1da93f010e2fa805b202ecf802cc758830230abac202a81b70e5b45", 2808567088),
    (5546764048, "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1", 2808567088),
    (5546960656, "65df179ad02f9e92bc18335d7861fadd95f268e6249217352468dd83cb79d1d0", 2808763696)))}
DOWNLOADS["model.pt"] = (1305030700, "3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5", 1304890092)
DOWNLOADS["naf_release.pth"] = (2664431, NAF_SHA256, 2664431)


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
    shutil.copyfile(f"{src}.json", f"{dst}.json")
    save_file(out, f"{dst}.safetensors.tmp")
    os.replace(f"{dst}.safetensors.tmp", f"{dst}.safetensors")    # last: its presence means "converted"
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
    save_file({k: v.contiguous() for k, v in ckpt["model"].items()}, str(out / "moge.safetensors.tmp"))
    os.replace(out / "moge.safetensors.tmp", out / "moge.safetensors")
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


def _kept(out, name):
    """The file that a download ends as."""
    return Path(out) / ("moge/moge.safetensors" if name == "model.pt" else name)


def steps():
    return [(name, size, kept) for name, (size, _, kept) in DOWNLOADS.items()]


def progress(out_dir):
    """[(name, done, bytes to download, bytes kept)]: file checks only."""
    return [(name, _kept(out_dir, name).exists(), size, kept) for name, size, kept in steps()]


def partial_bytes(out_dir, name):
    """Bytes of a download not converted yet that are already on disk (hf_hub_download resumes them)."""
    tmp = Path(out_dir) / "_fp32"
    parts = [tmp / name] + list((tmp / ".cache" / "huggingface" / "download").rglob(f"*.{DOWNLOADS[name][1]}.incomplete"))
    return max(p.stat().st_size if p.exists() else 0 for p in parts)


def complete(out_dir):
    out = Path(out_dir)
    return (all(done for _, done, _, _ in progress(out)) and (out / "pipeline.json").exists()
            and (out / "moge" / "moge.json").exists()
            and all((out / "ckpts" / f"{flow}.json").exists() for flow in FLOW_FILES))


def _fetch(repo, name, revision, tmp, report):
    from huggingface_hub import hf_hub_download
    report("download", name)
    path = hf_hub_download(repo, name, revision=revision, local_dir=tmp)
    if name in DOWNLOADS:
        report("check", name)
        if sha256(path) != DOWNLOADS[name][1]:
            os.remove(path)
            raise RuntimeError(f"{name} arrived damaged (SHA-256) and was removed: try again")
    return path


def download(out_dir, keep_fp32=False, report=lambda phase, name: None):
    """Fetch the pinned Pixal3D files one flow at a time, convert, drop the fp32 file (peak disk: one fp32 file more
    than what is kept). Resumes: converted files are skipped, partial downloads continue.
    report(phase, name): phase "download" | "check" | "convert"."""
    out = Path(out_dir)
    tmp = out / "_fp32"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("pipeline.json", "LICENSE", "NOTICE"):
        if not (out / name).exists():
            shutil.copyfile(_fetch(REPO, name, REVISION, tmp, report), out / name)
    for flow in FLOW_FILES:
        name = f"ckpts/{flow}.safetensors"
        if (out / name).exists() and (out / "ckpts" / f"{flow}.json").exists():
            continue
        _fetch(REPO, f"ckpts/{flow}.json", REVISION, tmp, report)
        _fetch(REPO, name, REVISION, tmp, report)
        report("convert", name)
        print(flow, convert_flow(tmp / "ckpts" / flow, out / "ckpts" / flow), flush=True)
        if not keep_fp32:
            (tmp / name).unlink()
    moge = out / "moge"
    if not (moge / "moge.safetensors").exists():
        pt = _fetch(MOGE_REPO, "model.pt", MOGE_REVISION, tmp, report)
        report("convert", "model.pt")
        convert_moge(pt, moge)
        os.remove(pt)
    if not keep_fp32:
        shutil.rmtree(tmp, ignore_errors=True)
    naf = out / "naf_release.pth"
    if not naf.exists():
        import urllib.request
        report("download", naf.name)
        urllib.request.urlretrieve(NAF_URL, f"{naf}.tmp")
        digest = sha256(f"{naf}.tmp")
        if digest != NAF_SHA256:
            raise RuntimeError(f"naf_release.pth sha256 {digest} != pinned {NAF_SHA256}")
        os.replace(f"{naf}.tmp", naf)
    return out
