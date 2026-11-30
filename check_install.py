"""Final check of setup.sh / setup.ps1: extensions import, CuMesh's research-only cubvh absent, no copyleft
module loaded, which BVH the export and which attention backend generation uses."""
import importlib.util, sys
import torch
props = torch.cuda.get_device_properties(0)
arch = props.gcnArchName if torch.version.hip else f"sm_{props.major}{props.minor}"
print("torch", torch.__version__, "| GPU:", props.name, arch, f"{props.total_memory / 2**30:.1f} GiB")
import cumesh, flex_gemm, o_voxel, o_voxel.postprocess, utils3d
from trellis2.pipelines import Trellis2ImageTo3DPipeline
import cumesh.bvh
assert importlib.util.find_spec("cumesh._cubvh") is None, "CuMesh's bundled cubvh (research-only) must not be built"
bvh = cumesh.bvh.backend()
if bvh == "gpu":
    # the MIT cubvh, a separate package; one query to check that its kernels run on this GPU
    v = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
    f = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] * 3, dtype=torch.int32)
    d = cumesh.bvh.cuBVH(v, f).unsigned_distance(torch.tensor([[0.0, 0.0, -2.0]], device="cuda"))[0]
    assert abs(d.item() - 2.0) < 1e-5, f"cubvh returned {d.item()} instead of 2"
bad = [m for m in ("plyfile", "easydict") if m in sys.modules]
assert not bad, f"copyleft modules loaded: {bad}"
print("OK: extensions import, CuMesh's cubvh absent, no copyleft module loaded")
print("BVH for the export:", "GPU (MIT cubvh)" if bvh == "gpu" else "CPU (libigl): cubvh not available")

from trellis2.modules.attention import config as attn_config
from trellis2.modules.sparse import config as sparse_config
used = {attn_config.BACKEND, sparse_config.ATTN}
if "flash_attn" in used:
    # one call to check that its kernels run on this GPU (same function and layout as the dense attention)
    import flash_attn
    q, k, v = torch.randn(3, 1, 256, 2, 64, device="cuda", dtype=torch.float16).unbind(0)
    out = flash_attn.flash_attn_func(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)
    assert (out - ref).abs().max().item() < 1e-2, "flash_attn result does not match SDPA"
    print(f"Attention: flash_attn {flash_attn.__version__}, as the original TRELLIS.2")
else:
    print(f"Attention: {attn_config.BACKEND} (dense), {sparse_config.ATTN} (sparse)"
          + ("" if torch.version.hip else " -- flash_attn not used: samples differ from the original TRELLIS.2"))
