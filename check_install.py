"""Final check of setup.sh / setup.ps1: extensions import, cubvh absent, no copyleft module loaded."""
import importlib.util, sys
import torch
props = torch.cuda.get_device_properties(0)
arch = props.gcnArchName if torch.version.hip else f"sm_{props.major}{props.minor}"
print("torch", torch.__version__, "| GPU:", props.name, arch, f"{props.total_memory / 2**30:.1f} GiB")
import cumesh, flex_gemm, o_voxel, o_voxel.postprocess, utils3d
from trellis2.pipelines import Trellis2ImageTo3DPipeline
assert importlib.util.find_spec("cumesh._cubvh") is None, "cubvh must not be built"
assert cumesh.cuBVH.__name__ == "IglBVH"
bad = [m for m in ("plyfile", "easydict") if m in sys.modules]
assert not bad, f"copyleft modules loaded: {bad}"
print("OK: extensions import, cubvh absent, no copyleft module loaded")
