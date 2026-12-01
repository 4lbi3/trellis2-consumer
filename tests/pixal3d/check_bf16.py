"""Convert local fp32 Pixal3D flows to their run dtype (models/pixal3d/weights.convert_flow) and check that weight
streaming puts bitwise the same tensors on the GPU from both files.
  python tests/pixal3d/check_bf16.py FP32_DIR OUT_DIR      (dirs holding pipeline.json + ckpts/)"""
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.pixal3d.flow import load_streamed
from models.pixal3d.weights import FLOW_FILES, convert_flow

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
(dst / "ckpts").mkdir(parents=True, exist_ok=True)
shutil.copyfile(src / "pipeline.json", dst / "pipeline.json")
res = {}
for flow in FLOW_FILES:
    info = convert_flow(src / "ckpts" / flow, dst / "ckpts" / flow)
    a = load_streamed(str(src / "ckpts" / flow)).to("cuda")
    sa = {k: v.clone() for k, v in a.state_dict().items()}
    a.cpu(); del a; torch.cuda.empty_cache()
    b = load_streamed(str(dst / "ckpts" / flow)).to("cuda")
    sb = b.state_dict()
    same = all(torch.equal(sa[k], sb[k]) and sa[k].dtype == sb[k].dtype for k in sa)
    res[flow] = {**info, "fp32_bytes": (src / "ckpts" / f"{flow}.safetensors").stat().st_size, "bitwise_equal": same,
                 "dtypes": sorted({str(v.dtype) for v in sb.values()})}
    b.cpu(); del b, sa, sb; torch.cuda.empty_cache()
    print(flow, res[flow], flush=True)
(dst / "convert_check.json").write_text(json.dumps(res, indent=1))
