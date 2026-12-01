"""NAF port checks against upstream NAF + natten (CUDA; run where natten and torch.hub's valeoai/NAF exist).

  python tests/pixal3d/test_naf.py IMAGE NAF_WEIGHTS OUT.json
1. vendored NAF (models/pixal3d/naf.py, natten path) vs torch.hub NAF: full map, same weights -> bitwise expected;
2. plain-PyTorch neighborhood attention (neighborhood.naf_full_map) vs natten: full map at 512;
3. neighborhood.sample_naf at 262144 random points vs grid_sample(natten full map) at 512 (and at 1024 if it fits);
4. timing and peak memory of sample_naf at 1024 for 262144 / 50000 points.
Features: random normal [1, 1024, 64, 64] (the attention does not depend on their content) plus the image as guide.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.pixal3d.naf import load_naf
from models.pixal3d.neighborhood import naf_full_map, sample_naf

img_path, weights, out_path = sys.argv[1:4]
dev = "cuda"
torch.manual_seed(0)
im = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.LANCZOS)
image = torch.from_numpy(np.array(im)).float().div(255).permute(2, 0, 1)[None].to(dev)
feat = torch.randn(1, 1024, 64, 64, device=dev)
res = {}


def d(x, y):
    dd = (x.float() - y.float()).abs()
    return {"max_abs": float(dd.max()), "mean_abs": float(dd.mean()), "ref_max": float(y.abs().max()),
            "bitwise": bool(torch.equal(x, y))}


ours = load_naf(weights, dev)
with torch.no_grad():
    hub = torch.hub.load("valeoai/NAF", "naf", pretrained=True, device=dev, trust_repo=True).eval()
    ref512 = hub(image, feat, (512, 512))
    res["vendored_vs_hub_512"] = d(ours(image, feat, (512, 512)), ref512)
    torch.cuda.empty_cache()
    res["torch_full_vs_natten_512"] = d(naf_full_map(ours, image, feat, (512, 512)), ref512)
    pts = torch.rand(262144, 2, device=dev) * 2.2 - 1.1  # some points outside [-1, 1]: border padding
    gs = lambda fm: F.grid_sample(fm, pts.view(1, -1, 1, 2), mode="bilinear", align_corners=False,
                                  padding_mode="border")[0, :, :, 0].T
    res["sample_vs_gridsample_natten_512"] = d(sample_naf(ours, image, feat, (512, 512), pts), gs(ref512))
    del ref512
    torch.cuda.empty_cache()
    try:
        ref1024 = hub(image, feat, (1024, 1024))
        res["sample_vs_gridsample_natten_1024"] = d(sample_naf(ours, image, feat, (1024, 1024), pts), gs(ref1024))
        del ref1024
    except torch.OutOfMemoryError:
        res["sample_vs_gridsample_natten_1024"] = "natten 1024 map OOM (expected on 12 GB)"
    torch.cuda.empty_cache()
    for n in (262144, 50000):
        p = pts[:n].contiguous()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t = time.time()
        sample_naf(ours, image, feat, (1024, 1024), p)
        torch.cuda.synchronize()
        res[f"sample_1024_{n}"] = {"seconds": round(time.time() - t, 2),
                                   "peak_extra_gib": round((torch.cuda.max_memory_allocated() - base) / 2**30, 2)}
print(json.dumps(res, indent=1))
Path(out_path).write_text(json.dumps(res, indent=1))
