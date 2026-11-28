"""Compare RMBG-2.0 (CC BY-NC) with BiRefNet (MIT) on a folder of RGB images.

Metrics against RMBG-2.0 FP32: mask IoU at 0.5 and 0.8 (the threshold TRELLIS.2 uses for cropping),
mean alpha difference, max bounding-box offset of alpha>0.8 in pixels, time and GPU memory peak.
Also saves a mosaic of the four least similar images.
Usage: python compare_rembg.py --images DIR --n 16 --out outputs/rembg_compare
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

MODELS = {
    "rmbg2": ("briaai/RMBG-2.0", "5df4c9c76d8170882c34f6986e848ee07fd0ba43"),
    "birefnet": ("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"),
}
TF = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load(name):
    repo, rev = MODELS[name]
    path = snapshot_download(repo, revision=rev, local_files_only=True)
    model = AutoModelForImageSegmentation.from_pretrained(path, trust_remote_code=True).eval()
    model.requires_grad_(False)
    return model


@torch.no_grad()
def predict(model, image, dtype):
    x = TF(image).unsqueeze(0).to("cuda", dtype)
    pred = model(x)[-1].sigmoid().float().cpu()[0, 0]
    mask = transforms.ToPILImage()(pred).resize(image.size)
    return np.asarray(mask, dtype=np.float32) / 255


def bbox(a, t=0.8):
    idx = np.argwhere(a > t)
    if not len(idx):
        return None
    return [int(idx[:, 1].min()), int(idx[:, 0].min()), int(idx[:, 1].max()), int(idx[:, 0].max())]


def iou(a, b, t):
    A, B = a > t, b > t
    u = (A | B).sum()
    return float((A & B).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with RGB .png/.jpg images")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs/rembg_compare")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images)
    files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    random.Random(args.seed).shuffle(files)
    images = []
    for f in files:
        im = Image.open(images_dir / f)
        if im.mode == "RGB":
            images.append((f[:16], im.copy()))
        if len(images) >= args.n:
            break

    variants = [("rmbg2", torch.float32), ("birefnet", torch.float32), ("birefnet", torch.float16)]
    masks, perf = {}, {}
    for name, dtype in variants:
        key = f"{name}-{str(dtype).split('.')[-1]}"
        model = load(name).to("cuda", dtype)
        predict(model, images[0][1], dtype)  # warm-up
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        masks[key] = [predict(model, im, dtype) for _, im in images]
        torch.cuda.synchronize()
        perf[key] = {"s_per_image": round((time.perf_counter() - t0) / len(images), 2),
                     "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        print(key, perf[key], flush=True)
        del model
        torch.cuda.empty_cache()

    ref = masks["rmbg2-float32"]
    rows = []
    for key in masks:
        if key == "rmbg2-float32":
            continue
        ious5, ious8, mad, bbd = [], [], [], []
        for a, b in zip(ref, masks[key]):
            ious5.append(iou(a, b, 0.5))
            ious8.append(iou(a, b, 0.8))
            mad.append(float(np.abs(a - b).mean()))
            ba, bb = bbox(a), bbox(b)
            bbd.append(max(abs(x - y) for x, y in zip(ba, bb)) if ba and bb else 9999)
        rows.append({"variant": key, **perf[key],
                     "iou@0.5_mean": round(np.mean(ious5), 4), "iou@0.5_min": round(min(ious5), 4),
                     "iou@0.8_mean": round(np.mean(ious8), 4), "iou@0.8_min": round(min(ious8), 4),
                     "alpha_mad_mean": round(np.mean(mad), 4),
                     "bbox_max_px_median": int(np.median(bbd)), "bbox_max_px_worst": int(max(bbd)),
                     "per_image_iou@0.8": [round(x, 3) for x in ious8]})
    report = {"images": [n for n, _ in images], "reference": "rmbg2-float32",
              "reference_perf": perf["rmbg2-float32"], "comparisons": rows}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=1))

    # mosaic: image | RMBG-2.0 | BiRefNet fp32 | difference, for the 4 least similar images
    worst = np.argsort(rows[0]["per_image_iou@0.8"])[:4]
    tiles = []
    for i in worst:
        im = np.asarray(images[i][1].resize((256, 256)), dtype=np.float32) / 255
        a = np.asarray(Image.fromarray((ref[i] * 255).astype(np.uint8)).resize((256, 256)), np.float32) / 255
        b = np.asarray(Image.fromarray((masks["birefnet-float32"][i] * 255).astype(np.uint8)).resize((256, 256)), np.float32) / 255
        diff = np.stack([np.clip(a - b, 0, 1), np.clip(b - a, 0, 1), np.zeros_like(a)], -1)
        row = np.concatenate([im, np.repeat(a[..., None], 3, -1), np.repeat(b[..., None], 3, -1), diff], 1)
        tiles.append(row)
    Image.fromarray((np.concatenate(tiles, 0) * 255).astype(np.uint8)).save(out / "worst4_mosaic.png")


if __name__ == "__main__":
    main()
