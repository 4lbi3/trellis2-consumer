"""Minimal test: does a kernel give the same bits for a row when it runs on fewer rows?

Linear layers (cuBLAS / hipBLAS) in the shapes of the decoders' last levels, and the output head (FP32
LayerNorm + Linear), run on all rows and on row subsets of various sizes. Prints, per shape, the row
counts whose output differs from the full run (rows, largest difference), and the same with the subset
zero-padded to PAD rows (what tiled_decoder does)."""
import sys
import torch, torch.nn.functional as F

PAD = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
torch.manual_seed(0)
dev = "cuda"
N = 3_000_000
cases = [("mlp1 fp16 128->512", 128, 512, torch.float16), ("mlp2 fp16 512->128", 512, 128, torch.float16),
         ("mlp1 fp16 256->1024", 256, 1024, torch.float16), ("mlp1 fp16 64->256", 64, 256, torch.float16),
         ("to_subdiv fp16 128->8", 128, 8, torch.float16), ("to_subdiv fp16 256->8", 256, 8, torch.float16),
         ("head fp32 64->7", 64, 7, torch.float32), ("head fp32 64->6", 64, 6, torch.float32)]
sizes = [1, 7, 100, 128, 255, 512, 1000, 1023, 2048, 4095, 5000, 20000, 65536, 100001, 1000000]


def pad_rows(t, m):
    if t.shape[0] >= m:
        return t
    return torch.cat([t, t.new_zeros((m - t.shape[0], t.shape[1]))])


ok = True
for name, ci, co, dt in cases:
    x = torch.randn(N, ci, device=dev, dtype=dt)
    w = torch.randn(co, ci, device=dev, dtype=dt) / ci ** 0.5
    b = torch.randn(co, device=dev, dtype=dt)
    if dt == torch.float32:
        f = lambda t: F.linear(F.layer_norm(t, t.shape[-1:]), w, b)
    else:
        f = lambda t: F.linear(t, w, b)
    full = f(x)
    bad, badp = [], []
    for m in sizes:
        s = 12345
        y = f(x[s:s + m].contiguous())
        d = (y != full[s:s + m]).any(dim=1)
        if d.any():
            bad.append((m, int(d.sum()), float((y.float() - full[s:s + m].float()).abs().max())))
        y = f(pad_rows(x[s:s + m].contiguous(), PAD))[:m]
        d = (y != full[s:s + m]).any(dim=1)
        if d.any():
            badp.append((m, int(d.sum())))
    ok = ok and not badp
    print(f"{name}: plain {'row-invariant' if not bad else 'DIFFERS ' + str(bad)}; "
          f"padded to {PAD}: {'row-invariant' if not badp else 'DIFFERS ' + str(badp)}", flush=True)
print(torch.cuda.get_device_name(0), "OK" if ok else "PADDED DIFFERS")
