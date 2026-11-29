"""Minimal test: for the decoder's Linear shapes, does a row get the same bits for every row count M?

Runs F.linear on the first M rows of a fixed random matrix for many M and compares each with the
first M rows of a large reference run. Prints, per shape, the M values that differ."""
import torch, torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
Ms = sorted(set([4096, 5000, 8192, 10007, 16384, 20000, 32768, 40000, 50000, 65536, 77000, 90001, 100000,
                 120000, 131072, 150000, 200000, 262144, 300001, 400000]))
REF = 1 << 19
shapes = [(1024, 4096), (4096, 1024), (512, 2048), (2048, 512), (256, 1024), (1024, 256), (128, 512), (512, 128),
          (64, 256), (256, 64), (1024, 8), (512, 8), (256, 8), (128, 8)]
bad_any = False
for ci, co in shapes:
    x = torch.randn(REF, ci, device=dev, dtype=torch.float16)
    w = (torch.randn(co, ci, device=dev) / ci ** 0.5).half()
    b = torch.randn(co, device=dev).half()
    ref = F.linear(x, w, b)
    bad = []
    for m in Ms:
        y = F.linear(x[:m], w, b)
        d = (y != ref[:m]).any(dim=1)
        del y
        if d.any():
            bad.append((m, int(d.sum())))
    bad_any |= bool(bad)
    print(f"{ci}->{co}: {'invariant' if not bad else 'DIFFERS at M=' + str(bad)}", flush=True)
    del x, ref
print(torch.cuda.get_device_name(0), "ALL INVARIANT" if not bad_any else "SOME DIFFER")
