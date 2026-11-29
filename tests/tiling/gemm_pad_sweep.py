"""Minimal test for the row padding of lean_decoder._linear_min_rows: for the decoder's Linear shapes,
pad M < P rows to P and compare each row with a large reference run, for several P; also check large
odd M (no padding). Prints the smallest P that is exact for every shape and M."""
import sys
import torch, torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
REF = 1 << (int(sys.argv[1]) if len(sys.argv) > 1 else 19)   # 18 on GPUs with less memory
small = [1, 2, 7, 100, 513, 1000, 2047, 4095, 4096, 4097, 6000, 8191, 8192, 10000, 16383, 16384, 30000, 32767]
large = [32768, 32769, 40001, 65535, 65536, 65537, 99999, 131071, 131072, 131073, 200003, 262145, 400001]
Ps = [4096, 8192, 16384, 32768, 65536]
shapes = [(1024, 4096, torch.float16), (4096, 1024, torch.float16), (512, 2048, torch.float16),
          (2048, 512, torch.float16), (256, 1024, torch.float16), (1024, 256, torch.float16),
          (128, 512, torch.float16), (512, 128, torch.float16), (1024, 8, torch.float16), (512, 8, torch.float16),
          (256, 8, torch.float16), (128, 8, torch.float16), (64, 7, torch.float32), (64, 6, torch.float32),
          (32, 1024, torch.float32)]
large = [m for m in large if m <= REF]
ok_P = set(Ps)
large_bad = []
for ci, co, dt in shapes:
    x = torch.randn(REF, ci, device=dev, dtype=dt)
    w = (torch.randn(co, ci, device=dev) / ci ** 0.5).to(dt)
    b = torch.randn(co, device=dev).to(dt)
    ref = F.linear(x, w, b)
    res = []
    for P in Ps:
        bad = []
        for m in small:
            if m >= P:
                y = F.linear(x[:m], w, b)
            else:
                pad = x.new_zeros((P, ci)); pad[:m] = x[:m]
                y = F.linear(pad, w, b)[:m]
            if not torch.equal(y, ref[:m]):
                bad.append(m)
            del y
        if bad:
            ok_P.discard(P)
        res.append(f"P={P}:{'ok' if not bad else bad}")
    lb = []
    for m in large:
        y = F.linear(x[:m], w, b)
        if not torch.equal(y, ref[:m]):
            lb.append(m)
        del y
    if lb:
        large_bad.append((ci, co, lb))
    print(f"{ci}->{co} {str(dt)[6:]}: {' '.join(res)} | large M differing: {lb or 'none'}", flush=True)
    del x, ref
print(torch.cuda.get_device_name(0), "exact P:", sorted(ok_P), "large-M issues:", large_bad)
