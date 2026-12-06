"""CPU check of the TripoSG safetensors reader and of the local-folder availability test (no GPU, no real weights).

Usage: python tests/triposg/safetensors_check.py
Checks: a complete file gives the values and dtypes of the reference reader (safetensors package) for F32/F16/BF16, with
`keep`, empty and scalar tensors; a file truncated inside the last tensor, before it, in the header, extended, with a
range outside the file or a size that does not match shape x dtype fails with the file and the tensor named (the old
reader returned [1, 2, 0, 0] for a float32 [1, 2, 3, 4] cut by 8 bytes); the load is still tensor by tensor (no read is
larger than the largest tensor); TRIPOSG_WEIGHTS with a truncated file is reported unavailable, a complete one available.
"""
import builtins, json, os, struct, sys, tempfile
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import stages.triposg as T
from stages.triposg.pipeline import read_safetensors

tmp = Path(tempfile.mkdtemp())
tensors = {"a.f32": torch.arange(1, 5, dtype=torch.float32), "b.f16": torch.randn(3, 5).half(),
           "c.bf16": torch.randn(7).bfloat16(), "d.scalar": torch.tensor(2.5), "e.empty": torch.zeros(0, 3),
           "last.weight": torch.randn(4, 4)}
full = tmp / "full.safetensors"
save_file(tensors, str(full))
raw = full.read_bytes()


def expect_fail(data, tensor, label, name="x.safetensors"):
    p = tmp / name
    p.write_bytes(data)
    try:
        read_safetensors(p, "cpu", torch.float32)
    except ValueError as e:
        assert name in str(e) and (tensor is None or repr(tensor) in str(e)), (label, str(e))
        print(f"  {label}: {e}")
        return
    raise SystemExit(f"{label}: accepted a damaged file")


# 1. a complete file = the reference reader (values, dtype after the cast; the cast is the loader's own)
ref = load_file(str(full))
for dtype in (torch.float32, torch.float16):
    got = read_safetensors(full, "cpu", dtype)
    assert set(got) == set(ref), set(got) ^ set(ref)
    for k in ref:
        assert got[k].dtype == dtype and got[k].shape == ref[k].shape and torch.equal(got[k], ref[k].to(dtype)), k
sub = read_safetensors(full, "cpu", torch.float32, keep=lambda k: k.startswith("a."))
assert list(sub) == ["a.f32"]
print("complete file: identical to the reference reader")

# 2. damaged files, last tensor = the one with the highest offset
header = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]]); header.pop("__metadata__", None)
last = max(header, key=lambda k: header[k]["data_offsets"][0]); lo, hi = header[last]["data_offsets"]
base = len(raw) - hi
expect_fail(raw[:-8], last, "cut inside the last tensor (8 bytes)")
expect_fail(raw[:-1], last, "cut inside the last tensor (1 byte)")
expect_fail(raw[:base + lo], last, "cut before the last tensor")
expect_fail(raw[:(8 + base) // 2], None, "cut inside the header")
expect_fail(raw[:4], None, "cut inside the length field")
expect_fail(raw + b"\0\0", None, "extra bytes")


def with_header(mod):
    h = json.loads(json.dumps(header)); mod(h)
    hb = json.dumps(h).encode()
    return struct.pack("<Q", len(hb)) + hb + raw[base:]


expect_fail(with_header(lambda h: h[last].update(data_offsets=[lo, hi + 64])), last, "range outside the file")
expect_fail(with_header(lambda h: h[last].update(shape=[4, 5])), last, "shape does not match the range")
expect_fail(with_header(lambda h: h[last].update(dtype="F64")), last, "unsupported dtype")
expect_fail(with_header(lambda h: h["a.f32"].update(data_offsets=[1, 17])), "a.f32", "gap / overlap between tensors")
expect_fail(with_header(lambda h: h[last].pop("data_offsets")), None, "entry without offsets")
print("damaged files rejected")

# 3. still tensor by tensor: no read larger than the largest tensor, and the header is read once, not the data
reads = []
class Spy:
    def __init__(self, f): self.f = f
    def readinto(self, b): reads.append(len(b)); return self.f.readinto(b)
    def __getattr__(self, n): return getattr(self.f, n)
    def __enter__(self): self.f.__enter__(); return self
    def __exit__(self, *a): return self.f.__exit__(*a)
real_open = builtins.open
builtins.open = lambda p, m="r", *a, **k: Spy(real_open(p, m, *a, **k)) if str(p) == str(full) and "b" in m else real_open(p, m, *a, **k)
try:
    read_safetensors(full, "cpu", torch.float32)
finally:
    builtins.open = real_open
biggest = max(v.numel() * v.element_size() for v in tensors.values())
assert reads and max(reads) <= biggest and sum(reads) == len(raw) - base, (reads, biggest)
print("progressive load kept: %d reads, largest %d bytes (largest tensor %d)" % (len(reads), max(reads), biggest))

# 4. local folder: availability looks at the sizes declared by the headers
folder = tmp / "weights"
for f in T.FILES:
    p = folder / f; p.parent.mkdir(parents=True, exist_ok=True)
    if f.endswith(".safetensors"):
        save_file({"w": torch.arange(1, 5, dtype=torch.float32)}, str(p))
    else:
        p.write_text("{}")
os.environ[T.ENV] = str(folder)
assert T.weights_dir() == str(folder)
victim = folder / "transformer/diffusion_pytorch_model.safetensors"
good = victim.read_bytes()
victim.write_bytes(good[:-8])
assert T.weights_dir() is None, "truncated local weights counted as available"
ok, why = T._available()
assert not ok and T.ENV in why and "truncated" in why, why
victim.write_bytes(good)
assert T.weights_dir() == str(folder)
(folder / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"")
assert T.weights_dir() is None
print("local folder: truncated file -> unavailable:", why)
print("PASS")
