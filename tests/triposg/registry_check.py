"""CPU check of the TripoSG registry integration: the networks are replaced by a stub (no GPU, no weights read).

Usage: TRIPOSG_WEIGHTS=<folder with the TripoSG weights> python tests/triposg/registry_check.py
Checks: discovery, availability, the ShapeGenerator protocol, the stage-2 artifact (mesh.glb, preview.glb, meta.json,
no state), the interchange frame (centred, longest side 1, no axis swap), options and the default shape model; that a
missing package makes the model unavailable with the command to install it; that the pins equal requirements-lock.txt;
that the availability check imports neither torch nor scikit-image.
"""
import importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.registry import Registry, ShapeParams, ShapeGenerator, discover, FRAME
import stages.triposg as T
import stages.triposg.pipeline as P

calls = {}
class Stub:
    def __init__(self, path, device, dtype, log): calls["init"] = (path, device, str(dtype))
    def encode_image(self, img): calls["img"] = img.size; return "emb"
    def sample(self, emb, seed, steps, guidance): calls["sample"] = (seed, steps, guidance); return "lat"
    def decode(self, lat):
        import trimesh
        m = trimesh.creation.box(extents=(0.4, 1.0, 0.2)); m.apply_translation((0.3, -0.2, 0.1))
        return np.asarray(m.vertices, np.float32) * 1.7, np.asarray(m.faces), None
P.TripoSG = Stub

reg = discover(Registry())
spec = reg.get("shape", "triposg")
assert reg.default("shape").key == "trellis2_512", reg.default("shape").key
assert spec.check() == (True, ""), spec.check()
gen = reg.instance("shape", "triposg", None)
assert isinstance(gen, ShapeGenerator)

with tempfile.TemporaryDirectory() as d:
    from stages.artifacts import Job
    from stages.registry import Runtime
    job = Job(Path(d), reg, Runtime())
    Image.new("RGB", (300, 400), "gray").save(Path(d) / "input.png")
    bg = Path(d) / "background" / "birefnet"; bg.mkdir(parents=True)
    rgba = Image.new("RGBA", (300, 400), (0, 0, 0, 0)); rgba.paste((200, 50, 50, 255), (100, 100, 200, 350))
    rgba.save(bg / "rgba.png"); (bg / "meta.json").write_text(json.dumps({"stage": "background", "model": "birefnet"}))
    folder = job.run_shape("triposg", ShapeParams(seed=7, extra={"guidance": 5.0}), background=bg)
    meta = json.loads((Path(folder) / "meta.json").read_text())
    import trimesh
    m = trimesh.load(Path(folder) / "mesh.glb", force="mesh")
    lo, hi = m.bounds
    print("folder", Path(folder).name, "files", sorted(p.name for p in Path(folder).iterdir()))
    print("bounds", lo.round(4), hi.round(4), "calls", calls)
    print("meta keys", sorted(meta), "info", meta.get("info"), "faces", meta.get("faces"))
    assert np.allclose((lo + hi) / 2, 0, atol=1e-6) and np.isclose((hi - lo).max(), 1, atol=1e-6)
    assert np.allclose(hi - lo, np.array([0.4, 1.0, 0.2]), atol=1e-5), hi - lo     # no axis swap (frame kept)
    assert calls["sample"] == (7, 50, 5.0) and calls["init"][1] == "cuda"
    assert not (Path(folder) / "state.pt").exists()
    try:
        gen.generate(rgba, ShapeParams(extra={"guidanc": 3}), None); raise SystemExit("unknown option accepted")
    except ValueError as e:
        print("unknown option rejected:", e)
# the pins of the availability message are the lock's
lock = (Path(__file__).resolve().parents[2] / "requirements-lock.txt").read_text().split()
assert all(pin in lock for pin in T.PACKAGES.values()), [p for p in T.PACKAGES.values() if p not in lock]
# a missing package: unavailable, with the command; each one alone and all together
real = importlib.util.find_spec
for gone in [{n} for n in T.PACKAGES] + [set(T.PACKAGES)]:
    importlib.util.find_spec = lambda name, package=None: None if name in gone else real(name, package)
    try:
        ok, why = spec.check()
    finally:
        importlib.util.find_spec = real
    assert not ok and "uv pip install" in why and all((T.PACKAGES[n] in why) == (n in gone) for n in T.PACKAGES), (gone, why)
print("missing packages reported:", why)
# the check itself is cheap: it loads neither torch nor the packages it looks for
code = ("import sys; import stages.triposg as T; T._available(); "
        "print([m for m in ('torch', 'numpy', 'skimage', 'tifffile', 'lazy_loader', 'transformers') if m in sys.modules])")
loaded = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True,
                        capture_output=True, text=True).stdout.strip()
assert loaded == "[]", loaded
os.environ[T.ENV] = "/nonexistent"
ok, why = spec.check()
assert not ok and "weights not downloaded" in why and "missing Python packages" not in why, why
print("frame", FRAME, "PASS")
