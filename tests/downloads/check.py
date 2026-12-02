"""CPU check of model_weights.py and the registry's status: no GPU, no torch (a stub stands in for it), no weights read.

Usage: python tests/downloads/check.py [--network]      (--network: real downloads from Hugging Face, 450 MB, in a
temporary cache: cancel, resume, a second download at the same time, no network, a gated repository without a token)
"""
import importlib.util
import os
import sys
import tempfile
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tmp = tempfile.TemporaryDirectory()
os.environ.update(HF_HOME=tmp.name, HF_HUB_OFFLINE="1")
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "TRIPOSG_WEIGHTS"):
    os.environ.pop(name, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
sys.modules.setdefault("torch", types.SimpleNamespace(version=types.SimpleNamespace(hip=None)))
import download_models
import model_weights as mw
from models.pixal3d import weights as pw
from stages.registry import Registry, discover

mw.ROOT, real_root = Path(tmp.name), mw.ROOT


def put(path, size):
    """A sparse file of that size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


def put_item(key):
    i = mw.ITEMS[key]
    if key == "pixal3d":
        for name, _, kept in pw.steps():
            put(pw._kept(i.location, name), kept)
        for f in ["pipeline.json", "moge/moge.json"] + [f"ckpts/{flow}.json" for flow in pw.FLOW_FILES]:
            put(i.location / f, 1)
    else:
        for name, size, _ in i.files:
            put(i.path(name), size)


# data: pins, pipelines, totals
for key, i in mw.ITEMS.items():
    assert i.key == key and i.revision and i.total_bytes > 0 and i.disk_bytes > 0 and i.peak_bytes >= i.disk_bytes, key
assert set(mw.CKPTS) >= set().union(*download_models.EXCLUDED.values())
total = {p: sum(mw.ITEMS[k].total_bytes for k in mw.pipeline_keys(p)) for p in mw.PIPELINES}
print("GB to download from zero:", {p: round(v / 1e9, 2) for p, v in total.items()},
      {k: round(mw.ITEMS[k].total_bytes / 1e9, 2) for k in ("trellis2_shape_enc", "triposg", "pixal3d")})
px = mw.ITEMS["pixal3d"]
print("Pixal3D GB: download", px.total_bytes / 1e9, "kept", px.disk_bytes / 1e9, "peak", px.peak_bytes / 1e9)

# status: nothing there -> "download"; present -> "ready", in the same process; a package missing -> "unavailable"
real = importlib.util.find_spec
importlib.util.find_spec = lambda name, package=None: real(name, package) or True
reg = discover(Registry())
assert not reg.errors, reg.errors
specs = [s for stage in ("background", "shape", "texture") for s in reg.list(stage, only_available=False)]
assert all(s.status().state == "download" and not s.check()[0] for s in specs), [(s.key, s.status()) for s in specs]
assert not reg.list("shape") and not reg.list("texture")
spec = {(s.stage, s.key): s for s in specs}
run = [spec["background", "birefnet"], spec["shape", "trellis2_512"], spec["texture", "trellis2"]]
p = mw.plan(run)
assert p.download_bytes == total["512"] and len({i.key for i in p.missing}) == len(p.missing), p     # shared ones once
assert [i.key for i in p.gated] == ["dinov3"] and p.disks[0][1] == total["512"]
pixal = [spec["background", "birefnet_fp32"], spec["shape", "pixal3d"], spec["texture", "pixal3d"]]
assert mw.plan(pixal).download_bytes < px.total_bytes + total["512"]
m = spec["texture", "trellis2_mesh"]
assert {i.key for i in mw.plan([m], {"trellis2_mesh": {"resolution": 512}}).missing} >= {"trellis2_tex_512"}
assert {i.key for i in mw.plan([m], {"trellis2_mesh": {"resolution": 1024}}).missing} >= {"trellis2_tex_1024"}

for k in mw.pipeline_keys("1024_cascade"):
    put_item(k)
states = {(s.stage, s.key): s.status().state for s in specs}
assert states["shape", "trellis2_1024_cascade"] == states["shape", "trellis2_1024"] == states["texture", "trellis2"] \
    == states["background", "birefnet"] == "ready" and states["shape", "trellis2_512"] == states["shape", "pixal3d"] == "download"
assert [i.key for i in mw.plan([spec["shape", "trellis2_512"]]).missing] == ["trellis2_tex_512"]
assert [i.key for i in spec["texture", "trellis2_mesh"].status().missing] == ["trellis2_shape_enc"]
put_item("trellis2_shape_enc")
put_item("pixal3d")
put_item("triposg")
assert all(spec[k].status().state == "ready" for k in (("texture", "trellis2_mesh"), ("shape", "pixal3d"), ("shape", "triposg")))
importlib.util.find_spec = lambda name, package=None: None if name == "moge" else real(name, package) or True
st = spec["shape", "pixal3d"].status()
assert st.state == "unavailable" and "moge" in st.reason, st
importlib.util.find_spec = real

# partial downloads are subtracted, conversions resume at the right step
name, size, sha = mw.ITEMS["birefnet"].files[-1]
(mw.ITEMS["birefnet"].path(name)).unlink()
put(mw.ITEMS["birefnet"]._folder() / "blobs" / f"{sha}.incomplete", 100_000_000)
assert mw.ITEMS["birefnet"].download_bytes == size - 100_000_000
last = f"ckpts/{pw.FLOW_FILES[-1]}.safetensors"
(px.location / last).unlink()
assert px.download_bytes == pw.DOWNLOADS[last][0]
assert px.required_bytes() == (pw.DOWNLOADS[last][0] + pw.DOWNLOADS[last][2], pw.DOWNLOADS[last][2]), px.required_bytes()
put(px.location / "_fp32" / ".cache/huggingface/download/ckpts" / f"x.{pw.DOWNLOADS[last][1]}.incomplete", 2_000_000_000)
assert px.download_bytes == pw.DOWNLOADS[last][0] - 2_000_000_000

# no space: refused before anything starts
real_disk, mw._disk = mw._disk, lambda path: (1, 10_000_000)
assert not mw.plan_items([px]).enough
try:
    next(mw.fetch([px])); raise SystemExit("not refused")
except mw.DownloadError as e:
    assert e.kind == "disk", e.kind
    print("disk:", e)
mw._disk = real_disk
print("offline PASS")

if "--network" in sys.argv:
    mw.ROOT = real_root
    (mw.ITEMS["birefnet"]._folder() / "blobs" / f"{sha}.incomplete").unlink()

    def run_fetch(keys, stop_at=None, env=None):
        cancel, kind, seen, old = threading.Event(), None, [], dict(os.environ)
        os.environ.update(env or {})
        try:
            for p in mw.fetch([mw.ITEMS[k] for k in keys], cancel):
                seen.append(p)
                if stop_at is not None and p.done_bytes >= stop_at:
                    cancel.set()
        except mw.DownloadError as e:
            kind = e.kind
            print(f"{kind}: {e}")
        finally:
            os.environ.clear()
            os.environ.update(old)
        return kind, seen

    import shutil
    shutil.rmtree(mw.ITEMS["birefnet"]._folder())
    shutil.rmtree(mw.ITEMS["dinov3"]._folder())
    assert run_fetch(["dinov3"])[0] == "gated"
    assert run_fetch(["birefnet"], env={"HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"})[0] == "network"
    kind, seen = run_fetch(["birefnet"], stop_at=100_000_000)
    left = mw.ITEMS["birefnet"].download_bytes
    assert kind == "cancelled" and left <= mw.ITEMS["birefnet"].total_bytes - 100_000_000, (kind, left)
    from filelock import FileLock
    with FileLock(str(mw.hub_cache() / ".trellis2-download.lock")):
        assert run_fetch(["birefnet"])[0] == "busy"
    kind, seen = run_fetch(["birefnet"])
    assert kind is None and seen[0].total_bytes == left and mw.ITEMS["birefnet"].present(), (kind, left, seen[0])
    assert seen[-1].done_bytes == seen[-1].total_bytes, seen[-1]
    assert spec["background", "birefnet_fp32"].status().state == "ready"
    print("resumed with", left, "bytes left;", len(seen), "progress steps; network PASS")
tmp.cleanup()
