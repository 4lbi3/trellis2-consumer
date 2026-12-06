"""CPU check of model_weights.py and the registry's status: no GPU, no torch (a stub stands in for it), no weights read.

Usage: python tests/downloads/check.py [--network]      (--network: real downloads from Hugging Face, 450 MB, in a
temporary cache: cancel, resume, a second download at the same time, no network, a TLS connection cut in the middle, a gated
repository without a token)
"""
import importlib.util
import os
import shutil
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
for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(name, None)            # torch is the stub below: masks meant for the real one do not apply
# a CUDA build that sees its GPU: the registry tells apart the weights to download and a model that cannot start
GPU = types.SimpleNamespace(is_available=lambda: True)
sys.modules.setdefault("torch", types.SimpleNamespace(version=types.SimpleNamespace(hip=None, cuda="12.8"), cuda=GPU))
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


# one pipeline for a whole run. TripoSG + texture on its mesh, empty disk: TripoSG, the shape encoder and ONE pipeline
tripo = [spec["background", "birefnet"], spec["shape", "triposg"], m]
for extra, p, other in (({}, "1024", "512"), ({"resolution": 1024}, "1024", "512"), ({"resolution": 512}, "512", "1024")):
    got = mw.plan(tripo, {"trellis2_mesh": extra} if extra else None)
    keys = {i.key for i in got.missing}
    assert keys == {"triposg", "trellis2_shape_enc", *mw.pipeline_keys(p)} and f"trellis2_tex_{other}" not in keys, (extra, keys)
    assert got.download_bytes == mw.ITEMS["triposg"].total_bytes + mw.ITEMS["trellis2_shape_enc"].total_bytes + total[p]
    print(f"TripoSG + trellis2_mesh {extra or 'no options'}, empty disk: pipeline {p}, {got.download_bytes / 1e9:.2f} GB")
assert mw.plan([spec["background", "birefnet"]]).download_bytes == total["512"]     # on its own: 512
assert mw.plan([spec["background", "birefnet"], spec["shape", "trellis2_1024"]]).download_bytes == total["1024"]
assert mw.plan([spec["background", "birefnet"], spec["shape", "trellis2_1024_cascade"], spec["texture", "trellis2"]]
               ).download_bytes == total["1024_cascade"]
# everything present at 512: nothing to download, unless 1024 is asked for, and then only its two models
for k in mw.pipeline_keys("512") + ("triposg", "trellis2_shape_enc"):
    put_item(k)
assert mw.plan(tripo).ready and mw.plan(tripo, {"trellis2_mesh": {"resolution": 512}}).ready
got = mw.plan(tripo, {"trellis2_mesh": {"resolution": 1024}})
assert {i.key for i in got.missing} == {"trellis2_shape_1024", "trellis2_tex_1024"}, got.missing
print(f"same run with everything at 512: nothing to download; at 1024: {got.download_bytes / 1e9:.2f} GB")
shutil.rmtree(mw.hub_cache())
assert mw.plan(tripo).missing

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

# a connection that drops in the middle, against a local server that stands in for Hugging Face: "network", the partial
# file is kept, and the next call asks for the rest of it
mw.ROOT = real_root                       # fetch() starts model_weights.py from there
import array
import http.server
import struct
import socket
bi, CUT, ranges = mw.ITEMS["birefnet"], 30_000_000, []
content = lambda start, end: array.array("Q", range(start // 8, end // 8 + 1)).tobytes()[start % 8:][:end - start]
shutil.rmtree(bi._folder())


class Server(http.server.BaseHTTPRequestHandler):
    how = "close"

    def log_message(self, *a):
        pass

    def reply(self, body):
        name = self.path.split(f"/resolve/{bi.revision}/")[1]
        size, sha = next((s, h) for n, s, h in bi.files if n == name)
        start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0])
        self.send_response(206 if start else 200)
        for k, v in (("ETag", f'"{sha or name}"'), ("X-Repo-Commit", bi.revision), ("Content-Length", str(size - start)),
                     ("Content-Range", f"bytes {start}-{size - 1}/{size}")):
            self.send_header(k, v)
        self.end_headers()
        if body:
            if sha:
                ranges.append(start)
            self.wfile.write(content(start, min(start + CUT, size)) if sha else b"\0" * size)
            self.wfile.flush()
            if sha:
                if self.how == "reset":    # RST instead of a regular close
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.connection.close()

    def do_HEAD(self):
        self.reply(False)

    def do_GET(self):
        self.reply(True)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
server.handle_error = lambda *a: None
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}"
for Server.how in ("close", "reset"):
    had = bi.fetched_bytes()
    try:
        for _ in mw.fetch([bi]):
            pass
        raise SystemExit("not cut")
    except mw.DownloadError as e:
        print(f"cut ({Server.how}): {e.kind}: {e}; partial {bi.fetched_bytes()} bytes, ranges asked {ranges}")
        assert e.kind == "network", e.kind
    # nothing is lost. A regular close also keeps new data; a reset may not (on native Windows no new byte was kept), so it
    # only has to keep what was there
    assert bi.fetched_bytes() > had if Server.how == "close" else bi.fetched_bytes() >= had, (had, bi.fetched_bytes())
    part = bi._folder() / "blobs" / f"{bi.files[-1][2]}.incomplete"
    data = part.read_bytes()               # byte for byte the start of the file: the resume writes at the right place
    assert data and data == content(0, len(data)), len(data)
    assert bi.fetched_bytes() == len(data) + sum(size for _, size, h in bi.files if not h)
    assert ranges[-1] == had - (had and sum(size for _, size, h in bi.files if not h)), (ranges, had)
assert ranges[0] == 0 and ranges[-1] > 0, ranges
del os.environ["HF_ENDPOINT"]
for module in ("httpx", "httpcore"):       # huggingface_hub 1.x: the same errors with other classes
    e = type("RemoteProtocolError", (Exception,), {"__module__": module})("peer closed connection")
    assert mw._classify(e, bi)[0] == "network", module
assert mw._classify(ValueError("x"), bi)[0] == "other"
help_ = mw.ITEMS["dinov3"].gate_help
assert mw.ITEMS["dinov3"].gate_url in help_ and "hf auth login" in help_ and "DINOv3 License" in help_ and not bi.gate_help
server.shutdown()
shutil.rmtree(bi._folder())

# Runtime.prepare_gpu: the allocator cap and CUDA init once, and only when there is no engine
from stages.registry import Runtime
calls, had_engine = [], sys.modules.get("engine")
sys.modules["engine"] = types.SimpleNamespace(limit_gpu_memory=lambda: calls.append("cap"))
sys.modules["torch"].cuda = types.SimpleNamespace(init=lambda: calls.append("init"), is_available=lambda: True)
rt = Runtime()
rt.prepare_gpu(), rt.prepare_gpu()
assert calls == ["cap", "init"], calls
rt = Runtime()
rt.set_engine(object())
rt.prepare_gpu()
assert calls == ["cap", "init"], calls
del sys.modules["engine"]
sys.modules["torch"].cuda = GPU
if had_engine is not None:
    sys.modules["engine"] = had_engine
print("offline PASS")

if "--network" in sys.argv:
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

    shutil.rmtree(mw.ITEMS["dinov3"]._folder())
    assert run_fetch(["dinov3"])[0] == "gated"
    assert run_fetch(["birefnet"], env={"HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"})[0] == "network"
    # a TLS connection cut in the middle: a CONNECT proxy that drops everything after 60 MB
    import select
    passed = [0]

    class Proxy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_CONNECT(self):
            host, port = self.path.split(":")
            if passed[0] >= 60_000_000:
                return self.send_error(502)
            up = socket.create_connection((host, int(port)))
            self.send_response(200)
            self.end_headers()
            while passed[0] < 60_000_000:
                for a in select.select([self.connection, up], [], [], 30)[0]:
                    data = a.recv(65536)
                    if not data:
                        return up.close()
                    (up if a is self.connection else self.connection).sendall(data)
                    passed[0] += len(data)
            up.close()

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    proxy.handle_error = lambda *a: None
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{proxy.server_port}"
    assert run_fetch(["birefnet"], env={"HTTPS_PROXY": url, "https_proxy": url})[0] == "network"
    assert mw.ITEMS["birefnet"].fetched_bytes() > 10_000_000
    print("TLS connection cut: partial", mw.ITEMS["birefnet"].fetched_bytes())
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
