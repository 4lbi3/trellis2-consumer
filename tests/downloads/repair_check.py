"""CPU check of an incomplete or damaged TRELLIS.2 cache: the app starts, the plan asks for what is missing or damaged,
and the download repairs it. No GPU, no weights: sparse files with the real sizes, and a local HTTP server that stands
in for Hugging Face (the real download child, the real huggingface_hub).

Cases: empty cache; snapshot without pipeline.json (a download cut before it); pipeline.json truncated to one byte;
pipeline.json of the right size but not JSON; a small file of a checkpoint truncated; a large file of the wrong size;
a valid cache. Each repair must fetch only the damaged file, keep the others as they are and end in the same state as a
clean installation.

Usage: python tests/downloads/repair_check.py
"""
import hashlib
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tmp = tempfile.TemporaryDirectory()
os.environ.update(HF_HOME=str(Path(tmp.name) / "hf"), HF_HUB_OFFLINE="1", HIP_VISIBLE_DEVICES="-1",
                  CUDA_VISIBLE_DEVICES="-1", GRADIO_ANALYTICS_ENABLED="False")
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "TRIPOSG_WEIGHTS", "HF_ENDPOINT"):
    os.environ.pop(name, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
# nothing reaches the real network: any request that does not go to the local server goes to a closed port
for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ[name] = "http://127.0.0.1:9"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"

import app
import engine
import model_weights as mw
from download_models import PIPELINES

CONFIG = mw.ITEMS["trellis2_config"]
MANIFEST_SIZE = CONFIG.files[0][1]
MANIFEST = json.dumps({"name": "Trellis2ImageTo3DPipeline", "args": {"models": {
    k: i.files[1][0][:-len(".safetensors")] for k, i in mw.CKPTS.items()}}}).ljust(MANIFEST_SIZE).encode()
assert len(MANIFEST) == MANIFEST_SIZE
# a small "large" file with a known SHA-256: the large-file path of Item.fetch on a few bytes
BIG = bytes(range(256)) * 40
BIG_ITEM = mw.Item("test_big", "Test checkpoint", mw.TRELLIS,
                   (("ckpts/test_big.safetensors", len(BIG), hashlib.sha256(BIG).hexdigest()),), "MIT")


def body(repo, name):
    """What the server sends for a file of a repository: pipeline.json and the large test file have real content, the
    other small files are zeros of their size."""
    if repo == mw.TRELLIS and name == "pipeline.json":
        return MANIFEST
    if repo == mw.TRELLIS and name == BIG_ITEM.files[0][0]:
        return BIG
    item = next(i for i in mw.ITEMS.values() if i.repo == repo and any(n == name for n, _, _ in i.files))
    return b"\0" * next(s for n, s, _ in item.files if n == name)


def etag(repo, name):
    return hashlib.sha1(f"{repo}/{name}".encode()).hexdigest()


requests = []                             # (method, repo, file) of every request


class Server(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, send):
        repo, rest = self.path.lstrip("/").split("/resolve/", 1)
        revision, name = rest.split("/", 1)
        requests.append((self.command, repo, name))
        data = body(repo, name)
        self.send_response(200)
        for k, v in (("ETag", f'"{etag(repo, name)}"'), ("X-Repo-Commit", revision),
                     ("Content-Length", str(len(data)))):
            self.send_header(k, v)
        self.end_headers()
        if send:
            self.wfile.write(data)

    def do_HEAD(self):
        self.reply(False)

    def do_GET(self):
        self.reply(True)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
server.handle_error = lambda *a: None
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}"     # read by the download child only


# ----------------------------------------------------------------------------- the cache, as huggingface_hub keeps it

def put_file(item, name, data=None, size=None):
    """A blob named by its ETag and the snapshot's relative symlink to it, as huggingface_hub leaves a finished file
    (data, or a sparse file of `size` bytes)."""
    blob = item._folder() / "blobs" / etag(item.repo, name)
    blob.parent.mkdir(parents=True, exist_ok=True)
    with open(blob, "wb") as f:
        if data is not None:
            f.write(data)
        else:
            f.truncate(size)
    link = item.path(name)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(blob, link.parent))


def put_item(key, skip=()):
    item = mw.ITEMS[key]
    for name, size, _ in item.files:
        if name in skip:
            continue
        put_file(item, name, MANIFEST if (key, name) == ("trellis2_config", "pipeline.json") else None, size)


ALL = list(dict.fromkeys(k for p in PIPELINES for k in mw.pipeline_keys(p)))


def reset(skip=()):
    shutil.rmtree(mw.hub_cache(), ignore_errors=True)
    for key in ALL:
        put_item(key, skip if key == "trellis2_config" else ())


def state():
    """{file in the cache: (inode, mtime, size)} of every snapshot file: what a repair must leave as it was."""
    out = {}
    for key in ALL:
        i = mw.ITEMS[key]
        for name, _, _ in i.files:
            p = i.path(name)
            if os.path.exists(p):
                st = os.stat(p)
                out[(key, name)] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return out


def ready_state():
    """What a ready installation looks like from the app: the plan of each pipeline, the pipelines it can load, the
    manifest's bytes."""
    path = CONFIG.path("pipeline.json")
    return ({p: [i.key for i in mw.missing(mw.pipeline_keys(p))] for p in PIPELINES}, engine.available_pipelines(),
            path.read_bytes() if path.exists() else None)


def fetch(items):
    """(error kind or None, requests sent) of a download through the real child process."""
    del requests[:]
    try:
        for _ in mw.fetch(items):
            pass
        return None, list(requests)
    except mw.DownloadError as e:
        print(f"    download: {e.kind}: {e}")
        return e.kind, list(requests)


class Launched(Exception):
    pass


def start_app():
    """app.main() up to the launch of the web UI (the UI is built; the engine is a stub). Returns the pipelines the
    engine was built with, [] without an engine."""
    built = []

    class FakeEngine:
        def __init__(self, pipelines, stream=True, **kw):
            self.stream = stream
            built.extend(pipelines)
            self.pipe = type("P", (), {"models": {}})()

    def launch(self, *a, **kw):
        raise Launched()
    import gradio
    import stages.registry as registry
    real = app.Engine, gradio.Blocks.launch, sys.argv, registry.gpu_visible
    # the GPU is hidden from this process (see above); the app is checked as on a machine that has one
    app.Engine, gradio.Blocks.launch, registry.gpu_visible = FakeEngine, launch, lambda: (True, "")
    sys.argv = ["app.py", "--outputs", str(Path(tmp.name) / "out"), "--staged-outputs", str(Path(tmp.name) / "st"),
                "--gallery", str(Path(tmp.name) / "out")]
    try:
        app.main()
        raise AssertionError("the web UI was not launched")
    except Launched:
        return built
    finally:
        app.Engine, gradio.Blocks.launch, sys.argv, registry.gpu_visible = real


# ----------------------------------------------------------------------------- the cases

results = []


def case(name):
    def run(fn):
        print(f"[{name}]")
        try:
            fn()
            results.append((name, "PASS", ""))
            print("    PASS")
        except Exception as e:
            results.append((name, "FAIL", f"{type(e).__name__}: {e}"))
            traceback.print_exc(limit=-2)
            print(f"    FAIL {type(e).__name__}: {e}")
    return run


# the reference: a clean installation, every file downloaded (pipeline.json from the server, the others sparse)
reset(skip=("pipeline.json",))
assert fetch([CONFIG])[0] is None, "a clean download of pipeline.json failed"
CLEAN = ready_state()
assert CLEAN[1] == list(PIPELINES) and not any(CLEAN[0].values()) and CLEAN[2] == MANIFEST, CLEAN


@case("empty cache: the app opens without an engine, the plan asks for everything")
def _():
    shutil.rmtree(mw.hub_cache(), ignore_errors=True)
    assert engine.available_pipelines() == []
    assert start_app() == []
    for p in PIPELINES:
        assert [i.key for i in mw.missing(mw.pipeline_keys(p))] == list(mw.pipeline_keys(p)), p


@case("snapshot without pipeline.json: the app opens, the plan asks for it, the download adds only it")
def _():
    reset(skip=("pipeline.json",))
    assert engine.available_pipelines() == []
    assert start_app() == []
    assert {i.key for p in PIPELINES for i in mw.missing(mw.pipeline_keys(p))} == {"trellis2_config"}
    before = state()
    kind, sent = fetch([CONFIG])
    assert kind is None, kind
    assert {name for _, _, name in sent} == {"pipeline.json"}, sent
    after = state()
    assert {k: v for k, v in after.items() if k != ("trellis2_config", "pipeline.json")} == before
    assert ready_state() == CLEAN, ready_state()
    assert sorted(start_app()) == sorted(PIPELINES)


@case("pipeline.json truncated to '{': the app opens, the plan asks for it, the download repairs it")
def _():
    reset()
    put_file(CONFIG, "pipeline.json", b"{")
    assert engine.available_pipelines() == []
    assert start_app() == []
    assert [i.key for i in mw.missing(mw.pipeline_keys("512"))] == ["trellis2_config"]
    before = state()
    kind, sent = fetch([CONFIG])
    assert kind is None, f"repair failed ({kind}), {len(sent)} HTTP requests; on disk " \
        f"{CONFIG.path('pipeline.json').read_bytes()[:8]!r}"
    assert {name for _, _, name in sent} == {"pipeline.json"}, sent
    after = state()
    assert {k: v for k, v in after.items() if k != ("trellis2_config", "pipeline.json")} == \
        {k: v for k, v in before.items() if k != ("trellis2_config", "pipeline.json")}
    assert ready_state() == CLEAN, ready_state()


@case("pipeline.json truncated, download without starting the app first (the size alone guides the repair)")
def _():
    reset()
    put_file(CONFIG, "pipeline.json", b"{")
    kind, sent = fetch([CONFIG])
    assert kind is None and {name for _, _, name in sent} == {"pipeline.json"}, (kind, sent)
    assert ready_state() == CLEAN


@case("cache without symlinks (as on Windows): a truncated copy and a stale blob of the same name, repaired")
def _():
    reset()
    link = CONFIG.path("pipeline.json")
    blob = CONFIG._folder() / "blobs" / etag(CONFIG.repo, "pipeline.json")
    link.unlink()
    link.write_bytes(b"{")                # the snapshot holds a copy, not a link
    blob.write_bytes(b"{")                # and the blob that names the same content is damaged too
    kind, sent = fetch([CONFIG])
    assert kind is None and {name for _, _, name in sent} == {"pipeline.json"}, (kind, sent)
    assert ready_state() == CLEAN


@case("pipeline.json of the right size but not JSON: the app opens and the plan asks for a repair")
def _():
    reset()
    put_file(CONFIG, "pipeline.json", b"\0" * MANIFEST_SIZE)
    assert engine.available_pipelines() == []
    assert start_app() == []
    assert [i.key for i in mw.missing(mw.pipeline_keys("512"))] == ["trellis2_config"]
    kind, sent = fetch([CONFIG])
    assert kind is None and {name for _, _, name in sent} == {"pipeline.json"}, (kind, sent)
    assert ready_state() == CLEAN


@case("a checkpoint's small config truncated: only it is fetched again, its large file is kept")
def _():
    reset()
    item = mw.CKPTS["shape_slat_flow_model_512"]
    small, large = item.files[0][0], item.files[1][0]
    put_file(item, small, b"{")
    assert not item.present() and "512" not in [p for p in engine.available_pipelines()
                                                if not mw.missing(mw.pipeline_keys(p))]
    before = state()
    kind, sent = fetch([item])
    assert kind is None and {name for _, _, name in sent} == {small}, (kind, sent)
    assert item.present() and state()[(item.key, large)] == before[(item.key, large)]
    assert ready_state() == CLEAN


@case("a large file of the wrong size: fetched again and checked against its SHA-256")
def _():
    import huggingface_hub
    from huggingface_hub import constants
    reset()
    name = BIG_ITEM.files[0][0]
    put_file(BIG_ITEM, name, BIG[:100])
    assert not BIG_ITEM.present() and BIG_ITEM.download_bytes == len(BIG), BIG_ITEM.download_bytes
    # Item.fetch in this process (the child only knows the real items): online, from the local server
    real = huggingface_hub.hf_hub_download, constants.HF_HUB_OFFLINE
    huggingface_hub.hf_hub_download = lambda *a, **kw: real[0](*a, endpoint=os.environ["HF_ENDPOINT"], **kw)
    constants.HF_HUB_OFFLINE = False
    del requests[:]
    try:
        BIG_ITEM.fetch(lambda *a: None)
    finally:
        huggingface_hub.hf_hub_download, constants.HF_HUB_OFFLINE = real
    assert BIG_ITEM.present() and BIG_ITEM.path(name).read_bytes() == BIG, requests
    assert {n for _, _, n in requests} == {name}, requests


@case("valid cache: every pipeline loads, nothing to download, no request")
def _():
    reset()
    assert ready_state() == CLEAN
    kind, sent = fetch([mw.ITEMS[k] for k in ALL])
    assert kind is None and not sent, (kind, sent)
    assert sorted(start_app()) == sorted(PIPELINES)


server.shutdown()
print()
for name, outcome, why in results:
    print(f"{outcome}  {name}" + (f"\n      {why}" if why else ""))
failed = [r for r in results if r[1] != "PASS"]
print("repair_check:", "ok" if not failed else f"{len(failed)} of {len(results)} FAILED")
tmp.cleanup()
sys.exit(1 if failed else 0)
