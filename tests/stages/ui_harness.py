"""Helpers of the CPU checks of the web UI (history_check.py, job_check.py, texture_needs_check.py,
export_device_check.py): the whole web UI built on temporary folders, its Gradio callbacks called as registered (the
functions the server runs on an event), job folders written by hand and models replaced by instrumented ones where a
check needs to see their parameters. No GPU, no network, no weights.

Import this module before anything of the project: it sets the environment (empty Hugging Face cache, no GPU).
"""
import hashlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TMP = tempfile.TemporaryDirectory()
os.environ.update(HF_HOME=str(Path(TMP.name) / "hf"), HF_HUB_OFFLINE="1", HIP_VISIBLE_DEVICES="-1",
                  CUDA_VISIBLE_DEVICES="-1", GRADIO_ANALYTICS_ENABLED="False")
for _name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "TRIPOSG_WEIGHTS"):
    os.environ.pop(_name, None)

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

import preview_glb  # noqa: E402
import stages.registry  # noqa: E402

# the GPU is hidden from this process; the UI is checked as on a machine that has one (the weights decide)
stages.registry.gpu_visible = lambda: (True, "")


def _picture(glb, png, **kwargs):
    """Instead of the renderer: a small grey picture (the checks do not look at thumbnails)."""
    Image.new("RGB", (16, 16), (128, 128, 128)).save(png)


preview_glb.thumbnail = _picture


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_glb(path, size=1.0):
    """A box GLB; `size` makes the bytes of two files differ."""
    import trimesh
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=(size, size, size)).export(path)
    return path


def artifact(folder, meta, files=()):
    """A result folder as Job writes it: meta.json, the files {name: writer(path)} and its thumbnail."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for make in files:
        make(folder)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    _picture(None, folder / "thumbnail.png")
    return folder


def touch(path, seconds):
    os.utime(path, (seconds, seconds))


class UI:
    """The web UI of app.py on temporary folders. `fn(name)`: a registered callback by its function's name."""

    def __init__(self, models=None):
        import app
        from downloads_ui import Models
        from stages.registry import REGISTRY, discover
        self.registry = discover(REGISTRY)
        base = Path(tempfile.mkdtemp(dir=TMP.name))
        self.out, self.staged = base / "outputs", base / "staged"
        self.out.mkdir(parents=True)
        self.demo = app.build_ui(None, self.out, [], self.staged, models=models or Models(self.registry))

    def fns(self, name):
        fns = self.demo.fns.values() if isinstance(self.demo.fns, dict) else self.demo.fns
        return [f for f in fns if getattr(f.fn, "__name__", None) == name]

    def fn(self, name, index=0):
        return self.fns(name)[index]

    def call(self, name, *args, index=0):
        """The callback's outputs as {component: value}."""
        block = self.fn(name, index)
        out = block.fn(*args)
        if isinstance(out, dict):
            return out
        if len(block.outputs) == 1:
            return {block.outputs[0]: out}
        return dict(zip(block.outputs, out))

    def component(self, label):
        """The one component with this label."""
        found = [b for b in self.demo.blocks.values() if getattr(b, "label", None) == label]
        assert len(found) == 1, f"{len(found)} components labelled {label!r}"
        return found[0]


def select(index, caption):
    """A click on a gallery's picture, as the page sends it."""
    return gr.SelectData(None, {"index": index, "value": {"image": {"path": "x.png"}, "caption": caption}})


def value(update):
    return update.get("value") if isinstance(update, dict) else update


class Checks:
    """Named checks: each runs, its failure is printed and counted; exit status 1 when one failed."""

    def __init__(self, name):
        self.name, self.failed = name, []

    def __call__(self, fn):
        try:
            fn()
            print(f"ok    {fn.__name__}", flush=True)
        except Exception as e:  # report every failing case, not only the first
            self.failed.append(fn.__name__)
            print(f"FAIL  {fn.__name__}: {type(e).__name__}: {e}", flush=True)
            if os.environ.get("CHECK_TRACEBACK"):
                traceback.print_exc()
        return fn

    def done(self):
        print(f"{self.name}: " + (f"{len(self.failed)} failed: {', '.join(self.failed)}" if self.failed else "ok"))
        sys.exit(1 if self.failed else 0)
