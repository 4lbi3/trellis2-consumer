"""CPU check of the weights asked before the texture phase resumes a TRELLIS.2 shape (review B2): the native texturer
continues the shape's own pipeline (512, 1024 direct or 1024 cascade), so it needs that pipeline's weights, whatever
other pipeline is complete on the disk.

The web UI's registered check of the "Texture and export" button runs on shapes written by hand, over a cache of
sparse files with the real sizes (as tests/downloads/ui_check.py); then Job.run_texture on the same shapes must stop
before loading anything when the weights are not all there.

Usage: python tests/stages/texture_needs_check.py      (CHECK_TRACEBACK=1 for the tracebacks)
"""
import json
from pathlib import Path

from ui_harness import TMP, UI, Checks, artifact, write_glb

import torch
from PIL import Image

import model_weights as mw
from downloads_ui import Models
from stages.artifacts import Job
from stages.registry import TextureParams
from stages.trellis2 import STATE_FORMAT

mw.ROOT = Path(TMP.name)                  # Pixal3D's folder too
ui = UI()
check = Checks("texture_needs_check")
RUN_TEX = ui.fn("run_texture")
TX_KEY = RUN_TEX.inputs[1]
GUARD = next(f for f in ui.fns("check") if TX_KEY in f.inputs)       # the "Texture and export" button's check
PIPELINES = ("512", "1024", "1024_cascade")
made = []


def put(keys):
    for key in keys:
        for name, size, _ in mw.ITEMS[key].files:
            path = mw.ITEMS[key].path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(size)
            if name == "pipeline.json":   # read by engine.available_pipelines()
                config = {"args": {"models": {k: i.files[1][0][:-len(".safetensors")] for k, i in mw.CKPTS.items()}}}
                path.write_text(json.dumps(config).ljust(size))
            made.append(path)


def empty():
    while made:
        made.pop().unlink(missing_ok=True)


job = ui.staged / "20261203-120000"
job.mkdir(parents=True)
Image.new("RGB", (8, 8)).save(job / "input.png")
artifact(job / "background" / "birefnet", {"stage": "background", "model": "birefnet", "params": {}},
         [lambda f: Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(f / "rgba.png")])
SHAPES = {p: artifact(job / "shape" / f"trellis2_{p}-s42",
                      {"stage": "shape", "model": f"trellis2_{p}", "params": {"seed": 42, "steps": 12, "extra": {}},
                       "parent": "background/birefnet", "state_format": STATE_FORMAT,
                       "info": {"pipeline": p, "steps": 12}},
                      [lambda f: write_glb(f / "mesh.glb"), lambda f: write_glb(f / "preview.glb"),
                       lambda f, p=p: torch.save({"format": STATE_FORMAT, "pipeline": p}, f / "state.pt")])
          for p in PIPELINES}


def asked(shape):
    """What the button's check asks to download before the native texture of `shape`, and whether it starts."""
    options = [getattr(c, "value", None) for c in GUARD.inputs[3:]]
    pending, ready, *_ = GUARD.fn(str(job), str(shape), "trellis2", *options)
    plan = Models(ui.registry).plan(pending["needs"], pending["extra"])
    return ready, {i.key for i in plan.missing} if plan else set()


def case(present):
    """For each shape pipeline: the check asks exactly what that pipeline lacks on a disk with `present`."""
    empty()
    put(sorted({k for p in present for k in mw.pipeline_keys(p)}))
    have = {k for p in present for k in mw.pipeline_keys(p)}
    wrong = []
    for p, shape in SHAPES.items():
        want = set(mw.pipeline_keys(p)) - have
        ready, got = asked(shape)
        if got != want or ready != (not want):
            wrong.append(f"shape {p}: ready={ready}, asks {sorted(got)}; runtime needs {sorted(want)}")
    assert not wrong, "; ".join(wrong)


@check
def only_512_on_disk():
    case(["512"])


@check
def only_1024_direct_on_disk():
    case(["1024"])


@check
def only_cascade_on_disk():
    case(["1024_cascade"])


@check
def everything_on_disk():
    case(PIPELINES)


@check
def job_stops_before_loading():
    """Job.run_texture (CLI, Generate, the UI after the check) refuses to start with a pipeline incomplete."""
    empty()
    put(mw.pipeline_keys("512"))
    spec = ui.registry.get("texture", "trellis2")
    built = []
    factory, spec.factory = spec.factory, (lambda runtime: built.append(1))
    try:
        try:
            Job(job, ui.registry).run_texture("trellis2", TextureParams(), shape=SHAPES["1024"])
            raise AssertionError("the texture of a 1024 shape started with only the 512 weights")
        except RuntimeError as e:
            assert "1024" in str(e) or "weights" in str(e), str(e)
        assert not built, "the texturer was built before the weights were checked"
    finally:
        spec.factory = factory


check.done()
