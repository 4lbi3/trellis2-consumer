"""CPU check of the export device (review B2): the choice made in Generate (TRELLIS.2 pipelines and the other shape
models) or in the Staged tab reaches the texturer, its saved settings and the reopening in the Staged tab, and each
texturer passes it to its export.

The models are instrumented: they record what they receive and write small files. The texturers' own export calls
run for real on a recording engine (Trellis2NativeTexturer, Trellis2MeshTexturer, Pixal3DTexturer). Callbacks are the
web UI's registered ones (run_texture, open_result, Generate's generate).

Usage: python tests/stages/export_device_check.py      (CHECK_TRACEBACK=1 for the tracebacks)
"""
import contextlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from ui_harness import UI, Checks, value, write_glb

import gradio as gr
from PIL import Image

from stages.artifacts import read_meta
from stages.registry import ShapeResult, Status, TextureParams, TextureResult
from stages import trellis2 as t2
from stages import pixal3d as p3d

ui = UI()
check = Checks("export_device_check")
RED, BLUE = (255, 0, 0, 255), (0, 0, 255, 255)


# ----------------------------------------------------------------------------- instrumented models

class Remover:
    colors = []

    def __init__(self, runtime):
        pass

    def remove(self, image, ctx):
        return Image.new("RGBA", (8, 8), Remover.colors.pop(0))

    def unload(self):
        pass


class Shape:
    seen = []

    def __init__(self, runtime, fmt=t2.STATE_FORMAT):
        self.fmt = fmt

    def generate(self, rgba, params, ctx):
        import trimesh
        Shape.seen.append(rgba.convert("RGBA").getpixel((0, 0)))
        return ShapeResult(mesh=trimesh.creation.box(), state={"format": self.fmt, "pipeline": "512"},
                           info={"seed": params.seed, "pipeline": "512"})

    def unload(self):
        pass


class Texturer:
    calls = []

    def __init__(self, runtime):
        pass

    def texture(self, mesh, rgba, params, output, ctx, state=None):
        Texturer.calls.append((params, rgba.convert("RGBA").getpixel((0, 0))))
        write_glb(output)
        return TextureResult(glb=output, info={"seed": params.seed})

    def unload(self):
        pass


class Post:
    def __init__(self, runtime):
        pass

    def apply(self, glb, rgba, output, ctx, **options):
        shutil.copyfile(glb, output)
        return {"applied": True, "reason": f"min_iou {options.get('min_iou')}"}

    def unload(self):
        pass


def instrument(stage, key, factory):
    spec = ui.registry.get(stage, key)
    spec.factory, spec.needs = factory, (lambda extra=None: ())
    spec.status, spec.check = (lambda extra=None: Status("ready")), (lambda: (True, ""))
    ui.registry._instances.pop((stage, key), None)


for key in ui.registry.specs["background"]:
    instrument("background", key, Remover)
instrument("shape", "trellis2_512", Shape)
instrument("shape", "triposg", Shape)
instrument("shape", "pixal3d", lambda runtime: Shape(runtime, p3d.STATE_FORMAT))
for key in ("trellis2", "trellis2_mesh", "pixal3d"):
    instrument("texture", key, Texturer)
instrument("post", "reproject", Post)

START_BG, RUN_BG = ui.fn("start_background"), ui.fn("run_background")
RUN_SHAPE, RUN_TEX = ui.fn("run_shape"), ui.fn("run_texture")
TX_FILE = ui.fn("finish_texture").outputs[3]


def export_radio():
    """The Staged tab's export device: an input of run_texture, as Generate's."""
    found = [c for c in RUN_TEX.inputs if isinstance(c, gr.Radio) and "cpu" in [v for _, v in c.choices]]
    assert len(found) == 1, "the texture phase sends no export device"
    return found[0]


def defaults(fn, first):
    return [getattr(c, "value", None) for c in fn.inputs[first:]]


def request(path, source=None):
    return json.dumps([path, source])


def new_job(color):
    Remover.colors.append(color)
    req = START_BG.fn(None, Image.new("RGB", (8, 8), (200, 200, 200)))[0]
    return json.loads(req)[0], RUN_BG.fn(req, "birefnet")["folder"]


def background(path, color):
    Remover.colors.append(color)
    return RUN_BG.fn(request(path), "birefnet")["folder"]


def shape(path, bg):
    return RUN_SHAPE.fn(request(path, bg), "trellis2_512", 42, False, 12, *defaults(RUN_SHAPE, 5))["folder"]


def texture(path, sh, export=None, reproject=False):
    args = defaults(RUN_TEX, 1)
    names = ["key", "seed", "steps", "size", "faces", "simpl", "normal", "hidden", "alpha", "reproj", "lm"]
    args[:len(names)] = ["trellis2", 42, 12, 1024, 200000, "auto", True, True, False, reproject, False]
    if export is not None:
        args[RUN_TEX.inputs.index(export_radio()) - 1] = export
    return RUN_TEX.fn(request(path, sh), *args)


def rgba(folder):
    return Image.open(Path(folder) / "rgba.png").convert("RGBA").getpixel((0, 0))


# ----------------------------------------------------------------------------- export device

def generate(pipeline, export):
    run = ui.fn("generate")
    image = Image.new("RGB", (8, 8), (200, 200, 200))
    Remover.colors.append(RED)
    *_, last = run.fn(image, pipeline, 42, False, 12, 1024, 200000, True, True, export, "auto", False)
    return last


@check
def generate_triposg_cpu_export():
    for export in ("cpu", "gpu"):
        last = generate("model:triposg", export)
        params = Texturer.calls[-1][0]
        assert getattr(params, "export_device", None) == export, f"texturer got {params}"
        saved = read_meta(Path(last[1]).parent)["params"]
        assert saved.get("export_device") == export, f"saved {saved}"


@check
def generate_pixal3d_cpu_export():
    generate("model:pixal3d", "cpu")
    params = Texturer.calls[-1][0]
    assert getattr(params, "export_device", None) == "cpu", f"texturer got {params}"


@check
def staged_cpu_export_saved_and_reopened():
    path, bg = new_job(RED)
    result = texture(path, shape(path, bg), export="cpu")
    assert Texturer.calls[-1][0].export_device == "cpu"
    page = ui.call("open_result", result["folder"])
    assert value(page[export_radio()]) == "cpu", f"reopened with {page.get(export_radio())}"
    result = texture(path, shape(path, bg), export="gpu")
    page = ui.call("open_result", result["folder"])
    assert value(page[export_radio()]) == "gpu"


@check
def generate_report_reopened_with_cpu():
    """A TRELLIS.2 run of Generate made with the CPU export opens in the Staged tab with the CPU export."""
    job = ui.out / "20261202-100000"
    job.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(job / "input.png")
    write_glb(job / "model.glb")
    for fill, bvh, want in (("telea", "cpu", "cpu"), ("gpu", "gpu", "gpu")):
        (job / "report.json").write_text(json.dumps({"params": {
            "pipeline": "512", "seed": 7, "steps": 12, "texture_size": 2048, "decimation": 200000, "normal_map": True,
            "remove_hidden": True, "simplifier": "cumesh", "alpha_mask": False, "bvh": bvh, "texture_fill": fill}}))
        page = ui.call("open_result", str(job))
        assert export_radio() in page and value(page[export_radio()]) == want, \
            f"texture_fill {fill}: reopened with {page.get(export_radio())}"


# ----------------------------------------------------------------------------- the texturers' export call

class Ctx:
    def stage(self, name):
        return contextlib.nullcontext()

    def progress(self, *a):
        pass


class Pipe:
    device = "cpu"
    pbr_attr_layout = {}
    models = {"tex_slat_flow_model_512": None, "tex_slat_flow_model_1024": None}

    def sample_tex_slat(self, *a):
        return "tex"

    def decode_latent(self, *a):
        return ["out"]

    def run_texture(self, *a):
        return "tex"

    def preprocess_image(self, image):
        return image

    def get_cond(self, *a):
        return {"cond": torch.zeros(1)}

    def decode_tex_slat(self, *a):
        class Tex:
            coords, feats, shape, spatial_shape = torch.zeros(1, 4), torch.zeros(1, 6), (1, 6), (8, 8, 8)

            def clear_spatial_cache(self):
                pass

            def __iter__(self):
                return iter([self])
        return Tex()


class Engine:
    def __init__(self):
        self.pipe, self.calls = Pipe(), []

    def export_glb(self, hold, output, **kw):
        self.calls.append(kw)
        write_glb(output)
        return True, True, False, kw.get("texture_fill", "gpu"), kw.get("bvh") or "gpu", "cumesh", False


class Runtime:
    def __init__(self, engine):
        self.e = engine

    def engine(self, pipelines=None):
        return self.e

    def current_engine(self):
        return self.e


def state(fmt):
    return {"format": fmt, "pipeline": "512", "resolution": 512, "steps": 12, "seed": 42, "grid": None,
            "feats": torch.zeros(1, 8), "coords": torch.zeros(1, 4, dtype=torch.int32), "tex_cond": torch.zeros(1, 4),
            "rng_state": torch.get_rng_state(), "views": [{"image": np.zeros((8, 8, 3), np.uint8), "camera": {}}]}


def exported(run, device):
    """The keywords of the texturer's export_glb call for a run with `device`."""
    eng = Engine()
    out = Path(ui.out) / f"export-{time.perf_counter_ns()}.glb"
    run(eng, TextureParams(texture_size=1024, faces=20000, export_device=device), out)
    return eng.calls[-1]


def native(eng, params, out):
    t2.Trellis2NativeTexturer(Runtime(eng))._texture(None, None, params, out, Ctx(), state(t2.STATE_FORMAT))


def mesh(eng, params, out):
    import trimesh
    import trellis2.representations as reps
    texturer = t2.Trellis2MeshTexturer(Runtime(eng))
    texturer.encode = lambda pipe, v, f, r, ctx: ("slat", "guides")
    # set, not read: reading it imports the mesh module, whose FlexGEMM asks the GPU for its name on import
    old = reps.__dict__.get("MeshWithVoxel")
    reps.MeshWithVoxel = lambda *a, **k: "mesh"
    t2._available_pipelines, have = (lambda: ["512", "1024"]), t2._available_pipelines
    try:
        texturer._texture(trimesh.creation.box(), None, params, out, Ctx())
    finally:
        t2._available_pipelines = have
        if old is None:
            del reps.MeshWithVoxel
        else:
            reps.MeshWithVoxel = old


def pixal(eng, params, out):
    p3d.Pixal3DTexturer(Runtime(eng))._texture(eng, params, out, Ctx(), state(p3d.STATE_FORMAT))


@check
def texturers_export_on_the_device_chosen():
    for name, run in (("trellis2", native), ("trellis2_mesh", mesh), ("pixal3d", pixal)):
        cpu, gpu = exported(run, "cpu"), exported(run, "gpu")
        assert (cpu.get("bvh"), cpu.get("texture_fill")) == ("cpu", "telea"), f"{name} cpu: {cpu}"
        # GPU: what every texturer passed before the choice existed (the GLB stays the same)
        assert gpu.get("bvh") is None and gpu.get("texture_fill", "gpu") == "gpu", f"{name} gpu: {gpu}"


check.done()
