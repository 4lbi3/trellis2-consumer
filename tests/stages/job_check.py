"""CPU check of what a job keeps (review B2): every result that can be the parent of another has its own folder, the
results made from it keep pointing at it, and jobs written before still open.

The models are instrumented: they record what they receive and write small files. Callbacks are the web UI's
registered ones (start_background, run_background, run_shape, run_texture, finish_texture, open_result).

Usage: python tests/stages/job_check.py      (CHECK_TRACEBACK=1 for the tracebacks)
"""
import json
import shutil
from pathlib import Path

from ui_harness import UI, Checks, artifact, write_glb

from PIL import Image

from stages.artifacts import Job, read_meta
from stages.registry import ShapeResult, Status, TextureResult
from stages import trellis2 as t2
from stages import pixal3d as p3d

ui = UI()
check = Checks("job_check")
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


def texture(path, sh, reproject=False):
    args = defaults(RUN_TEX, 1)
    names = ["key", "seed", "steps", "size", "faces", "simpl", "normal", "hidden", "alpha", "reproj", "lm"]
    args[:len(names)] = ["trellis2", 42, 12, 1024, 200000, "auto", True, True, False, reproject, False]
    return RUN_TEX.fn(request(path, sh), *args)


def rgba(folder):
    return Image.open(Path(folder) / "rgba.png").convert("RGBA").getpixel((0, 0))


# ----------------------------------------------------------------------------- overwriting

@check
def second_background_keeps_the_first():
    """Two cut-outs with the same model: two folders; the shape made from the first keeps the red one."""
    path, red = new_job(RED)
    sh = shape(path, red)
    blue = background(path, BLUE)
    assert blue != red, f"both in {red}"
    assert rgba(red) == RED, f"the first cut-out is now {rgba(red)}"
    assert rgba(blue) == BLUE
    assert Path(path, read_meta(sh)["parent"]) == Path(red)
    texture(path, sh)
    assert Texturer.calls[-1][1] == RED, "the texture of the first shape did not use its cut-out"


@check
def two_reprojections_both_kept():
    """Two runs of the post-process with different options: two results, each with its own settings."""
    path, bg = new_job(RED)
    tex = texture(path, shape(path, bg))["folder"]
    job = Job(path, ui.registry)
    a = job.run_post("reproject", texture=tex, min_iou=0.88)
    b = job.run_post("reproject", texture=tex, min_iou=0.70)
    assert a != b, f"both in {a}"
    assert read_meta(a)["params"]["min_iou"] == 0.88 and read_meta(b)["params"]["min_iou"] == 0.70
    assert (Path(a) / "model.glb").exists() and (Path(b) / "model.glb").exists()


@check
def staged_reprojection_shows_its_own_result():
    """The texture phase with reprojection twice on the same texture is not possible, but a run shows its own post."""
    path, bg = new_job(RED)
    result = texture(path, shape(path, bg), reproject=True)
    page = ui.call("finish_texture", path, result)
    assert "/post/" in str(page[TX_FILE]), f"shows {page[TX_FILE]}"


@check
def existing_job_still_opens():
    """A job written with the old layout (background/<model>, post/<model>): opens, and new runs do not overwrite it."""
    job = ui.staged / "20261201-090000"
    job.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(job / "input.png")
    artifact(job / "background" / "birefnet", {"stage": "background", "model": "birefnet", "params": {}},
             [lambda f: Image.new("RGBA", (8, 8), RED).save(f / "rgba.png")])
    artifact(job / "shape" / "trellis2_512-s42", {"stage": "shape", "model": "trellis2_512", "params": {"seed": 42},
                                                  "parent": "background/birefnet", "state_format": t2.STATE_FORMAT},
             [lambda f: write_glb(f / "mesh.glb"), lambda f: write_glb(f / "preview.glb")])
    tex = artifact(job / "texture" / "trellis2", {"stage": "texture", "model": "trellis2", "params": {"seed": 42},
                                                  "parent": "shape/trellis2_512-s42",
                                                  "background": "background/birefnet"},
                   [lambda f: write_glb(f / "model.glb")])
    artifact(tex / "post" / "reproject", {"stage": "post", "model": "reproject", "params": {"landmarks": False},
                                          "parent": "texture/trellis2", "info": {"applied": True}},
             [lambda f: write_glb(f / "model.glb", 2.0)])
    for target in (tex, tex / "model.glb", tex / "post" / "reproject" / "model.glb"):
        page = ui.call("open_result", str(target))
        assert page[TX_FILE], f"nothing opened for {target}"
    new = background(str(job), BLUE)
    assert rgba(job / "background" / "birefnet") == RED and Path(new) != job / "background" / "birefnet"


check.done()
