"""Input images the TRELLIS.2 crop cannot use (review 05/12, B6), on the CPU.

python tests/preprocess/rgba_input_check.py [--corpus FILE_OR_DIR ...]

The crop of Trellis2ImageTo3DPipeline.preprocess_image keeps the box of the pixels with alpha > 204. Before the fix a
cut-out with no such pixel failed inside NumPy (empty reduction) and a one-pixel subject gave a 0 x 0 image that
failed later. engine.check_cutout now refuses those inputs with a readable InputImageError, before any inference,
in the normal mode (Engine.preprocess, Engine.generate) and in the staged mode (TRELLIS.2 and Pixal3D shapes, the
TRELLIS.2 texture on a mesh). Four parts:

1. Fixtures: for each synthetic input, the outcome of the unchanged upstream preprocess_image ("before") and of
   engine.preprocess_checked ("after"). The refusals must be InputImageError; the accepted inputs must give a crop of
   positive size (with Pixal3D's crop too).
2. Staged stages and UI: the stages refuse before asking the runtime for a model; the Generate callback turns the
   refusal into a gr.Error with the message.
3. Unchanged crops: for the public example images of TRELLIS.2 (assets/example_image, RGBA cut-outs), for their
   RGB versions (background removal path, with a stand-in remover that puts the original alpha back) and for the
   --corpus images, preprocess_checked must give the same mode, size and bytes as the upstream preprocess_image,
   with the same number of background-removal calls.
4. A negative control: the comparison of part 3 must notice a crop that differs by one byte.

The upstream functions run from their source (trellis2_image_to_3d.py and models/pixal3d/pipeline.py, the method
bodies only), since importing those modules initializes GPU kernels. No GPU is used. Exit status 0 when every check
passes.
"""
import argparse
import ast
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_var] = ""

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shims"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import engine  # noqa: E402
from engine import InputImageError, preprocess_checked  # noqa: E402

FAILURES = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        FAILURES.append(what)


def method_from_source(path, cls, name):
    """The body of `cls.name` from a source file, compiled alone (numpy as np, PIL's Image)."""
    tree = ast.parse(Path(path).read_text())
    node = next(f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                for f in c.body if isinstance(f, ast.FunctionDef) and f.name == name)
    node.decorator_list = []
    module = ast.Module(body=[node], type_ignores=[])
    scope = {"np": np, "Image": Image, "Union": object}
    exec(compile(module, str(path), "exec"), scope)
    return scope[name]


TRELLIS2 = Path(importlib.util.find_spec("trellis2").submodule_search_locations[0]).parent
UPSTREAM = method_from_source(TRELLIS2 / "trellis2/pipelines/trellis2_image_to_3d.py",
                              "Trellis2ImageTo3DPipeline", "preprocess_image")
PIXAL3D = method_from_source(ROOT / "models/pixal3d/pipeline.py", "Pixal3DPipeline", "preprocess_image")


class Remover:
    """Stands in for BiRefNet: puts a mask on the image it is given (as BiRefNet does, putalpha on its input) and
    counts the calls. mask: an "L" image, resized to the input if needed, or a constant."""

    def __init__(self, mask=None):
        self.mask, self.calls = mask, 0

    def to(self, device):
        pass

    def cpu(self):
        pass

    def __call__(self, image):
        self.calls += 1
        if isinstance(self.mask, int):
            mask = Image.new("L", image.size, self.mask)
        elif self.mask.size != image.size:
            mask = self.mask.resize(image.size, Image.Resampling.LANCZOS)
        else:
            mask = self.mask
        image.putalpha(mask)
        return image


def pipe_with(remover, crop=UPSTREAM):
    pipe = types.SimpleNamespace(low_vram=True, device="cpu", rembg_model=remover)
    pipe.preprocess_image = types.MethodType(crop, pipe)
    return pipe


def outcome(fn):
    """'ok WxH' or the exception's class and first words."""
    try:
        out = fn()
    except Exception as e:  # noqa: BLE001 - the outcome is what is recorded
        return e, f"{type(e).__name__}: {str(e)[:70]}"
    return out, f"ok {out.width}x{out.height}"


def rgba(size, box=None, alpha=255, background=0):
    """size x size RGBA with alpha `background`, and `alpha` inside box (x0, y0, x1, y1), RGB from a fixed noise."""
    rgb = np.random.default_rng(0).integers(0, 256, (size, size, 3), dtype=np.uint8)
    a = np.full((size, size), background, np.uint8)
    if box:
        x0, y0, x1, y1 = box
        a[y0:y1, x0:x1] = alpha
    return Image.fromarray(np.dstack([rgb, a]), "RGBA")


# name, image, remover mask (for opaque inputs), accepted?, what the review observed before
FIXTURES = [
    ("transparent 16x16 (alpha 0 everywhere)", rgba(16), None, False, None),
    ("semi-transparent square, alpha 128 (review)", rgba(16, (4, 4, 12, 12), 128), None, False, "ValueError"),
    ("semi-transparent square, alpha 204", rgba(16, (4, 4, 12, 12), 204), None, False, "ValueError"),
    ("one opaque pixel (review)", rgba(16, (7, 7, 8, 8)), None, False, "0x0"),
    ("opaque 7x7 speck in 64x64", rgba(64, (20, 20, 27, 27)), None, False, None),
    ("opaque 8x8 square in 64x64 (smallest accepted)", rgba(64, (20, 20, 28, 28)), None, True, None),
    ("opaque 1x20 line in 64x64", rgba(64, (30, 10, 31, 30)), None, True, None),
    ("square at alpha 205", rgba(16, (3, 3, 13, 13), 205), None, True, None),
    ("opaque 10x10 square in 16x16 (review: passes)", rgba(16, (3, 3, 13, 13)), None, True, None),
    ("photo, background removal finds nothing", rgba(32, background=255).convert("RGB"), 0, False, None),
    ("photo, background removal mask at 128", rgba(32, background=255).convert("RGB"), 128, False, None),
    ("photo, background removal finds a subject", rgba(32, background=255).convert("RGB"),
     rgba(32, (8, 8, 24, 24)).getchannel("A"), True, None),
]


def part_fixtures():
    print("\n1. fixtures: upstream preprocess_image (before) -> preprocess_checked (after)")
    for name, image, mask, accepted, observed in FIXTURES:
        _, before = outcome(lambda: pipe_with(Remover(mask)).preprocess_image(image.copy()))
        result, after = outcome(lambda: preprocess_checked(pipe_with(Remover(mask)), image.copy()))
        print(f"      {name}\n        before: {before}\n        after:  {after}")
        if observed:
            check(observed in before, f"{name}: the failure of the review is reproduced before the fix ({observed})")
        if accepted:
            check(isinstance(result, Image.Image) and result.width > 0 and result.height > 0,
                  f"{name}: accepted, crop of positive size")
            p3d, text = outcome(lambda: preprocess_checked(pipe_with(Remover(mask), PIXAL3D), image.copy()))
            check(isinstance(p3d, Image.Image) and p3d.width > 0 and p3d.height > 0,
                  f"{name}: Pixal3D's crop of positive size ({text})")
        else:
            check(isinstance(result, InputImageError), f"{name}: refused with InputImageError")
            removal = mask is not None
            check(("Background removal" in str(result)) == removal,
                  f"{name}: the message names {'background removal' if removal else 'the cut-out'}")
    # Known cost, as in the staged mode: a mask opaque everywhere is not a cut-out for preprocess_image, which runs
    # background removal on it once more (same RGB, same mask from a deterministic remover: same crop).
    photo = rgba(32, background=255).convert("RGB")
    old_remover, new_remover = Remover(255), Remover(255)
    old = pipe_with(old_remover).preprocess_image(photo.copy())
    new = preprocess_checked(pipe_with(new_remover), photo.copy())
    check(same(old, new) and (old_remover.calls, new_remover.calls) == (1, 2),
          f"background removal opaque everywhere: same crop, removal calls {old_remover.calls} -> "
          f"{new_remover.calls} (known: a second call)")


class NoRuntime:
    """A runtime that must not be asked for a model."""

    def engine(self, *a, **k):
        raise AssertionError("a model was requested for an input that should have been refused")

    current_engine = prepare_gpu = engine


def part_staged_and_ui():
    print("\n2. staged stages and UI")
    from stages.pixal3d import Pixal3DShape
    from stages.registry import ShapeParams, TextureParams
    from stages.trellis2 import Trellis2MeshTexturer, Trellis2Shape
    bad = FIXTURES[1][1]          # semi-transparent everywhere
    calls = {
        "Trellis2Shape.generate": lambda: Trellis2Shape(NoRuntime(), "512").generate(bad, ShapeParams(), None),
        "Pixal3DShape.generate": lambda: Pixal3DShape(NoRuntime()).generate(bad, ShapeParams(), None),
        "Trellis2MeshTexturer.texture": lambda: Trellis2MeshTexturer(NoRuntime()).texture(
            None, bad, TextureParams(), None, None),
    }
    for name, call in calls.items():
        result, text = outcome(call)
        check(isinstance(result, InputImageError), f"{name}: refused before any model ({text})")

    import gradio as gr
    from app import make_generate

    class Runtime:
        def engine(self, pipelines):
            return types.SimpleNamespace(preprocess=lambda image: preprocess_checked(pipe_with(Remover()), image))

    import tempfile
    with tempfile.TemporaryDirectory() as out:
        generate = make_generate(Path(out), None, Runtime())
        steps = generate(bad, "512", 1, False, 12, 1024, 200000, True, True, "gpu", "auto",
                         progress=lambda *a, **k: None)
        result, text = outcome(lambda: next(steps))
    check(isinstance(result, gr.Error) and "semi-transparent everywhere" in str(result),
          f"Generate tab: gr.Error with the message ({text})")


def images(paths):
    for p in paths:
        p = Path(p)
        yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in (".png", ".webp")) if p.is_dir() else [p]


def same(a, b):
    return a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes()


def part_unchanged(corpus):
    print("\n3. unchanged crops: upstream preprocess_image vs preprocess_checked, bytes")
    examples = list(images([TRELLIS2 / "assets/example_image"]))
    seen, extra = set(), []
    for p in images(corpus):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            extra.append(p)
    groups = {"example images (cut-outs)": [(p, False) for p in examples],
              "example images as RGB (background removal path)": [(p, True) for p in examples],
              "corpus images": [(p, False) for p in extra]}
    for label, items in groups.items():
        n = identical = with_alpha = failed_before = 0
        for path, as_rgb in items:
            original = Image.open(path)
            original.load()
            image = original.convert("RGB") if as_rgb else original
            mask = original.convert("RGBA").getchannel("A") if as_rgb else 255
            old_remover, new_remover = Remover(mask), Remover(mask)
            old, old_text = outcome(lambda: pipe_with(old_remover).preprocess_image(image.copy()))
            new, new_text = outcome(lambda: preprocess_checked(pipe_with(new_remover), image.copy()))
            n += 1
            with_alpha += engine.has_own_alpha(image)
            if isinstance(old, Exception) or 0 in old.size:
                # an input the upstream crop could not use: it must now be refused with a reason
                failed_before += 1
                ok = isinstance(new, InputImageError)
                print(f"      failed before: {path.name}: {old_text} -> {new_text}")
            else:
                ok = isinstance(new, Image.Image) and same(old, new) and old_remover.calls == new_remover.calls
                if not ok:
                    print(f"      differs: {path.name}: {old_text} -> {new_text}, removal calls "
                          f"{old_remover.calls} vs {new_remover.calls}")
            identical += ok
        check(n > 0 or label == "corpus images", f"{label}: {n} images found")
        if n:
            check(identical == n, f"{label}: {identical}/{n} as expected, {n - failed_before} cropped identically "
                                  f"(mode, size, bytes, removal calls), {failed_before} that failed before now "
                                  f"refused with a reason; {with_alpha} with their own alpha")


def part_negative():
    print("\n4. negative control")
    image = Image.open(next(images([TRELLIS2 / "assets/example_image"])))
    a = pipe_with(Remover()).preprocess_image(image.copy())
    b = np.array(a)
    b.flat[len(b.flat) // 2] ^= 1
    check(not same(a, Image.fromarray(b, a.mode)), "a crop with one byte changed is reported as different")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", nargs="*", default=[], help="more images or folders to compare (PNG, WebP)")
    args = ap.parse_args()
    part_fixtures()
    part_staged_and_ui()
    part_unchanged(args.corpus)
    part_negative()
    print(f"\n{'FAILED: ' + str(len(FAILURES)) if FAILURES else 'all checks passed'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
