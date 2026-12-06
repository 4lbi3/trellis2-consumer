"""CPU check of three portability cases: no GPU, no weights (stubs stand in for the checkpoints and the models).

1. Session config outside the snapshot: Engine loads its pipeline.json from the session folder through the upstream
   loader (trellis2.pipelines.base.Pipeline.from_pretrained, the real one), with the Hub cache behind a symlink; the
   Windows layout with the session and the cache on different drives is checked with ntpath / PureWindowsPath.
2. Jobs saved on Windows ("background\\birefnet" in meta.json): opened in the staged UI, then texture and post-process
   on the result they name; new meta.json files hold "/" references.
3. A PyTorch that cannot run a model (CPU-only build, no visible GPU): the registry says so before any download is
   offered, also for ROCm (which answers through torch.cuda); History and the explicit download stay available.

Usage: python tests/portability/check.py         (also on native Windows: the symlink case needs the right to make one)
"""
import json
import ntpath
import os
import shutil
import sys
import tempfile
import traceback
import types
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
tmp = tempfile.TemporaryDirectory()
TMP = Path(tmp.name)
os.environ.update(HF_HOME=str(TMP / "hf"), HF_HUB_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False")
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "TRIPOSG_WEIGHTS", "HF_ENDPOINT"):
    os.environ.pop(name, None)
# the GPU stays untouched: an empty list hides every device without the ROCm runtime's abort on "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402

import engine  # noqa: E402
import stages.registry as registry  # noqa: E402

results = []


def case(name):
    def run(fn):
        print(f"[{name}]")
        try:
            out = fn()
            results.append((name, "SKIP" if out == "SKIP" else "PASS"))
            print(f"    {results[-1][1]}")
        except Exception as e:
            results.append((name, "FAIL"))
            traceback.print_exc(limit=-3)
            print(f"    FAIL {type(e).__name__}: {e}")
        return fn
    return run


# ----------------------------------------------------------------------------- 1. session config outside the snapshot

SHA = "0" * 40
REPOS = (engine.MAIN_REPO, "microsoft/TRELLIS-image-large", "facebook/dinov3-vitl16-pretrain-lvd1689m",
         engine.REMBG["birefnet"])
MODELS = {"sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
          "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
          "shape_slat_decoder": "ckpts/shape_dec_next_dc_f16c32_fp16",
          "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
          "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
          "tex_slat_decoder": "ckpts/tex_dec_next_dc_f16c32_fp16",
          "tex_slat_flow_model_512": "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16",
          "tex_slat_flow_model_1024": "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16"}


def fake_cache(base):
    """A Hub cache with the layout of the real one: pipeline.json and empty checkpoint files."""
    snaps = {}
    for repo in REPOS:
        snap = base / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / SHA
        snap.mkdir(parents=True)
        snaps[repo] = snap
    main = snaps[engine.MAIN_REPO]
    (main / "pipeline.json").write_text(json.dumps({"name": "Trellis2ImageTo3DPipeline", "args": {
        "models": MODELS, "image_cond_model": {"name": "DinoV3FeatureExtractor",
                                               "args": {"model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m"}},
        "rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}}}}))
    files = [main / f"{v}" for k, v in MODELS.items() if k != "sparse_structure_decoder"]
    files.append(snaps["microsoft/TRELLIS-image-large"] / "ckpts/ss_dec_conv3d_16l8_fp16")
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".json", ".safetensors"):
            Path(f"{f}{ext}").write_text("{}")
    return files


def load_with_upstream(path, config_file):
    """The upstream Pipeline.from_pretrained with a checkpoint loader that does what upstream's does with the disk:
    a local checkpoint when f"{path}.json" and f"{path}.safetensors" exist, otherwise an error (upstream: the Hub,
    offline here). Returns {model: checkpoint file loaded}."""
    import trellis2.models as tm
    from trellis2.pipelines.base import Pipeline
    loaded = {}

    def from_pretrained(p, **kwargs):
        if os.path.exists(f"{p}.json") and os.path.exists(f"{p}.safetensors"):
            module = torch.nn.Identity()
            loaded[id(module)] = os.path.realpath(f"{p}.safetensors")
            return module
        raise FileNotFoundError(p)
    real, tm.from_pretrained = tm.from_pretrained, from_pretrained
    try:
        pipe = Pipeline.from_pretrained(path, config_file=config_file)
    finally:
        tm.from_pretrained = real
    return {k: loaded[id(m)] for k, m in pipe.models.items()}


@case("Hub cache behind a symlink, session elsewhere: every checkpoint of the session pipeline.json loads")
def _():
    store = TMP / "disk2" / "hf-store"
    store.mkdir(parents=True)
    link = TMP / "home" / "user" / "cache"           # a link at another depth than its target: '..' differs
    link.parent.mkdir(parents=True)
    try:
        os.symlink(store, link, target_is_directory=True)
    except OSError as e:                             # Windows without the right to make symlinks
        print(f"    no symlink here ({e})")
        return "SKIP"
    files = fake_cache(store)
    snaps = {r: str(link / "hub" / f"models--{r.replace('/', '--')}" / "snapshots" / SHA) for r in REPOS}
    real, engine.model_snapshot = engine.model_snapshot, lambda repo, local_only=True: snaps[repo]
    try:
        snap, cfg = engine.build_config(["512"], True, TMP / "runs" / "session", "birefnet")
    finally:
        engine.model_snapshot = real
    written = json.loads(cfg.read_text())["args"]
    assert all(Path(v).is_absolute() for v in written["models"].values()), written["models"]
    assert "shape_slat_flow_model_1024" not in written["models"]

    # before: relative to the snapshot. POSIX: '..' climbs from the link's target and misses the session folder.
    # Windows resolves '..' in the text of the path, so there the link alone does not break it (different drives do)
    old_failed = False
    try:
        load_with_upstream(snap, os.path.relpath(cfg, snap))
    except Exception as e:
        old_failed = True
        print(f"    relative to the snapshot (before): {type(e).__name__}")
    if os.name != "nt":
        assert old_failed, "the relative path through the symlink was expected to miss the session pipeline.json"

    got = load_with_upstream(*engine.pipeline_location(cfg))
    expected = {os.path.realpath(f"{f}.safetensors") for f in files} - {
        os.path.realpath(f"{store}/hub/models--microsoft--TRELLIS.2-4B/snapshots/{SHA}/{MODELS[k]}.safetensors")
        for k in ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024")}
    assert set(got) == set(written["models"]), got
    assert set(got.values()) == expected, sorted(set(got.values()) ^ expected)
    # a relative session folder works too (the loader's f"{path}/{entry}" must not look like a Hub repository)
    here = os.getcwd()
    os.chdir(TMP)
    try:
        assert engine.pipeline_location(Path("runs/session/pipeline.json"))[0] == str(cfg.parent)
    finally:
        os.chdir(here)


@case("Windows semantics (ntpath): session on C:, Hub cache on D:, and both on C: as the control")
def _():
    hub = r"D:\hf\hub\models--microsoft--TRELLIS.2-4B\snapshots" + "\\" + SHA
    for session, snap in ((r"C:\t2\runs\20261206-101500", hub), (r"C:\t2\runs\20261206-101500", "C" + hub[1:])):
        cfg = PureWindowsPath(session) / "pipeline.json"
        try:                                         # before: Engine passed os.path.relpath(cfg_path, snap)
            ntpath.relpath(str(cfg), snap)
            before = "ok"
        except ValueError:
            before = "ValueError"
        assert before == ("ValueError" if snap[0] != session[0] else "ok"), (session, snap, before)
        models = engine.absolute_models(dict(MODELS, sparse_structure_decoder=snap + r"\ckpts\ss_dec"), snap,
                                        PureWindowsPath)
        assert all(PureWindowsPath(v).drive == snap[:2] and PureWindowsPath(v).is_absolute()
                   for v in models.values()), models
        assert models["shape_slat_decoder"] == snap + r"\ckpts\shape_dec_next_dc_f16c32_fp16"
        path, name = engine.pipeline_location(cfg, PureWindowsPath)
        # upstream opens f"{path}/{config_file}": the session file itself
        assert PureWindowsPath(f"{path}/{name}") == cfg, (path, name)
        for v in models.values():
            # upstream first tries f"{path}/{entry}": a drive inside the path, not a file (os.path.exists is False on
            # Windows), so it loads the entry itself, an absolute path on the cache's drive
            joined = PureWindowsPath(f"{path}/{v}")
            assert any(":" in part for part in joined.parts[1:]), joined


# ----------------------------------------------------------------------------- 2. jobs saved on Windows

def fake_registry():
    from PIL import Image
    import trimesh
    from stages.registry import ModelSpec, Registry, Requirements, ShapeResult, TextureResult
    used = {}

    class Background:
        def __init__(self, colors):
            self.colors = list(colors)

        def remove(self, image, ctx):                 # each run its own color: a wrong folder shows
            return Image.new("RGBA", (8, 8), self.colors.pop(0))

        def unload(self):
            pass

    class Shape:
        def generate(self, rgba, params, ctx):
            used["shape"] = rgba.getpixel((0, 0))
            return ShapeResult(trimesh.creation.box(extents=(0.5, 0.5, 0.5)))

        def unload(self):
            pass

    class Texture:
        def texture(self, mesh, rgba, params, output, ctx, state=None):
            used["texture"] = rgba.getpixel((0, 0))
            mesh.export(output)
            return TextureResult(Path(output))

        def unload(self):
            pass

    class Post:
        def apply(self, glb, rgba, output, ctx, **options):
            used["post"] = rgba.getpixel((0, 0))
            shutil.copyfile(glb, output)
            return {"applied": False, "reason": "test"}

        def unload(self):
            pass

    reg = Registry()
    req = Requirements(vram_gib=0, ram_gib=0)
    for key, colors, default in (("red", [(255, 0, 0, 255), (128, 0, 0, 255)], True),
                                 ("blue", [(0, 0, 255, 255)], False)):
        reg.add(ModelSpec("background", key, key, lambda rt, c=colors: Background(c), req, default=default))
    reg.add(ModelSpec("shape", "box", "box", lambda rt: Shape(), req, default=True))
    reg.add(ModelSpec("texture", "paint", "paint", lambda rt: Texture(), req, default=True))
    reg.add(ModelSpec("post", "copy", "copy", lambda rt: Post(), req, default=True))
    return reg, used


def windows_refs(folder):
    """meta.json of `folder` as a Windows build before this change wrote it: references with backslashes."""
    p = Path(folder) / "meta.json"
    meta = json.loads(p.read_text())
    for name in ("parent", "background"):
        if meta.get(name):
            meta[name] = meta[name].replace("/", "\\")
    p.write_text(json.dumps(meta, indent=1))


def staged_before(app_module, jobs):
    """The staged tab's reader of meta.json references (staged_ui.before), from a UI built as app.py builds it."""
    real = registry.gpu_visible
    registry.gpu_visible = lambda: (True, "")
    try:
        demo = app_module.build_ui(None, jobs.parent / "app", [jobs.parent / "app"], jobs, ("512",))
    finally:
        registry.gpu_visible = real
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    fn = next(f.fn for f in fns if getattr(f.fn, "__name__", "") == "open_result")
    return fn.__closure__[fn.__code__.co_freevars.index("before")].cell_contents


@case("job with references saved on Windows and on POSIX: open -> texture -> post on the results they name")
def _():
    from PIL import Image
    import app
    from stages.artifacts import Job, meta_ref, read_meta
    from stages.registry import ShapeParams, TextureParams
    jobs = TMP / "staged"
    before = staged_before(app, jobs)
    real = registry.gpu_visible
    registry.gpu_visible = lambda: (True, "")         # the stub models run on the CPU
    try:
        for fmt in ("windows", "posix"):
            reg, used = fake_registry()
            job = Job.create(jobs, Image.new("RGB", (8, 8)), registry=reg, name=f"job-{fmt}")
            job.run_background("red")
            red = job.run_background("red")           # a second run of the same model: background/red-2
            assert red.name == "red-2", red
            shape = job.run_shape("box", ShapeParams(), background=red)
            tex = job.run_texture("paint", TextureParams(), shape=shape)
            post = job.run_post("copy", texture=tex)
            for folder, names in ((shape, ("parent",)), (tex, ("parent", "background")), (post, ("parent",
                                                                                                  "background"))):
                meta = read_meta(folder)
                assert all("\\" not in meta[n] for n in names), (folder, meta)       # new metadata: "/" only
            assert read_meta(tex)["background"] == "background/red-2", read_meta(tex)
            job.run_background("blue")                # the newest cut-out: a wrong fallback would pick it
            if fmt == "windows":
                for folder in (shape, tex, post):
                    windows_refs(folder)
                assert read_meta(tex)["background"] == "background\\red-2" and \
                    read_meta(shape)["parent"] == "background\\red-2"
            # open: the staged tab finds the results the texture was made from
            assert before(job.root, tex, "parent") == str(shape), before(job.root, tex, "parent")
            assert before(job.root, tex, "background") == str(red), before(job.root, tex, "background")
            assert before(job.root, shape, "parent") == str(red)
            assert meta_ref(job.root, read_meta(tex), "background") == red
            used.clear()
            tex2 = job.run_texture("paint", TextureParams(), shape=shape)      # the shape's own cut-out
            post2 = job.run_post("copy", texture=tex)                         # the texture's own cut-out
            assert post2.name == "copy-2", post2                              # a second post: post/copy-2
            assert used == {"texture": (128, 0, 0, 255), "post": (128, 0, 0, 255)}, (fmt, used)
            assert read_meta(tex2)["background"] == "background/red-2" and read_meta(post2)["background"] == \
                "background/red-2", (read_meta(tex2), read_meta(post2))
            assert before(job.root, post2, "parent") == str(tex) and before(job.root, post2, "background") == str(red)
            print(f"    {fmt}: ok")
    finally:
        registry.gpu_visible = real


# ----------------------------------------------------------------------------- 3. what PyTorch can run

def fake_torch(hip=None, cuda=None, visible=False):
    def is_available():
        if fake_torch.forbidden:
            raise AssertionError("torch.cuda asked while a device mask hides every GPU (ROCm aborts there)")
        return visible
    class Fake(types.ModuleType):              # the rest of torch as it is (thumbnails use it)
        def __getattr__(self, name):
            return getattr(torch, name)
    fake = Fake("torch")
    fake.version = types.SimpleNamespace(hip=hip, cuda=cuda)
    fake.cuda = types.SimpleNamespace(is_available=is_available, is_initialized=lambda: False)
    return fake


fake_torch.forbidden = False


class Torch:
    """sys.modules["torch"] replaced while in the block: what `import torch` gives the registry."""

    def __init__(self, fake, **env):
        self.fake, self.env = fake, env

    def __enter__(self):
        self.saved = sys.modules["torch"], {k: os.environ.get(k) for k in registry.DEVICE_MASKS}
        sys.modules["torch"] = self.fake
        for k in registry.DEVICE_MASKS:
            os.environ.pop(k, None)
        os.environ.update(self.env)

    def __exit__(self, *exc):
        sys.modules["torch"] = self.saved[0]
        for k, v in self.saved[1].items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@case("PyTorch CPU-only, CUDA/ROCm without a GPU, hidden devices: no download offered; a visible GPU: offered")
def _():
    import downloads_ui
    import model_weights as mw
    from stages.registry import REGISTRY, discover
    reg = discover(REGISTRY)
    spec = reg.get("shape", "trellis2_512")
    menu = downloads_ui.Menu(downloads_ui.Models(reg), [("512", "512", [("shape", "trellis2_512")])])
    full = sum(i.download_bytes for i in mw.missing(spec.needs()))
    assert full > 0, "the cache of this check is empty: the whole pipeline is to download"
    cases = [("CPU-only build", fake_torch(), {}, "cpu", "CPU-only build"),
             ("CUDA build, no GPU", fake_torch(cuda="12.8"), {}, "cuda", "sees no GPU"),
             ("ROCm build, no GPU", fake_torch(hip="6.4", cuda=None), {}, "rocm", "sees no GPU"),
             ("CUDA, CUDA_VISIBLE_DEVICES=-1", fake_torch(cuda="12.8", visible=True), {"CUDA_VISIBLE_DEVICES": "-1"},
              "cuda", "CUDA_VISIBLE_DEVICES='-1'"),
             ("ROCm, HIP_VISIBLE_DEVICES=-1", fake_torch(hip="6.4", visible=True), {"HIP_VISIBLE_DEVICES": "-1"},
              "rocm", "HIP_VISIBLE_DEVICES='-1'"),
             ("ROCm, ROCR_VISIBLE_DEVICES=''", fake_torch(hip="6.4", visible=True), {"ROCR_VISIBLE_DEVICES": ""},
              "rocm", "ROCR_VISIBLE_DEVICES=''")]
    for label, fake, env, backend, reason in cases:
        fake_torch.forbidden = bool(env)
        with Torch(fake, **env):
            assert registry.current_backend() == backend, (label, registry.current_backend())
            st = spec.status()
            choices, notes, value = menu.read()
        fake_torch.forbidden = False
        assert st.state == "unavailable" and reason in st.reason and not st.missing, (label, st)
        assert value is None and "download" not in choices[0][0] and downloads_ui.UNAVAILABLE in choices[0][0], \
            (label, choices)
        print(f"    {label}: {st.reason}")
    for label, fake, env in (("CUDA build with a GPU", fake_torch(cuda="12.8", visible=True), {}),
                             ("ROCm build with a GPU", fake_torch(hip="6.4", visible=True), {}),
                             ("ROCm, HIP_VISIBLE_DEVICES=0,-1", fake_torch(hip="6.4", visible=True),
                              {"HIP_VISIBLE_DEVICES": "0,-1"})):
        with Torch(fake, **env):
            st = spec.status()
            choices, notes, value = menu.read()
        assert st.state == "download" and sum(i.download_bytes for i in st.missing) == full, (label, st)
        assert value == "512" and "download" in choices[0][0], (label, choices)
        print(f"    {label}: {choices[0][0]}")
    # the explicit download does not ask the registry: its plan is the same without a GPU
    with Torch(fake_torch()):
        assert sum(i.download_bytes for i in mw.missing(spec.needs())) == full
        import download_models
        assert "stages" not in download_models.__dict__ and "registry" not in download_models.__dict__


@case("app on a CPU-only PyTorch with the weights there: no engine at start, the UI and History are built")
def _():
    import app
    import gradio
    built, launched = [], []

    class Launched(Exception):
        pass

    def launch(self, *a, **kw):
        launched.append((self, [b.label for b in self.blocks.values() if isinstance(b, gradio.Tab)]))
        raise Launched()
    real = app.Engine, app.available_pipelines, app.missing, gradio.Blocks.launch, sys.argv
    app.Engine = lambda **kw: built.append(kw)
    app.available_pipelines, app.missing = lambda: ["512"], lambda keys: []      # as if every weight were there
    gradio.Blocks.launch = launch
    sys.argv = ["app.py", "--outputs", str(TMP / "app"), "--staged-outputs", str(TMP / "staged"),
                "--gallery", str(TMP / "app")]
    try:
        with Torch(fake_torch()):
            try:
                app.main()
            except Launched:
                pass
    finally:
        app.Engine, app.available_pipelines, app.missing, gradio.Blocks.launch, sys.argv = real
    assert not built, built
    assert launched and {"Generate", "Staged", "History"} <= set(launched[0][1]), launched
    # History opens a result of the staged tab on this computer too (the jobs of the case above)
    fns = launched[0][0].fns
    fn = next(f.fn for f in (fns.values() if isinstance(fns, dict) else fns)
              if getattr(f.fn, "__name__", "") == "open_result")
    texture = next((TMP / "staged" / "job-windows" / "texture").iterdir())
    with Torch(fake_torch()):
        page = fn(str(texture))
    assert page and any(v == "texture" for v in page.values()), page


failed = [n for n, r in results if r == "FAIL"]
skipped = [n for n, r in results if r == "SKIP"]
print(f"portability check: {len(results) - len(failed) - len(skipped)} passed, {len(skipped)} skipped, "
      f"{len(failed)} failed")
tmp.cleanup()
sys.exit(1 if failed else 0)
