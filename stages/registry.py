"""Model registry of the staged pipeline: the interface every stage model implements.

Three stages, each with interchangeable models (docs/MODEL_REGISTRY.md is the human-readable spec):

    1. BackgroundRemover   image            -> RGBA cut-out
    2. ShapeGenerator      RGBA             -> mesh (+ optional generator state)
    3. Texturer            mesh + RGBA      -> textured GLB (face budget, UVs, PBR textures, export)
    (+) GlbPostProcess     GLB + RGBA       -> GLB (opt-in steps after stage 3, e.g. photo reprojection)

A model lives in a module of the `stages` package (`stages/<name>.py` or `stages/<name>/__init__.py`) that
defines `register(registry)`. `discover()` imports every such module and calls it. Importing a module must be
cheap and must not fail when the model's optional dependencies or weights are missing: heavy imports go
inside the factory, and `ModelSpec.available()` says whether the model can run here (packages; missing weights do not count).

The weights each model needs, their sizes and the download are in model_weights.py; `ModelSpec.status()` joins the two.

This file has no torch/trimesh imports at module level so that the registry can be listed anywhere.
"""
from __future__ import annotations

import dataclasses
import importlib
import pkgutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, runtime_checkable

STAGES = ("background", "shape", "texture", "post")

BACKENDS = ("cuda", "rocm")
PLATFORMS = ("linux", "wsl", "windows")


# ----------------------------------------------------------------------------- what a model declares

@dataclass(frozen=True)
class Requirements:
    """Resources and support a model declares. Measured, not guessed: `vram_gib` is the peak reserved by PyTorch's
    caching allocator (torch.cuda.max_memory_reserved, plus anything allocated outside PyTorch) and `ram_gib` the peak
    process RSS, at the model's default options on the reference case named in `measured_on`. The device peak
    (cudaMemGetInfo) adds the CUDA context and other processes and is recorded for information only."""
    vram_gib: float                       # allocator reserved peak at defaults (<= 5.0 to ship: the 6 GB laptop's cap)
    ram_gib: float                        # peak process RSS at defaults, streaming on (must be <= 8 to ship)
    backends: frozenset = frozenset(BACKENDS)      # "cuda", "rocm"
    platforms: frozenset = frozenset(PLATFORMS)    # "linux", "wsl", "windows"
    license: str = ""                     # e.g. "code MIT, weights MIT"
    weights: tuple = ()                   # ((hf_repo, pinned_revision), ...) the model reads, offline
    measured_on: str = ""                 # e.g. "RTX 3060 Laptop 6 GB (WSL2), Radeon 780M"


@dataclass(frozen=True)
class Option:
    """A model-specific option the UI and the CLI render generically (stage params carry the common ones)."""
    name: str                             # key in params.extra
    default: Any
    label: str = ""
    choices: tuple = ()                   # () = free value of the default's type
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    info: str = ""


@dataclass(frozen=True)
class Status:
    state: str                            # "ready" | "download" (can run here, weights missing) | "unavailable"
    reason: str = ""                      # when not ready
    missing: tuple = ()                   # model_weights.Item, ... to download


@dataclass
class ModelSpec:
    stage: str                            # one of STAGES
    key: str                              # unique within the stage, e.g. "trellis2_512", "triposg"
    label: str                            # shown in the UI
    factory: Callable[["Runtime"], Any]   # builds the implementation (heavy imports here)
    requirements: Requirements
    options: tuple = ()                   # Option, ...
    default: bool = False                 # the stage's default model (exactly one per stage)
    # shape generators: the format tag of the state they return (None = mesh only)
    state_format: Optional[str] = None
    # texturers: state formats they can use, and whether they texture a mesh without state (external mesh). Continuing
    # a state runs the shape model's pipeline again: such a run also needs the weights of the model that made the shape
    # (artifacts.texture_models)
    accepts_states: tuple = ()
    accepts_external_mesh: bool = True
    # shape generators: defaults of the common export options for their shapes, e.g. {"alpha_mask": True} for a
    # model whose textures carry transparent backdrops (TextureParams fields left at None take these)
    export_defaults: dict = field(default_factory=dict)
    # values the web UI sets when this model is chosen, measured or already its defaults: shape generators {"steps"},
    # texturers the fields of TextureParams. Only shown and sent by the UI: the CLI, the API and Job do not read it
    recommended: dict = field(default_factory=dict)
    # shape generators: the background model whose cut-outs they were measured with (the staged UI pre-selects it and
    # the normal mode uses it; another background still works, the job records a warning). None = the stage default
    preferred_background: Optional[str] = None
    description: str = ""
    # -> (ok, reason when not ok): can it run here (e.g. Python packages)? Missing weights are `needs`' business
    available: Callable[[], tuple] = lambda: (True, "")
    # (options chosen or None) -> keys of model_weights.ITEMS (or AnyPipeline) the model reads, e.g.
    # lambda extra: ("triposg",)
    needs: Callable[[Optional[dict]], tuple] = lambda extra=None: ()

    def runnable(self) -> tuple:
        """(ok, reason): the declared backend and platform, a GPU this process can use, and the model's own
        availability, weights aside (so that no download is offered for a model that could not start)."""
        backend = current_backend()
        if backend not in self.requirements.backends:
            return False, CPU_ONLY if backend == "cpu" else f"not supported on {backend}"
        if current_platform() not in self.requirements.platforms:
            return False, f"not supported on {current_platform()}"
        if backend != "cpu":
            ok, why = gpu_visible()
            if not ok:
                return False, why
        try:
            return self.available()
        except Exception as e:  # a broken check must not break the listing
            return False, f"availability check failed: {e}"

    def status(self, extra=None) -> Status:
        """Read from the disk at every call, without network: after a download it changes without a restart."""
        ok, why = self.runnable()
        if not ok:
            return Status("unavailable", why)
        try:
            from model_weights import missing
            items = tuple(missing(self.needs(extra)))
        except Exception as e:
            return Status("unavailable", f"weights check failed: {type(e).__name__}: {e}")
        if not items:
            return Status("ready")
        size = sum(i.download_bytes for i in items) / 1e9
        return Status("download", f"weights not downloaded ({size:.1f} GB): {', '.join(i.name for i in items)}", items)

    def check(self) -> tuple:
        """(ok, reason): ready to run now, weights included."""
        s = self.status()
        return s.state == "ready", s.reason


# ----------------------------------------------------------------------------- data passed between stages

@dataclass
class ShapeParams:
    seed: int = 42
    steps: Optional[int] = None           # sampling steps; None = the model's default
    extra: dict = field(default_factory=dict)   # model Options by name


@dataclass
class TextureParams:
    seed: int = 42
    steps: Optional[int] = None
    texture_size: int = 2048              # 1024 / 2048 / 4096
    faces: int = 200_000                  # face budget of the GLB
    simplifier: str = "auto"              # "auto" | "cumesh" | "meshopt" (engine.SIMPLIFIERS)
    normal_map: bool = True               # bake the full-resolution surface into a normal map
    remove_hidden: bool = True            # drop the never-visible inner surface before simplifying
    alpha_mask: Optional[bool] = None     # remove transparent backdrops (alphaMode MASK, cutoff 0.1); None = the
                                          # shape model's export_defaults, else off
    export_device: str = "gpu"            # "gpu" | "cpu": closest-point queries and texture fill of the export
                                          # (export_backends); "gpu" is what every texturer did before the choice
    extra: dict = field(default_factory=dict)


EXPORT_DEVICES = ("gpu", "cpu")


def export_backends(device):
    """engine.export_glb's `bvh` and `texture_fill` for an export device: "gpu" keeps TRELLIS_BVH (the GPU unless
    cubvh is missing) and fills the texture on the GPU; "cpu" uses libigl and cv2's inpainting (the previous
    behavior). The normal mode and every texturer pass these, so the choice means the same everywhere."""
    if device not in EXPORT_DEVICES:
        raise ValueError(f"export device {device!r}: one of {', '.join(EXPORT_DEVICES)}")
    return {"bvh": None, "texture_fill": "gpu"} if device == "gpu" else {"bvh": "cpu", "texture_fill": "telea"}


@dataclass
class ShapeResult:
    """mesh: trimesh.Trimesh in the interchange frame (see FRAME). state: None, or a dict with
    state["format"] == the spec's state_format; only CPU tensors, numpy arrays and plain Python values
    (it is saved with torch.save and reloaded for stage 3). info: anything worth recording (seed, steps...)."""
    mesh: Any
    state: Optional[dict] = None
    info: dict = field(default_factory=dict)


@dataclass
class TextureResult:
    glb: Path                             # the file written (== the `output` argument)
    info: dict = field(default_factory=dict)    # options actually used (e.g. the simplifier "auto" chose)


# Interchange frame for meshes between stages: glTF convention, +Y up, the subject faces +Z (towards the camera
# of the input image), centered on the bounding-box center, longest bounding-box side 1 (inside [-0.5, 0.5]^3).
# Generators return meshes in this frame. Texturers accept any frame and write the GLB in the frame of the
# mesh they were given (an uploaded mesh keeps its own scale and position).
FRAME = "gltf-y-up-front-z-unit"


# ----------------------------------------------------------------------------- the interfaces

@runtime_checkable
class BackgroundRemover(Protocol):
    def remove(self, image, ctx: "Context"):
        """PIL image -> PIL RGBA cut-out, NOT cropped (generators crop and normalize themselves).
        May downscale (TRELLIS.2: longest side <= 1024). An input that already has a non-trivial alpha
        channel is returned with that alpha (the user's own cut-out wins)."""

    def unload(self) -> None: ...


@runtime_checkable
class ShapeGenerator(Protocol):
    def generate(self, rgba, params: ShapeParams, ctx: "Context") -> ShapeResult: ...

    def unload(self) -> None: ...


@runtime_checkable
class Texturer(Protocol):
    def texture(self, mesh, rgba, params: TextureParams, output: Path, ctx: "Context",
                state: Optional[dict] = None) -> TextureResult:
        """mesh: trimesh.Trimesh (any frame), rgba: the stage 1 cut-out, state: a generator state in one of
        the spec's accepts_states, or None (external mesh). Writes the GLB to `output`."""

    def unload(self) -> None: ...


@runtime_checkable
class GlbPostProcess(Protocol):
    def apply(self, glb: Path, rgba, output: Path, ctx: "Context", **options) -> dict:
        """Reads `glb`, writes `output` (a copy of the input when it decides not to change anything), returns
        a report dict with at least {"applied": bool, "reason": str}."""

    def unload(self) -> None: ...


INTERFACES = {"background": BackgroundRemover, "shape": ShapeGenerator, "texture": Texturer,
              "post": GlbPostProcess}


# ----------------------------------------------------------------------------- what the framework provides

class Context:
    """Passed to every call. `ctx.stage(name)` records wall time, GPU and RSS peaks of a sub-step (engine.Timer
    rows); `ctx.progress(fraction, text)` reports progress to the UI; `ctx.workdir` is a scratch folder of the
    current stage output (kept with the artifact)."""

    def __init__(self, timer=None, progress=None, workdir=None, verbose=False):
        if timer is None:
            from engine import Timer
            timer = Timer(verbose=verbose)
        self.timer = timer
        self._progress = progress
        self.workdir = Path(workdir) if workdir else None

    def stage(self, name):
        return self.timer(name)

    def progress(self, fraction, text=""):
        if self._progress is not None:
            self._progress(fraction, text)


class Runtime:
    """Shared, lazily built resources: one per process. Models get it in their factory.
    `engine(pipelines)` returns the TRELLIS.2 engine (weight streaming, lean/tiled decoders, memory pool) so that
    TRELLIS.2-based models share one pipeline object instead of loading their own."""

    def __init__(self, stream=True, verbose=False):
        self.stream, self.verbose = stream, verbose
        self._engine, self._gpu_ready = None, False
        self.cache = {}                   # models may keep shared objects here (key: their module name)

    def engine(self, pipelines=None):
        from engine import Engine, available_pipelines
        wanted = list(pipelines or available_pipelines())
        if self._engine is None or not set(wanted) <= set(self._engine.pipelines):
            have = list(self._engine.pipelines) if self._engine is not None else []
            order = ["512", "1024", "1024_cascade"]
            union = sorted(set(have) | set(wanted), key=order.index)
            self._engine = None
            from engine import release_memory
            release_memory()
            self._engine = Engine(pipelines=union, stream=self.stream, verbose=self.verbose)
        return self._engine

    def prepare_gpu(self):
        """For models that use the GPU without engine(), before their first stage: the engine's allocator cap (native
        Windows and WSL2), and CUDA initialized so that the stage's device peak is recorded. Once per process; nothing to
        do when an engine exists (it set the cap)."""
        if self._engine is None and not self._gpu_ready:
            import torch
            from engine import limit_gpu_memory
            limit_gpu_memory()
            torch.cuda.init()
            self._gpu_ready = True

    def current_engine(self):
        """The engine built so far (None before the first engine() call); never builds one."""
        return self._engine

    def set_engine(self, engine):
        """Share an engine built elsewhere (the web UI builds one for the normal mode)."""
        self._engine = engine


DEVICE_MASKS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
CPU_ONLY = "PyTorch here is a CPU-only build: install the CUDA or ROCm build (setup.sh, setup.ps1)"


def current_backend() -> str:
    """The backend PyTorch was built for: "rocm", "cuda", or "cpu" (a CPU-only build, or no PyTorch). Only the
    build: gpu_visible() says whether this process sees a device."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if getattr(torch.version, "hip", None) is not None:
        return "rocm"
    return "cuda" if getattr(torch.version, "cuda", None) is not None else "cpu"


def gpu_visible() -> tuple:
    """(ok, reason): whether this process sees a GPU of its backend. ROCm builds answer through torch.cuda too."""
    import os
    backend = current_backend()
    if backend == "cpu":
        return False, CPU_ONLY
    masks = {v: os.environ[v] for v in DEVICE_MASKS if v in os.environ}
    for name, value in masks.items():
        # a list that starts empty or with -1 hides every device; the ROCm runtime aborts the process on "-1"
        # instead of answering, so torch is not asked
        if value.split(",")[0].strip() in ("", "-1"):
            return False, f"no GPU visible to this process ({name}={value!r})"
    try:
        import torch
        if torch.cuda.is_available():
            return True, ""
    except Exception as e:  # a broken driver must not break the listing
        return False, f"GPU check failed: {type(e).__name__}: {e}"
    return False, (f"PyTorch ({backend}) sees no GPU: check the driver"
                   + "".join(f", {k}={v!r}" for k, v in masks.items()))


def current_platform() -> str:
    if sys.platform == "win32":
        return "windows"
    try:
        if "microsoft" in Path("/proc/version").read_text().lower():
            return "wsl"
    except OSError:
        pass
    return "linux"


# ----------------------------------------------------------------------------- the registry

class Registry:
    def __init__(self):
        self.specs = {s: {} for s in STAGES}
        self.errors = {}                  # module name -> import/register error
        self._instances = {}

    def add(self, spec: ModelSpec):
        if spec.stage not in STAGES:
            raise ValueError(f"unknown stage {spec.stage!r} (one of {STAGES})")
        if spec.key in self.specs[spec.stage]:
            raise ValueError(f"duplicate {spec.stage} model {spec.key!r}")
        if spec.default and any(s.default for s in self.specs[spec.stage].values()):
            raise ValueError(f"two default {spec.stage} models")
        self.specs[spec.stage][spec.key] = spec

    def get(self, stage, key) -> ModelSpec:
        return self.specs[stage][key]

    def list(self, stage, only_available=True):
        """Specs of a stage, the default first. only_available: the ones ready to run; False: all of them, also those
        whose weights are to be downloaded and those that cannot run here (spec.status() tells them apart)."""
        out = sorted(self.specs[stage].values(), key=lambda s: (not s.default, s.key))
        return [s for s in out if s.check()[0]] if only_available else out

    def default(self, stage) -> Optional[ModelSpec]:
        return next((s for s in self.specs[stage].values() if s.default), None)

    def instance(self, stage, key, runtime: Runtime):
        """The model object (built once per process; `unload_others` frees the rest of the stage)."""
        k = (stage, key)
        if k not in self._instances:
            obj = self.get(stage, key).factory(runtime)
            if not isinstance(obj, INTERFACES[stage]):
                raise TypeError(f"{stage} model {key!r} does not implement {INTERFACES[stage].__name__}")
            self._instances[k] = obj
        return self._instances[k]

    def unload_others(self, keep=()):
        """Call unload() on every built model not in `keep` ((stage, key) pairs), then free memory."""
        for k, obj in self._instances.items():
            if k not in keep:
                obj.unload()
        from engine import release_memory
        release_memory()

    def describe(self, only_available=False):
        rows = []
        for stage in STAGES:
            for s in self.list(stage, only_available=only_available):
                st = s.status()
                r = s.requirements
                rows.append({"stage": stage, "key": s.key, "label": s.label, "default": s.default,
                             "available": st.state == "ready", "state": st.state, "reason": st.reason,
                             "missing": [i.key for i in st.missing],
                             "download_bytes": sum(i.download_bytes for i in st.missing), "vram_gib": r.vram_gib, "ram_gib": r.ram_gib,
                             "backends": sorted(r.backends), "platforms": sorted(r.platforms),
                             "license": r.license, "state_format": s.state_format,
                             "accepts_states": list(s.accepts_states),
                             "accepts_external_mesh": s.accepts_external_mesh})
        return rows


REGISTRY = Registry()
_DISCOVERED = False


def discover(registry: Registry = REGISTRY) -> Registry:
    """Import every module of the `stages` package that defines register(registry) (once per process)."""
    global _DISCOVERED
    if _DISCOVERED and registry is REGISTRY:
        return registry
    import stages
    for info in sorted(pkgutil.iter_modules(stages.__path__), key=lambda i: i.name):
        if info.name in ("registry", "artifacts", "cli") or info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"stages.{info.name}")
            if hasattr(mod, "register"):
                mod.register(registry)
        except Exception as e:  # one broken module must not hide the others
            registry.errors[info.name] = f"{type(e).__name__}: {e}"
    if registry is REGISTRY:
        _DISCOVERED = True
    return registry


def options_with_defaults(spec: ModelSpec, extra: dict) -> dict:
    out = {o.name: o.default for o in spec.options}
    unknown = set(extra) - set(out)
    if unknown:
        raise ValueError(f"unknown options for {spec.stage}/{spec.key}: {sorted(unknown)}")
    out.update(extra)
    return out


def replace(params, **changes):
    return dataclasses.replace(params, **changes)


if __name__ == "__main__":  # python -m stages.registry: list the models and why some are unavailable
    import json
    reg = discover()
    print(json.dumps({"models": reg.describe(), "import_errors": reg.errors}, indent=1))
