"""Reusable TRELLIS.2 generation engine (AMD/ROCm and NVIDIA/CUDA; Linux, WSL2 and Windows), shared by
generate.py and app.py.

The engine loads the pipeline once and can then run any of the pipeline types it was built for.
With weight streaming (default) idle models take no RAM, so one engine can serve 512, 1024 and
1024_cascade without reloading anything.

Memory optimizations (all lossless):
- load only the flow models the selected pipeline types use;
- weight streaming: weights are read from disk straight into GPU memory only while a model runs
  (shims/streaming_models.py);
- requires_grad_(False) on every weight (FlexGEMM otherwise builds backward neighbour maps);
- chunked FP32 LayerNorm for large 2-D tensors;
- lean VAE decoders (shims/lean_decoder.py): row-blocked MLP and output head, in-place activations
  and residuals, inputs and weights released as soon as they are dead; same values, the texture
  decoders' peak on a large object at 1024 drops from 8.5 to 4.6 GiB, with bitwise-equal output;
- tiled VAE decoders (shims/tiled_decoder.py): on large objects the last decoder levels run region by
  region with a border as wide as the convolutions' reach; same output, the decoders' peak follows
  the tile size (bonsai at 1024: 4.6 -> 1.4 GiB). TRELLIS_DECODE_TILES=off restores whole-object decoding;
- release_memory() (gc + empty_cache + malloc_trim) after loading and after every stage;
- on native Windows and WSL2, the caching allocator is capped below the VRAM (limit_gpu_memory);
- patches that free decoder, export and CuMesh remeshing intermediates (patches/);
- everything under torch.no_grad(), no preview rendering, direct GLB export.
"""
import ctypes
import gc
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image

from download_models import EXCLUDED, PINS, PIPELINES

ROOT = Path(__file__).resolve().parent
REMBG = {"birefnet": "ZhengPeng7/BiRefNet", "rmbg2": "briaai/RMBG-2.0"}
MAIN_REPO = "microsoft/TRELLIS.2-4B"


# UV unwrapping: clusters larger than this are split before xatlas (0 = never split). xatlas handles
# each cluster on one thread with superlinear cost. On a 500k-face mesh whose fast clustering left one
# 191k-face cluster, xatlas took 482 s unsplit and 5.6 s split at 10k faces, with fewer seams (313k vs
# 340k output vertices), higher UV utilization (0.550 vs 0.540) and more uniform texel density.
MAX_CHART_FACES = int(os.environ.get("TRELLIS_MAX_CHART_FACES", "10000"))

# Final simplification at low face budgets: at or below MESHOPT_MAX_FACES the export reduces the remeshed
# mesh with CuMesh to max(MESHOPT_PRESIMPLIFY_FACTOR x target, MESHOPT_PRESIMPLIFY_MIN) faces, then with
# meshoptimizer (CPU, shims/meshopt_simplify.py) to the target. CuMesh's simplifier opens gaps in the thin
# double-layer shell of the remesh at these budgets; meshoptimizer keeps the surface closer to the
# full-resolution one (fewer gaps, lower distance, sharper texture). Above the threshold the export is
# CuMesh only, unchanged.
MESHOPT_MAX_FACES = 50_000
MESHOPT_PRESIMPLIFY_FACTOR = 10
MESHOPT_PRESIMPLIFY_MIN = 200_000
# With meshoptimizer, remove_hidden drops the hidden faces on the presimplified mesh, before meshoptimizer,
# from this budget up. Below it the hidden faces stay: at 5k and 2k faces the cuts left by the removal open
# into see-through holes as meshoptimizer coarsens the surface, and the GLB is worse than without it.
MESHOPT_HIDDEN_MIN_FACES = 10_000
SIMPLIFIERS = ("auto", "cumesh", "meshopt")

# "Remove transparent backdrops" (off by default): glTF alphaMode MASK with this cutoff, written only when the base
# color has texels with alpha below 1. Viewers draw alpha≈0 texels of an OPAQUE material as black planes (generated
# characters can carry a transparent backdrop over a large part of the surface); 0.1 keeps tinted glass, whose alpha
# is well above it. Off by default: some painted glass is generated with alpha≈0 and would disappear.
ALPHA_CUTOFF = 0.1


def glb_alpha_mask(path, cutoff=ALPHA_CUTOFF):
    """Set alphaMode MASK (alphaCutoff `cutoff`) on the materials of a GLB whose base color texture has texels with
    alpha below 1, in place. Only the JSON chunk changes (geometry, textures and every other byte stay).
    Returns True when the file was changed."""
    import struct
    from io import BytesIO
    import numpy as np
    data = Path(path).read_bytes()
    n = int.from_bytes(data[12:16], "little")
    js = json.loads(data[20:20 + n])
    rest = data[20 + n:]                                  # BIN chunk (header + data), unchanged
    bin_ = rest[8:8 + int.from_bytes(rest[0:4], "little")]
    changed = False
    for mat in js.get("materials", []):
        ref = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if ref is None:
            continue
        tex = js["textures"][ref["index"]]
        src = tex.get("source")
        for ext in ("EXT_texture_webp", "KHR_texture_basisu"):
            src = tex.get("extensions", {}).get(ext, {}).get("source", src)
        bv = js["bufferViews"][js["images"][src]["bufferView"]]
        off = bv.get("byteOffset", 0)
        img = Image.open(BytesIO(bin_[off:off + bv["byteLength"]]))
        if "A" not in img.getbands() or np.asarray(img.getchannel("A")).min() == 255:
            continue
        mat["alphaMode"], mat["alphaCutoff"] = "MASK", cutoff
        changed = True
    if not changed:
        return False
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + len(rest)))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(rest)
    return True


def _malloc_trim():
    if sys.platform != "linux":
        return None
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
    return trim


_MALLOC_TRIM = _malloc_trim()


def _driver_pages_to_ram():
    """True where the NVIDIA driver (WDDM: native Windows, WSL2) does not fail an allocation when the
    VRAM is full but pages GPU memory to system RAM."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if sys.platform == "win32":
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def limit_gpu_memory():
    """Cap the PyTorch caching allocator below the physical VRAM where the driver pages to RAM.

    On native Windows and WSL2 a cudaMalloc beyond the VRAM succeeds and the memory is paged to system
    RAM, so the caching allocator never sees an out-of-memory error and never returns its cached free
    blocks: reserved memory grows past the VRAM and the run gets many times slower (a 1024 generation
    of a complex object on a 6 GB laptop took 50+ minutes). With a cap the allocator frees its cache and
    retries when it reaches the limit, as it does on Linux when the VRAM is full. The cap leaves
    TRELLIS_GPU_RESERVE_GIB (default 1.0) for the CUDA context and the export's non-PyTorch buffers
    (CuMesh, cubvh); TRELLIS_GPU_RESERVE_GIB=-1 disables it. Allocation only, no change to the math."""
    reserve = float(os.environ.get("TRELLIS_GPU_RESERVE_GIB", "1.0"))
    if reserve < 0 or not _driver_pages_to_ram():
        return None
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = max(0.1, (total - reserve * 2**30) / total)
    torch.cuda.set_per_process_memory_fraction(fraction)
    return round(fraction * total / 2**30, 2)


def _expandable_segments():
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", ""))
    return "expandable_segments:true" in conf.replace(" ", "").lower()


def _extensions_in_torch_pool():
    """True when CuMesh (and cubvh) allocate from PyTorch's caching allocator (patches/cumesh-09, cubvh-02)."""
    try:
        import cumesh
        return bool(getattr(cumesh, "TORCH_ALLOCATOR", False))
    except ImportError:
        return False


class plain_segments_where_paged:
    """Export under WSL2 with expandable segments and extensions that allocate outside PyTorch: switch new
    allocations to plain cudaMalloc segments.

    Without patches/cumesh-09 and cubvh-02 the export also allocates outside PyTorch (CuMesh, the cubvh
    BVH: ~1-1.5 GiB on a 22M-face mesh). When the VRAM is full there, WSL2 answers the growth of an
    expandable segment with "device not ready" (the run aborts), while a plain cudaMalloc is paged to
    RAM (slower, but it completes). With them everything is in PyTorch's pool, under the allocator cap,
    and expandable segments stay on: plain segments fragment (bonsai's export ran out of memory under
    the 5.0 GiB cap of the laptop with 1.0 GiB reserved but free)."""

    def __enter__(self):
        self.active = _driver_pages_to_ram() and _expandable_segments() and not _extensions_in_torch_pool()
        if self.active:
            torch.cuda.empty_cache()
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")

    def __exit__(self, *exc):
        if self.active:
            torch.cuda.empty_cache()
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")


def attention_backends():
    """Attention backends in use (dense, sparse) and the flash_attn version: the generated sample depends on
    them (sdpa and flash_attn round differently; only flash_attn reproduces the original on CUDA)."""
    from trellis2.modules.attention import config as dense
    from trellis2.modules.sparse import config as sparse
    out = {"dense": dense.BACKEND, "sparse": sparse.ATTN}
    if "flash_attn" in out.values():
        import flash_attn
        out["flash_attn"] = getattr(flash_attn, "__version__", "?")
    return out


def release_memory():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def offload_models(pipe, *extra):
    """Every model of a low_vram pipeline (and `extra` modules) back at rest, off the GPU. The upstream pipeline
    moves a model to the GPU before use and back after without try/finally: after an error while a model loads, runs
    or decodes (an out-of-memory error above all) its weights would otherwise stay on the GPU for every later job of
    the process. Streamed models go back to "meta" (shims/streaming_models.py), the others to the CPU; the shape
    decoder's low_vram flag, set only around its use, is reset. pipe None: only `extra`. Nothing to do in all-gpu
    mode (models live on the GPU) or for a model already at rest."""
    if pipe is not None and not pipe.low_vram:
        return
    models = list(pipe.models.values()) + [pipe.image_cond_model, pipe.rembg_model] if pipe is not None else []
    for m in models + list(extra):
        if m is not None:
            m.cpu()
    decoder = pipe.models.get("shape_slat_decoder") if pipe is not None else None
    if decoder is not None and getattr(decoder, "low_vram", False):
        decoder.low_vram = False


def recover_after_failure(pipe, exc, *extra):
    """After a failed job: the models at rest (offload_models), the locals of the frames that raised `exc` dropped
    (the job's GPU tensors would stay alive as long as the caller holds the exception), memory released. The
    traceback keeps its files and lines; only its local variables are gone."""
    offload_models(pipe, *extra)
    traceback.clear_frames(exc.__traceback__)
    release_memory()


# The crop of Trellis2ImageTo3DPipeline.preprocess_image (and Pixal3D's copy of it): the box of the pixels with
# alpha > 0.8 * 255, then a square of side max(x1 - x0, y1 - y0) around its centre. No such pixel: NumPy fails on an
# empty reduction; a box of one pixel: a 0 x 0 image that fails later, in the conditioning.
CROP_ALPHA = 0.8 * 255
MIN_SUBJECT_PX = 8     # smallest accepted side of that box, in pixels (a smaller box is not a subject to reconstruct)


class InputImageError(ValueError):
    """An input image the crop cannot use. The message is for the user; it is raised before any 3D inference."""


def has_own_alpha(image):
    """True where preprocess_image takes the image's alpha as the cut-out (RGBA with a pixel below 255), so it
    does not run background removal."""
    return isinstance(image, Image.Image) and image.mode == "RGBA" and image.getchannel("A").getextrema()[0] < 255


def check_cutout(rgba, removed=None):
    """Raise InputImageError where the TRELLIS.2 crop of `rgba` would fail or come out empty. `rgba` is the cut-out
    the crop sees (stages.trellis2.cutout's output); removed: its alpha comes from background removal (True), from
    the uploaded file (False), or either (None: a staged cut-out). A fully opaque or non-RGBA image passes:
    preprocess_image runs background removal on it. Three outcomes for a cut-out:
    - fully transparent (alpha 0 everywhere): refused, there is nothing to reconstruct;
    - a visible subject with no pixel above 80% opacity (alpha <= 204): refused, the crop would keep nothing
      (premultiplied by such an alpha the subject would also come out dimmed);
    - a subject whose opaque box is under MIN_SUBJECT_PX pixels on its longest side (one pixel, a speck): refused.
    Any other cut-out passes unchanged: the crop is the one it always was."""
    import numpy as np
    if not has_own_alpha(rgba):
        return
    alpha = np.asarray(rgba.getchannel("A"))
    top = int(alpha.max())
    photo = "Use a photo where the object stands out from the background"
    upload = "upload the image without transparency so that background removal cuts the subject out"
    if top == 0:
        raise InputImageError({
            True: f"Background removal found no subject in this image. {photo}.",
            False: f"The image is fully transparent: its alpha channel hides every pixel. Upload a cut-out with a "
                   f"visible subject, or {upload}.",
            None: f"The cut-out is fully transparent: there is no subject to reconstruct. {photo}, or a cut-out "
                  f"with a visible subject."}[removed])
    if top <= CROP_ALPHA:
        need = f"the crop keeps only pixels above 80% opacity (alpha > {int(CROP_ALPHA)})"
        raise InputImageError({
            True: f"Background removal found no clear subject: its mask reaches at most {top}/255 and {need}. "
                  f"{photo}.",
            False: f"The subject is semi-transparent everywhere (highest alpha {top}/255): {need}. Make the "
                   f"subject opaque in the cut-out, or {upload}.",
            None: f"The cut-out is semi-transparent everywhere (highest alpha {top}/255): {need}. {photo}, or "
                  f"make the subject opaque in the cut-out."}[removed])
    ys, xs = np.nonzero(alpha > CROP_ALPHA)
    side = int(max(xs.max() - xs.min(), ys.max() - ys.min())) + 1
    if side < MIN_SUBJECT_PX:
        raise InputImageError(
            f"The subject is too small: its opaque part spans {side} px in a {rgba.width} x {rgba.height} image "
            f"(at least {MIN_SUBJECT_PX} px are needed). Use a larger cut-out or a photo framed closer to the "
            "object.")


def preprocess_checked(pipe, image):
    """pipe.preprocess_image(image) with the input checked before the crop. The same calls as the staged mode: the
    cut-out (stages.trellis2.cutout, the first half of preprocess_image), check_cutout, then preprocess_image of
    the cut-out, which crops it as before (already RGBA with alpha and at most 1024 px, it is not removed or resized
    again). Raises InputImageError for an input the crop cannot use. Anything but a PIL image (the fake pipelines
    of the CPU tests take arrays) goes to preprocess_image unchanged."""
    from stages.trellis2 import cutout
    if not isinstance(image, Image.Image):
        return pipe.preprocess_image(image)
    removed = not has_own_alpha(image)
    rgba = cutout(pipe, image)
    check_cutout(rgba, removed=removed)
    return pipe.preprocess_image(rgba)


def chunked_layer_norm(module, x, original, max_elements=8 * 1024 * 1024):
    """Normalize large 2-D half/bf16 inputs in FP32 row blocks instead of one FP32 copy."""
    if (x.ndim != 2 or tuple(module.normalized_shape) != (x.shape[-1],)
            or x.dtype not in (torch.float16, torch.bfloat16)
            or x.numel() <= max_elements or torch.is_grad_enabled()):
        return original(module, x)
    rows = max(1, max_elements // x.shape[1])
    out = torch.empty_like(x)
    for s in range(0, x.shape[0], rows):
        e = min(s + rows, x.shape[0])
        out[s:e].copy_(F.layer_norm(x[s:e].float(), module.normalized_shape,
                                    module.weight, module.bias, module.eps))
    return out


if sys.platform == "win32":
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    _kernel32 = ctypes.WinDLL("kernel32")
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters),
                                                  wintypes.DWORD]
    _kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

    def _working_set():
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        _kernel32.K32GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters

    def rss_now_gib():
        return _working_set().WorkingSetSize / 2**30

    def rss_peak_gib():
        return _working_set().PeakWorkingSetSize / 2**30
else:
    import resource

    def rss_now_gib():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
        return 0.0

    def rss_peak_gib():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


class DevicePeak:
    """Peak of the device memory in use (cudaMemGetInfo: PyTorch's pool plus everything else on the
    GPU, other processes included), sampled from a thread every `interval` seconds while active."""

    def __init__(self, interval=0.02):
        self.interval, self.peak, self._stop = interval, 0, None

    def __enter__(self):
        import threading
        self.peak = 0
        if not torch.cuda.is_initialized():
            return self
        self._stop = threading.Event()

        def run():
            while not self._stop.is_set():
                free, total = torch.cuda.mem_get_info()
                self.peak = max(self.peak, total - free)
                self._stop.wait(self.interval)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._stop.set()
            self._thread.join()
            free, total = torch.cuda.mem_get_info()
            self.peak = max(self.peak, total - free)
            self._stop = None

    @property
    def gib(self):
        return round(self.peak / 2**30, 2)


class Timer:
    """Per-stage wall time, GPU memory peaks and process RSS."""

    def __init__(self, verbose=True):
        self.rows = []
        self.verbose = verbose
        self.phases = []                      # sub-stages (phase()), e.g. the decoders and the remesh
        self._carry = (0, 0)                  # peaks of the current stage before its last phase reset

    def phase(self, name, fn):
        """Wrap `fn` so that each call is recorded as a sub-stage (time and GPU peaks). The allocator
        peak is reset for the call; the enclosing stage keeps the larger of its peaks."""
        timer = self

        def wrapped(*args, **kwargs):
            gpu = torch.cuda.is_initialized()
            if gpu:
                torch.cuda.synchronize()
                timer._carry = (max(timer._carry[0], torch.cuda.max_memory_allocated()),
                                max(timer._carry[1], torch.cuda.max_memory_reserved()))
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            dev = DevicePeak().__enter__()
            try:
                return fn(*args, **kwargs)
            finally:
                dev.__exit__()
                if gpu:
                    torch.cuda.synchronize()
                    pa, pr = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                    timer._carry = (max(timer._carry[0], pa), max(timer._carry[1], pr))
                    free, total = torch.cuda.mem_get_info()
                    timer.phases.append({"phase": name, "seconds": round(time.perf_counter() - t, 2),
                                         "peak_alloc_gib": round(pa / 2**30, 2),
                                         "peak_reserved_gib": round(pr / 2**30, 2),
                                         # device memory in use, PyTorch or not: peak and at the end
                                         "device_peak_gib": dev.gib,
                                         "device_used_end_gib": round((total - free) / 2**30, 2)})
        return wrapped

    def __call__(self, name):
        timer = self

        class _Stage:
            def __enter__(self):
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                timer._carry = (0, 0)
                self.dev = DevicePeak().__enter__()
                self.t = time.perf_counter()
                if timer.verbose:
                    print(f"[stage] {name} ...", flush=True)

            def __exit__(self, *exc):
                gpu = torch.cuda.is_initialized()
                if gpu:
                    torch.cuda.synchronize()
                self.dev.__exit__()
                pa = max(torch.cuda.max_memory_allocated(), timer._carry[0]) if gpu else 0
                pr = max(torch.cuda.max_memory_reserved(), timer._carry[1]) if gpu else 0
                row = {"stage": name, "seconds": round(time.perf_counter() - self.t, 2),
                       "peak_alloc_gib": round(pa / 2**30, 2) if gpu else 0.0,
                       "peak_reserved_gib": round(pr / 2**30, 2) if gpu else 0.0,
                       "device_peak_gib": self.dev.gib,
                       "max_rss_gib": round(rss_peak_gib(), 2), "rss_now_gib": round(rss_now_gib(), 2),
                       "ok": exc[0] is None}
                timer.rows.append(row)
                if timer.verbose:
                    print(f"[stage] {name}: {row}", flush=True)
                release_memory()
        return _Stage()


def write_glb(mesh, path):
    """trimesh's GLB export, with the textures encoded to WebP in parallel threads beforehand (the same
    PIL call trimesh makes, so the same bytes); one texture after the other took ~0.4 s. Only the normal
    map is lossless: lossy WebP halves the chroma resolution, and its channels are a direction, not a color."""
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    import trimesh.exchange.gltf as gltf

    material = getattr(getattr(mesh, "visual", None), "material", None)
    images = [getattr(material, name, None) for name in
              ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "emissiveTexture", "occlusionTexture")]
    images = [im for im in images if hasattr(im, "format")]

    normal_options = {"lossless": True, "quality": 50}  # here quality is the effort: the pixels are exact at any value

    def encode(im):
        with BytesIO() as f:
            im.save(f, format="WEBP", **(normal_options if im is getattr(material, "normalTexture", None) else {}))
            return f.getvalue()

    with ThreadPoolExecutor(max(len(images), 1)) as pool:
        encoded = dict(zip(map(id, images), pool.map(encode, images)))
    append_image = gltf._append_image

    def append_encoded(img, tree, buffer_items, extension_webp):
        data = encoded.get(id(img)) if extension_webp else None
        if data is None:
            return append_image(img, tree, buffer_items, extension_webp)
        index = gltf._buffer_append(buffer_items, data)
        tree["images"].append({"bufferView": index, "mimeType": "image/webp"})
        return len(tree["images"]) - 1

    gltf._append_image = append_encoded
    try:
        mesh.export(str(path), file_type="glb", extension_webp=True)
    finally:
        gltf._append_image = append_image
    return path


def model_snapshot(repo, local_only=True):
    return snapshot_download(repo, revision=PINS[repo], local_files_only=local_only)


def available_pipelines():
    """Pipeline types whose checkpoints are all downloaded locally. A snapshot without pipeline.json (a download cut
    before it) has none; one that cannot be read is removed, so that the plan of the next run fetches it again."""
    try:
        snap = Path(model_snapshot(MAIN_REPO))
    except Exception:
        return []
    manifest = snap / "pipeline.json"
    try:
        models = json.loads(manifest.read_text(encoding="utf-8"))["args"]["models"]
        if not all(isinstance(v, str) for v in models.values()):
            raise TypeError("a model that is not a path")
    except FileNotFoundError:
        return []
    except (ValueError, KeyError, TypeError, AttributeError) as e:     # ValueError: also JSON and UTF-8 errors
        from model_weights import discard
        discard(manifest)
        print(f"{MAIN_REPO}: pipeline.json could not be read ({type(e).__name__}) and was removed; the web UI fetches "
              "it again with the next run that needs TRELLIS.2", file=sys.stderr)
        return []
    except OSError as e:
        print(f"{MAIN_REPO}: pipeline.json could not be read ({e.strerror})", file=sys.stderr)
        return []
    ok = []
    for p in PIPELINES:
        needed = [v for k, v in models.items() if k not in EXCLUDED[p] and v.startswith("ckpts/")]
        if all((snap / f"{v}.safetensors").exists() for v in needed):
            ok.append(p)
    return ok


def absolute_models(models, root, path=Path):
    """Model entries of pipeline.json relative to the snapshot `root`, made absolute (`path`: Path, or
    PureWindowsPath to check the Windows semantics on any host)."""
    return {k: v if path(v).is_absolute() else str(path(root) / v) for k, v in models.items()}


def pipeline_location(cfg_path, path=Path):
    """(path, config_file) for Pipeline.from_pretrained of the session pipeline.json. The upstream loader opens
    f"{path}/{config_file}" and loads each model at f"{path}/{entry}" or else at the entry itself, so the session
    folder is the root and the entries are absolute. A path relative to the snapshot (os.path.relpath) raises
    ValueError on Windows when the session and the Hub cache are on different drives, and points elsewhere when
    the cache sits behind a symlink ('..' follows the link target)."""
    cfg_path = path(cfg_path)
    if not cfg_path.is_absolute():
        cfg_path = path(os.path.abspath(cfg_path))
    return str(cfg_path.parent), cfg_path.name


def build_config(pipelines, low_vram, session, rembg):
    """Write a pipeline.json that keeps only the flow models the given pipeline types need."""
    needed = [MAIN_REPO, "microsoft/TRELLIS-image-large",
              "facebook/dinov3-vitl16-pretrain-lvd1689m", REMBG[rembg]]
    snap = {r: model_snapshot(r) for r in needed}
    config = json.loads((Path(snap[MAIN_REPO]) / "pipeline.json").read_text())
    models = config["args"]["models"]
    excluded = set.intersection(*(set(EXCLUDED[p]) for p in pipelines))
    for name in excluded:
        models.pop(name)
    models["sparse_structure_decoder"] = str(Path(snap["microsoft/TRELLIS-image-large"]) / "ckpts/ss_dec_conv3d_16l8_fp16")
    # every checkpoint by absolute path: the pipeline loads from the session folder (see Engine), which may sit on
    # another drive than the Hub cache or reach it through a symlink
    config["args"]["models"] = absolute_models(models, snap[MAIN_REPO])
    cond = config["args"]["image_cond_model"]["args"]
    cond["model_name"] = snap[cond["model_name"]]
    # Background removal: BiRefNet (MIT) instead of RMBG-2.0 (CC BY-NC); same BiRefNet wrapper
    assert config["args"]["rembg_model"]["name"] == "BiRefNet", config["args"]["rembg_model"]
    config["args"]["rembg_model"]["args"]["model_name"] = snap[REMBG[rembg]]
    config["args"]["low_vram"] = low_vram
    config["args"]["default_pipeline_type"] = pipelines[0]
    session.mkdir(parents=True, exist_ok=True)
    path = session / "pipeline.json"
    path.write_text(json.dumps(config, indent=1))
    return snap[MAIN_REPO], path


class Engine:
    def __init__(self, pipelines=("512",), stream=True, profile="low-vram", rembg="birefnet",
                 rembg_dtype="fp16", chunk_norm=True, session=None, verbose=True):
        if stream and profile != "low-vram":
            raise ValueError("stream requires profile low-vram (disable streaming with all-gpu)")
        self.pipelines = list(pipelines)
        self.stream, self.profile, self.rembg, self.rembg_dtype = stream, profile, rembg, rembg_dtype
        self.verbose = verbose
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        from trellis2.modules.norm import LayerNorm32

        if chunk_norm and not getattr(LayerNorm32, "_chunked", False):
            original = LayerNorm32.forward
            LayerNorm32.forward = lambda self, x: chunked_layer_norm(self, x, original)
            LayerNorm32._chunked = True
        if chunk_norm:
            # same decoder outputs with a much lower peak at 1024 (shims/lean_decoder.py)
            import lean_decoder
            lean_decoder.install()

        self.gpu_limit_gib = limit_gpu_memory()
        if verbose and self.gpu_limit_gib:
            print(f"[engine] GPU memory capped at {self.gpu_limit_gib} GiB (the driver would page to RAM)")

        self.session = Path(session) if session else ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
        _, cfg_path = build_config(self.pipelines, profile == "low-vram", self.session, rembg)
        self.timer = Timer(verbose)

        if stream:
            import streaming_models
            import trellis2.models as trellis_models
            self._streaming = streaming_models
            orig = getattr(trellis_models, "_orig_from_pretrained", trellis_models.from_pretrained)
            trellis_models._orig_from_pretrained = orig

            def _streamed_from_pretrained(path, **kwargs):
                # build without random init and without weights in RAM; weights come from the file on use
                if kwargs or not os.path.exists(f"{path}.json"):
                    module = orig(path, **kwargs)
                    streaming_models.StreamedModule(module, f"{path}.safetensors", os.path.basename(path))
                else:
                    module = streaming_models.construct_streamed(path, trellis_models, orig)
                release_memory()
                return module
            trellis_models.from_pretrained = _streamed_from_pretrained

        with self.timer("load"):
            root, cfg_name = pipeline_location(cfg_path)
            pipe = Trellis2ImageTo3DPipeline.from_pretrained(root, config_file=cfg_name)
            for m in list(pipe.models.values()) + [pipe.image_cond_model.model, pipe.rembg_model.model]:
                if m is not None:
                    m.requires_grad_(False)
            if rembg_dtype == "fp16":
                # BiRefNet in fp16: equivalent masks (IoU 0.988 vs RMBG-2.0, same as fp32), 4x faster
                pipe.rembg_model.model.half()
            if stream:
                cfg_args = json.loads(cfg_path.read_text())["args"]
                for wrapper, key in ((pipe.image_cond_model, "image_cond_model"),
                                     (pipe.rembg_model, "rembg_model")):
                    weights = Path(cfg_args[key]["args"]["model_name"]) / "model.safetensors"
                    self._streaming.StreamedModule(wrapper.model, weights, key)
                release_memory()
            # all-gpu: moves every model to the GPU; low-vram: only sets the device, the pipeline
            # moves each model to the GPU while it runs.
            pipe.cuda()
        if chunk_norm:
            import lean_decoder
            lean_decoder.install_pipeline(pipe)
        self.pipe = pipe
        self.load_row = self.timer.rows[-1]

    def preprocess(self, image):
        """Background removal (if the image has no alpha) + crop; returns an RGBA PIL image. An input the crop
        cannot use (fully transparent, no opaque pixel, a speck) raises InputImageError before any inference."""
        try:
            with torch.no_grad():
                return preprocess_checked(self.pipe, image)
        except BaseException as e:
            recover_after_failure(self.pipe, e)
            raise

    def generate(self, image, output, pipeline="512", seed=42, steps=12, texture_size=1024,
                 decimation=200000, preprocessed=False, max_chart_faces=MAX_CHART_FACES, normal_map=True,
                 remove_hidden=True, bvh=None, texture_fill="gpu", one_sided=False,
                 remesh_project=0.0, simplifier="auto", alpha_mask=False):
        """Image (path or PIL) -> GLB at `output`. Returns a report dict with per-stage stats.

        bvh: "gpu" (MIT cubvh) or "cpu" (libigl) for the closest-point queries of the export; None keeps
        TRELLIS_BVH (default gpu; cpu when cubvh is not installed). texture_fill: "gpu" or "telea"
        (cv2.inpaint, the original) for the texels outside the UV charts. one_sided: remesh only the outer
        side of the band, without the inner surface built inside thick parts (needs patches/cumesh-05 and
        trellis2-10). remesh_project: move the remeshed
        vertices this fraction of the way back to the extracted surface (0 = keep the one-voxel offset of
        the remesh, the previous behavior; 1 = onto the surface). simplifier: final simplification of the
        export, "auto" (meshoptimizer at or below MESHOPT_MAX_FACES faces, else CuMesh), "cumesh" or
        "meshopt" (forced at any budget). With meshoptimizer, remove_hidden applies from
        MESHOPT_HIDDEN_MIN_FACES faces up (the report records what was used). alpha_mask: "remove transparent
        backdrops", glb_alpha_mask() on the GLB (off: the GLB is not touched after the export)."""
        if pipeline not in self.pipelines:
            raise ValueError(f"pipeline {pipeline} not loaded (available: {self.pipelines})")
        import cumesh.bvh
        timer = Timer(self.verbose)
        if self.stream:
            self._streaming.STATS.clear()
        bvh_stats = getattr(cumesh.bvh, "STATS", [])
        bvh_stats.clear()
        import tiled_decoder
        tiled_decoder.STATS.clear()
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        sampler = {"steps": steps}
        # sub-stages with their own GPU peaks: the two VAE decoders and the remesh of the export
        import cumesh.remeshing
        saved = (self.pipe.decode_shape_slat, self.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc)
        self.pipe.decode_shape_slat = timer.phase("decode_shape", saved[0])
        self.pipe.decode_tex_slat = timer.phase("decode_tex", saved[1])
        cumesh.remeshing.remesh_narrow_band_dc = timer.phase("remesh", saved[2])
        try:
            return self._generate(timer, image, output, pipeline, seed, steps, texture_size, decimation,
                                  preprocessed, max_chart_faces, normal_map, remove_hidden, bvh, texture_fill,
                                  one_sided, remesh_project, simplifier, sampler, bvh_stats, alpha_mask)
        except BaseException as e:
            # the engine owns the recovery: the process (web UI) keeps it for the next job
            recover_after_failure(self.pipe, e)
            raise
        finally:
            self.pipe.decode_shape_slat, self.pipe.decode_tex_slat, cumesh.remeshing.remesh_narrow_band_dc = saved

    def export_glb(self, hold, output, texture_size, decimation, max_chart_faces=MAX_CHART_FACES,
                   normal_map=True, remove_hidden=True, bvh=None, texture_fill="gpu", one_sided=False,
                   remesh_project=0.0, simplifier="auto", remesh=True, transform=None, alpha_mask=False):
        """Decoded mesh (MeshWithVoxel, in a one-element list so that it can be released here) -> GLB
        at `output`. Returns the options actually used (normal_map, remove_hidden, one_sided,
        texture_fill, bvh backend, simplifier).

        remesh=False (external meshes whose topology is kept, stages/): no dual-contouring remesh, CuMesh
        simplification of the given surface instead (remove_hidden, one_sided and meshoptimizer only apply
        to the remesh). transform: a 4x4 matrix applied to the GLB mesh before it is written (stages/:
        back to the frame of an external mesh). alpha_mask: glb_alpha_mask() on the written GLB (the 7th value
        returned says whether it changed anything). The defaults are the normal pipeline's export."""
        import cumesh.bvh
        import o_voxel
        mesh = hold.pop()
        # needs patches/trellis2-06 + cumesh-03; older builds keep the original unwrapping
        glb_params = inspect.signature(o_voxel.postprocess.to_glb).parameters
        chart_kwargs = {"mesh_cluster_max_faces": max_chart_faces} if "mesh_cluster_max_faces" in glb_params else {}
        # needs patches/trellis2-07; without it the GLB has no normal map
        normal_map = normal_map and "normal_map" in glb_params
        if normal_map:
            chart_kwargs["normal_map"] = True
        # needs patches/trellis2-18 and the meshoptimizer library built by setup; without them CuMesh only.
        # remove_hidden: the hidden faces are dropped before meshoptimizer, from MESHOPT_HIDDEN_MIN_FACES up
        simplifier = self.resolve_simplifier(simplifier, decimation, "simplifier" in glb_params) if remesh else "cumesh"
        if simplifier == "meshopt":
            import meshopt_simplify
            chart_kwargs["simplifier"] = meshopt_simplify.simplify
            chart_kwargs["presimplify_faces"] = max(MESHOPT_PRESIMPLIFY_FACTOR * decimation, MESHOPT_PRESIMPLIFY_MIN)
            remove_hidden = remove_hidden and decimation >= MESHOPT_HIDDEN_MIN_FACES
        remove_hidden = remove_hidden and remesh and "remove_hidden" in glb_params
        if remove_hidden:
            chart_kwargs["remove_hidden"] = True
        # needs patches/trellis2-10 + cumesh-05; without them the remesh keeps both sides
        one_sided = one_sided and remesh and "remesh_one_sided" in glb_params
        if one_sided:
            chart_kwargs["remesh_one_sided"] = True
        # needs patches/trellis2-14: the attribute volume waits in RAM until the bake, and the original
        # mesh and its BVH leave the GPU while the remeshed mesh is simplified (same output)
        park = "park_inputs" in glb_params
        if park:
            chart_kwargs["park_inputs"] = True
        # needs patches/trellis2-09; without it the original cv2.inpaint (Telea) is used
        texture_fill = texture_fill if "texture_fill" in glb_params else "telea"
        if "texture_fill" in glb_params:
            chart_kwargs["texture_fill"] = texture_fill
        # needs patches/cumesh-04: the BVH is built inside to_glb and cumesh.remeshing, so the
        # choice goes through the environment
        bvh_env = os.environ.get("TRELLIS_BVH")
        if bvh is not None:
            os.environ["TRELLIS_BVH"] = bvh
        try:
            bvh_used = cumesh.bvh.backend() if hasattr(cumesh.bvh, "backend") else "cpu"
            # to_glb copies the mesh to the GPU itself and keeps its own cleaned copy from
            # there on: the decoder output can wait in RAM (an exact copy; 0.4 GiB at 22M faces)
            inputs = [mesh.vertices.cpu(), mesh.faces.cpu()]
            mesh.vertices = mesh.faces = None
            if park:
                inputs += [mesh.attrs.cpu(), mesh.coords.cpu()]
                mesh.attrs = mesh.coords = None
            else:
                inputs += [mesh.attrs, mesh.coords]
            # popped in the call: only to_glb holds the inputs, so their RAM copies are freed as soon as it
            # has made its GPU copies (0.4 GiB at 22M faces) instead of staying for the whole export
            glb = o_voxel.postprocess.to_glb(
                coords=inputs.pop(), attr_volume=inputs.pop(), faces=inputs.pop(), vertices=inputs.pop(),
                attr_layout=self.pipe.pbr_attr_layout, grid_size=round(1 / mesh.voxel_size),
                aabb=[[-0.5] * 3, [0.5] * 3], decimation_target=decimation,
                texture_size=texture_size, remesh=remesh, remesh_band=1, remesh_project=remesh_project,
                use_tqdm=False, **chart_kwargs)
        finally:
            if bvh_env is None:
                os.environ.pop("TRELLIS_BVH", None)
            else:
                os.environ["TRELLIS_BVH"] = bvh_env
        del mesh
        if transform is not None:
            glb.apply_transform(transform)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        write_glb(glb, output)
        if normal_map:
            o_voxel.postprocess.glb_promote_tangents(str(output))
        alpha_masked = bool(alpha_mask) and glb_alpha_mask(output)
        return normal_map, remove_hidden, one_sided, texture_fill, bvh_used, simplifier, alpha_masked

    @staticmethod
    def resolve_simplifier(simplifier, decimation, supported=True):
        """"auto" / "cumesh" / "meshopt" -> the simplifier the export uses ("cumesh" or "meshopt")."""
        if simplifier not in SIMPLIFIERS:
            raise ValueError(f"simplifier must be one of {SIMPLIFIERS}, not {simplifier!r}")
        if simplifier == "cumesh" or (simplifier == "auto" and decimation > MESHOPT_MAX_FACES):
            return "cumesh"
        import meshopt_simplify
        if supported and meshopt_simplify.available():
            return "meshopt"
        why = ("this TRELLIS.2 build lacks patches/trellis2-18" if not supported else
               f"meshoptimizer library not found at {meshopt_simplify.library_path()} (re-run setup)")
        if simplifier == "meshopt":
            raise RuntimeError(f"simplifier meshopt requested, but {why}")
        print(f"WARNING: {why}: CuMesh simplifies at {decimation} faces (more gaps at low face budgets)",
              file=sys.stderr)
        return "cumesh"

    def _generate(self, timer, image, output, pipeline, seed, steps, texture_size, decimation, preprocessed,
                  max_chart_faces, normal_map, remove_hidden, bvh, texture_fill, one_sided, remesh_project,
                  simplifier, sampler, bvh_stats, alpha_mask=False):
        import tiled_decoder
        with torch.no_grad():
            if not preprocessed:
                with timer("preprocess"):
                    image = preprocess_checked(self.pipe, image)
            with timer("generate"):
                mesh = self.pipe.run(image, seed=seed, preprocess_image=False, pipeline_type=pipeline,
                                     sparse_structure_sampler_params=sampler, shape_slat_sampler_params=sampler,
                                     tex_slat_sampler_params=sampler)[0]
            del image
            with timer("export_glb"), plain_segments_where_paged():
                hold = [mesh]
                del mesh
                normal_map, remove_hidden, one_sided, texture_fill, bvh_used, simplifier, alpha_masked = self.export_glb(
                    hold, output, texture_size=texture_size, decimation=decimation, max_chart_faces=max_chart_faces,
                    normal_map=normal_map, remove_hidden=remove_hidden, bvh=bvh, texture_fill=texture_fill,
                    one_sided=one_sided, remesh_project=remesh_project, simplifier=simplifier, alpha_mask=alpha_mask)
        return {
            "output": str(output),
            "params": {"pipeline": pipeline, "seed": seed, "steps": steps, "texture_size": texture_size,
                       "decimation": decimation, "max_chart_faces": max_chart_faces, "normal_map": normal_map, "remove_hidden": remove_hidden, "one_sided": one_sided, "remesh_project": remesh_project,
                       "simplifier": simplifier, "alpha_mask": alpha_masked,
                       "bvh": bvh_used, "texture_fill": texture_fill,
                       "stream": self.stream, "profile": self.profile,
                       "rembg": self.rembg, "rembg_dtype": self.rembg_dtype},
            "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "gpu_limit_gib": self.gpu_limit_gib,
            "attention": attention_backends(),
            "stages": timer.rows, "total_seconds": round(sum(r["seconds"] for r in timer.rows), 1),
            "phases": timer.phases,
            "stream_loads": [{"model": n, "seconds": s, "gib": g}
                             for n, s, g in (self._streaming.STATS if self.stream else [])],
            "bvh_calls": [{"verts": v, "faces": f, "queries": q, "seconds": round(s, 2)}
                          for v, f, q, s in bvh_stats],
            "glb_bytes": Path(output).stat().st_size,
            # shims/tiled_decoder.py: one entry per decoder that ran tile by tile (empty: whole object)
            "decode_tiles": {"mode": tiled_decoder.mode(), "decoders": list(tiled_decoder.STATS)},
        }
