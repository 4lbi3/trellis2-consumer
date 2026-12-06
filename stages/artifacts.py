"""Jobs of the staged pipeline: every stage result saved under the job folder, so that a run can stop, be
inspected, switch model and resume from any stage (layout in docs/MODEL_REGISTRY.md).

    <job>/input.png
    <job>/background/<model>[-<n>]/rgba.png               meta.json   (+ thumbnail.png in each artifact folder)
    <job>/shape/<model>-s<seed>[-<n>]/mesh.glb  state.pt  preview.glb  meta.json
    <job>/shape/upload-<n>/mesh.glb                      meta.json
    <job>/texture/<model>-<n>/model.glb                   meta.json
    <job>/texture/<model>-<n>/post/<model>[-<n>]/model.glb  meta.json

Every run writes a new folder (-2, -3... after the first): a result is never overwritten, so the results made from
it (meta.json "parent", "background") keep pointing at what they were made from. Jobs written before every run had
its own folder (one background/<model> and one post/<model>) read the same.
"""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import time
from datetime import datetime
from pathlib import Path

from stages.registry import REGISTRY, Context, Runtime, ShapeParams, TextureParams, discover

PREVIEW_FACES = 200_000                   # the shape preview shown in the browser
# double-sided: the triangles of a raw TRELLIS.2 surface are not all oriented outwards, and viewers hide the others
PREVIEW_MATERIAL = {"name": "preview", "doubleSided": True,
                    "pbrMetallicRoughness": {"baseColorFactor": [0.35, 0.35, 0.36, 1.0], "metallicFactor": 0.0,
                                             "roughnessFactor": 0.8}}


def _free(path: Path) -> Path:
    """`path`, or path-2, path-3... when it exists."""
    if not path.exists():
        return path
    n = 2
    while path.with_name(f"{path.name}-{n}").exists():
        n += 1
    return path.with_name(f"{path.name}-{n}")


def _write_meta(folder: Path, meta: dict):
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


def read_meta(folder) -> dict:
    try:
        return json.loads((Path(folder) / "meta.json").read_text())
    except Exception:
        return {}


def meta_ref(job, meta, name):
    """The folder of the job that meta.json names under `name` ("parent", "background"), or None. Jobs saved on
    Windows before references were written with "/" hold e.g. "background\\birefnet": read on every system."""
    relative = meta.get(name)
    return Path(job) / str(relative).replace("\\", "/") if relative else None


def _ref(job, folder):
    """How meta.json stores a folder of the job: relative to it, with "/" on every system."""
    return Path(folder).relative_to(job).as_posix()


def save_mesh(mesh, path: Path):
    from engine import write_glb
    write_glb(mesh, path)


def preview(mesh, max_faces=PREVIEW_FACES):
    """A lighter copy of a large mesh for the browser viewer (CuMesh on the GPU; the mesh itself if small)."""
    import numpy as np
    import trimesh
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        import cumesh
        import torch
        m = cumesh.CuMesh()
        m.init(torch.from_numpy(np.asarray(mesh.vertices, np.float32)).cuda(),
               torch.from_numpy(np.asarray(mesh.faces, np.int32)).cuda())
        m.simplify(max_faces)
        v, f = m.read()
        out = trimesh.Trimesh(vertices=v.cpu().numpy(), faces=f.cpu().numpy(), process=False)
        del m, v, f
        torch.cuda.empty_cache()
        return out
    except Exception as e:  # the preview is a convenience
        print("preview simplification failed:", e)
        return mesh


def add_preview_material(path):
    """PREVIEW_MATERIAL on the parts of a GLB without material or vertex colors, in place (only the JSON chunk
    changes). Returns True when the file was changed."""
    path = Path(path)
    data = path.read_bytes()
    n = int.from_bytes(data[12:16], "little")
    js, rest = json.loads(data[20:20 + n]), data[20 + n:]
    bare = [p for m in js.get("meshes", []) for p in m["primitives"]
            if "material" not in p and "COLOR_0" not in p["attributes"]]
    if not bare:
        return False
    js.setdefault("materials", []).append(PREVIEW_MATERIAL)
    for p in bare:
        p["material"] = len(js["materials"]) - 1
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + len(rest))
                    + struct.pack("<II", len(jb), 0x4E4F534A) + jb + rest)
    os.replace(tmp, path)                      # never a half-written preview
    return True


def shape_preview(folder):
    """The preview of a shape artifact, for the viewer; those saved without material get it here."""
    path = Path(folder) / "preview.glb"
    try:
        add_preview_material(path)
    except Exception as e:  # the preview is a convenience
        print("preview material failed:", e)
    return str(path)


def thumbnail(folder):
    """A small picture of an artifact for the catalogues, made on the CPU when there is none newer than the result and
    kept in its folder. None when it cannot be made."""
    folder = Path(folder)
    png, tmp = folder / "thumbnail.png", folder / "thumbnail.tmp.png"
    try:
        source = next(p for p in (folder / n for n in ("rgba.png", "preview.glb", "model.glb")) if p.exists())
        if png.exists() and png.stat().st_mtime >= source.stat().st_mtime:
            return str(png)
        from PIL import Image, ImageChops
        if source.name == "rgba.png":
            image = Image.open(source).convert("RGBA")
        else:
            from preview_glb import thumbnail as render
            level = 0.12 if source.name == "preview.glb" else 0.92
            render(source, tmp, size=640, background=level)
            image = Image.open(tmp).convert("RGB")
            plain = Image.new("RGB", image.size, image.getpixel((0, 0)))
            x0, y0, x1, y1 = ImageChops.difference(image, plain).getbbox() or (0, 0, *image.size)
            margin = 16                        # the object fills the picture
            image = image.crop((max(0, x0 - margin), max(0, y0 - margin), min(image.width, x1 + margin),
                                min(image.height, y1 + margin)))
        image.thumbnail((384, 384))
        image.save(tmp)
        os.replace(tmp, png)                   # never a half-written picture
        return str(png)
    except Exception as e:  # a missing picture must not hide the result
        print(f"thumbnail failed for {folder}: {type(e).__name__}: {e}")
        return None


def texture_models(registry, key, shape):
    """The models whose weights the texturer `key` reads on the mesh `shape`, as [(stage, key), ...]: itself, and the
    model that made the shape when the texturer continues from the shape's saved state (ModelSpec.accepts_states): it
    runs that model's pipeline again. TRELLIS.2's native texturer loads the shape's own pipeline, 512, 1024 or
    1024_cascade, whichever other pipeline is complete on the disk."""
    meta = read_meta(shape) if shape else {}
    made = meta.get("model")
    if meta.get("state_format") in registry.get("texture", key).accepts_states and made in registry.specs["shape"]:
        return [("texture", key), ("shape", made)]
    return [("texture", key)]


def load_mesh(path):
    import trimesh
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path}: no triangle mesh found")
    return mesh


class Job:
    """One input image and everything made from it."""

    def __init__(self, root, registry=None, runtime=None):
        self.root = Path(root)
        self.registry = registry or discover(REGISTRY)
        self.runtime = runtime or Runtime()

    @classmethod
    def create(cls, out_root, image, registry=None, runtime=None, name=None):
        root = _free(Path(out_root) / (name or datetime.now().strftime("%Y%m%d-%H%M%S")))
        root.mkdir(parents=True)
        image.save(root / "input.png")
        return cls(root, registry, runtime)

    # ------------------------------------------------------------------ listing

    def artifacts(self, stage):
        """Artifact folders of a stage, newest first (post-processes: inside the texture folders)."""
        pattern = {"background": "background/*", "shape": "shape/*", "texture": "texture/*",
                   "post": "texture/*/post/*"}[stage]
        found = [p for p in self.root.glob(pattern) if (p / "meta.json").exists()]
        return sorted(found, key=lambda p: (p / "meta.json").stat().st_mtime, reverse=True)

    def latest(self, stage):
        a = self.artifacts(stage)
        return a[0] if a else None

    def input_image(self):
        from PIL import Image
        return Image.open(self.root / "input.png")

    @staticmethod
    def rgba(folder):
        from PIL import Image
        return Image.open(Path(folder) / "rgba.png")

    @staticmethod
    def state(folder):
        p = Path(folder) / "state.pt"
        if not p.exists():
            return None
        import torch
        return torch.load(p, weights_only=False)

    # ------------------------------------------------------------------ stages

    def _context(self, folder, progress, verbose):
        return Context(progress=progress, workdir=folder, verbose=verbose)

    def _meta(self, stage, key, params, parent, ctx, t0, info=None, extra=None):
        spec = self.registry.get(stage, key) if key != "upload" else None
        meta = {"stage": stage, "model": key, "label": spec.label if spec else "uploaded mesh",
                "params": dataclasses.asdict(params) if dataclasses.is_dataclass(params) else params,
                "parent": _ref(self.root, parent) if parent else None,
                "created": datetime.now().isoformat(timespec="seconds"),
                "seconds": round(time.perf_counter() - t0, 1), "info": info or {},
                "stages": ctx.timer.rows if ctx else []}
        if ctx is not None and ctx.timer.rows:
            meta["reserved_peak_gib"] = max(r.get("peak_reserved_gib", 0) for r in ctx.timer.rows)
            meta["device_peak_gib"] = max(r.get("device_peak_gib", 0) for r in ctx.timer.rows)
            meta["max_rss_gib"] = max(r.get("max_rss_gib", 0) for r in ctx.timer.rows)
        meta.update(extra or {})
        return meta

    def run_background(self, key, image=None, progress=None, verbose=False):
        image = image if image is not None else self.input_image()
        folder = _free(self.root / "background" / key)
        folder.mkdir(parents=True)
        ctx, t0 = self._context(folder, progress, verbose), time.perf_counter()
        model = self._model("background", key)
        rgba = model.remove(image, ctx)
        rgba.save(folder / "rgba.png")
        _write_meta(folder, self._meta("background", key, {}, None, ctx, t0))
        return folder

    def run_shape(self, key, params: ShapeParams, background=None, progress=None, verbose=False):
        background = Path(background or self.latest("background") or self._missing("background"))
        folder = _free(self.root / "shape" / f"{key}-s{params.seed}")
        folder.mkdir(parents=True)
        ctx, t0 = self._context(folder, progress, verbose), time.perf_counter()
        model = self._model("shape", key)
        warnings = []
        preferred = self.registry.get("shape", key).preferred_background
        used = read_meta(background).get("model")
        if preferred and used and used != preferred:
            label = self.registry.specs["background"][preferred].label if preferred in self.registry.specs["background"] \
                else preferred
            warnings.append(f"cut-out made with {used!r}; this model was measured with {label!r} ({preferred})")
            print("warning:", warnings[-1])
        result = model.generate(self.rgba(background), params, ctx)
        with ctx.stage("save"):
            save_mesh(result.mesh, folder / "mesh.glb")
            save_mesh(preview(result.mesh), folder / "preview.glb")
            shape_preview(folder)
            if result.state is not None:
                import torch
                torch.save(result.state, folder / "state.pt")
        extra = {"faces": int(len(result.mesh.faces)),
                 "state_format": result.state.get("format") if result.state else None}
        if warnings:
            extra["warnings"] = warnings
        _write_meta(folder, self._meta("shape", key, params, background, ctx, t0, result.info, extra))
        return folder

    def add_mesh(self, path):
        """An uploaded mesh as a shape artifact (no state)."""
        mesh = load_mesh(path)
        folder = _free(self.root / "shape" / "upload")
        folder.mkdir(parents=True)
        save_mesh(mesh, folder / "mesh.glb")
        save_mesh(preview(mesh), folder / "preview.glb")
        shape_preview(folder)
        _write_meta(folder, self._meta("shape", "upload", {"source": Path(path).name}, None, None,
                                       time.perf_counter(), extra={"faces": int(len(mesh.faces)),
                                                                   "state_format": None}))
        return folder

    def run_texture(self, key, params: TextureParams, shape=None, background=None, progress=None, verbose=False):
        shape = Path(shape or self.latest("shape") or self._missing("shape"))
        smeta = read_meta(shape)
        if background is None:
            background = meta_ref(self.root, smeta, "parent") or self.latest("background")
        background = Path(background or self._missing("background"))
        spec = self.registry.get("texture", key)
        state = self.state(shape) if spec.accepts_states else None
        if state is not None and state.get("format") not in spec.accepts_states:
            state = None
        if state is None and not spec.accepts_external_mesh:
            raise ValueError(f"{spec.label} needs a shape made by a generator with state "
                             f"{', '.join(spec.accepts_states)}; this shape has none")
        for stage, made in texture_models(self.registry, key, shape)[1:] if state is not None else []:
            ok, why = self.registry.get(stage, made).check()      # before anything is loaded
            if not ok:
                raise RuntimeError(f"{spec.label} continues a shape of {self.registry.get(stage, made).label}: {why}")
        if params.alpha_mask is None:
            params = dataclasses.replace(params, alpha_mask=self.export_default(shape, "alpha_mask", False))
        folder = _free(self.root / "texture" / key)
        folder.mkdir(parents=True)
        ctx, t0 = self._context(folder, progress, verbose), time.perf_counter()
        model = self._model("texture", key)
        mesh = None if state is not None and not spec.accepts_external_mesh else load_mesh(shape / "mesh.glb")
        result = model.texture(mesh, self.rgba(background), params, folder / "model.glb", ctx, state=state)
        del mesh, state
        _write_meta(folder, self._meta("texture", key, params, shape, ctx, t0, result.info,
                                       {"background": _ref(self.root, background),
                                        "glb_bytes": (folder / "model.glb").stat().st_size}))
        return folder

    def run_post(self, key, texture=None, background=None, progress=None, verbose=False, **options):
        texture = Path(texture or self.latest("texture") or self._missing("texture"))
        tmeta = read_meta(texture)
        background = Path(background or meta_ref(self.root, tmeta, "background") or self._missing("background"))
        folder = _free(texture / "post" / key)
        folder.mkdir(parents=True)
        ctx, t0 = self._context(folder, progress, verbose), time.perf_counter()
        ctx.input_image = self.input_image()       # the photo at full resolution (the cut-out may be smaller)
        model = self._model("post", key)
        report = model.apply(texture / "model.glb", self.rgba(background), folder / "model.glb", ctx, **options)
        _write_meta(folder, self._meta("post", key, options, texture, ctx, t0, report,
                                       {"background": _ref(self.root, background)}))
        return folder

    def export_default(self, shape, name, fallback):
        """The export default `name` declared by the model that made `shape` (ModelSpec.export_defaults)."""
        key = read_meta(shape).get("model")
        specs = self.registry.specs["shape"]
        return specs[key].export_defaults.get(name, fallback) if key in specs else fallback

    def _model(self, stage, key):
        spec = self.registry.get(stage, key)
        ok, why = spec.check()
        if not ok:
            raise RuntimeError(f"{spec.label}: {why}")
        self.registry.unload_others(keep={(stage, key)} | {k for k in self.registry._instances if k[0] != stage})
        return self.registry.instance(stage, key, self.runtime)

    def _missing(self, stage):
        raise FileNotFoundError(f"{self.root}: no {stage} result yet (run that stage first)")
