# Model registry of the staged pipeline

The staged mode splits image → 3D into three stages. Each stage has interchangeable models, and each stage saves
its result so that a run can stop, be inspected, switch model and resume from any stage.

| Stage | Interface | In | Out | Built-in models |
|---|---|---|---|---|
| 1 `background` | `BackgroundRemover.remove(image, ctx)` | PIL image | PIL RGBA cut-out, not cropped | `birefnet` (default) |
| 2 `shape` | `ShapeGenerator.generate(rgba, params, ctx)` | RGBA | `ShapeResult(mesh, state, info)` | `trellis2_512` (default), `trellis2_1024`, `trellis2_1024_cascade`, `triposg`, `pixal3d` (optional weights) |
| 3 `texture` | `Texturer.texture(mesh, rgba, params, output, ctx, state=None)` | mesh + RGBA (+ state) | GLB file | `trellis2` (native, needs TRELLIS.2 state), `trellis2_mesh` (any mesh), `pixal3d` (native, needs Pixal3D state) |
| + `post` | `GlbPostProcess.apply(glb, rgba, output, ctx, **options)` | GLB + RGBA | GLB file | `reproject` (photo reprojection + face landmarks, opt-in) |

The code is `stages/registry.py` (protocols, dataclasses, registry, discovery). This page is its contract.
TripoSG (`stages/triposg/`) and Pixal3D are added as stage-2 modules against it.

## Adding a model

1. Create `stages/<name>.py` (or a package `stages/<name>/`). It must import cheaply and never fail because the
   model's dependencies or weights are missing: import torch, diffusers, the model code etc. inside the factory.
2. Define `register(registry)` that calls `registry.add(ModelSpec(...))` once per selectable model:

```python
from stages.registry import ModelSpec, Option, Requirements, ShapeResult

REPO, REV = "some-org/some-model", "0123abcd..."      # pinned revision, always

class MyGenerator:
    def __init__(self, runtime):
        self.runtime, self.model = runtime, None
    def generate(self, rgba, params, ctx):
        with ctx.stage("my_model"):                   # wall time, GPU and RSS peaks in the report
            ...                                        # load on first use, stream weights, run
        return ShapeResult(mesh=mesh, state=None, info={"seed": params.seed})
    def unload(self):
        self.model = None                              # free GPU and RAM; next call reloads

def register(registry):
    registry.add(ModelSpec(
        stage="shape", key="mymodel", label="My model — what it is good at",
        factory=MyGenerator,
        requirements=Requirements(vram_gib=4.6, ram_gib=4.2, backends=frozenset({"cuda", "rocm"}),
                                  license="code MIT, weights MIT", weights=((REPO, REV),),
                                  measured_on="RTX 3060 Laptop 6 GB, Radeon 780M"),
        options=(Option("guidance", 7.0, "Guidance scale", minimum=1, maximum=15),),
        needs=lambda extra=None: ("mymodel",),        # keys of model_weights.ITEMS; `available` is for packages only
    ))
```

3. `ModelSpec.status()` is "ready", "download" (can run here, weights missing: `missing` has the items and their sizes) or
   "unavailable" (backend, platform, packages). It reads the disk at every call. `registry.list(stage)` returns the ready
   models, `registry.list(stage, only_available=False)` all of them; `model_weights.plan(specs)` sums what a run needs.
4. `python -m stages.registry` lists every model, whether it is available here and why not, and modules that
   failed to import. `python -m stages.cli` runs one stage from the command line (see "Command line").

## Data between stages

- **RGBA (stage 1 → 2, 3)**: PIL `RGBA`, the whole frame (not cropped). Each generator crops and normalizes it
  its own way. The default remover returns TRELLIS.2's own output: longest side ≤ 1024, BiRefNet alpha. An input
  that already has a non-trivial alpha keeps it.
- **Mesh (stage 2 → 3)**: `trimesh.Trimesh`, triangles, in the interchange frame `FRAME`:
  glTF convention, **+Y up, the subject faces +Z** (towards the camera of the input image), centered on its
  bounding box, longest side 1 (inside [−0.5, 0.5]³). Full resolution: no decimation for the texturer's sake
  (the texturer owns the face budget). Vertex colors and UVs are optional and may be ignored.
- **State (stage 2 → 3, optional)**: a dict with `state["format"]` equal to the generator's `state_format`.
  Only CPU tensors, numpy arrays and plain values: the framework saves it with `torch.save` and reloads it. A
  texturer lists the formats it understands in `accepts_states`; any other texturer gets `state=None`.
  Built-in format `trellis2.shape_slat/v1` (TRELLIS.2 generators → native TRELLIS.2 texturer):
  `pipeline`, `resolution`, `coords` (int32 N×4), `feats` (N×C), `seed`, `steps`, `rng_state` (CPU generator
  state after the shape sampling). With it the native texturer reproduces the normal mode's GLB.
- **GLB (stage 3 → post)**: binary glTF, PBR metallic-roughness. Texturers write the GLB in the frame of the mesh
  they were given; an uploaded mesh keeps its own scale and position.
- **Params**: `ShapeParams(seed, steps, extra)` and `TextureParams(seed, steps, texture_size, faces, simplifier,
  normal_map, remove_hidden, alpha_mask, extra)`. `extra` holds the model's own `Option`s by name; the UI renders
  them from the spec. Unknown names are an error (`options_with_defaults`).
- **Recommended values**: `ModelSpec.recommended`, what the web UI sets when the model is chosen: `{"steps": 50}` for a
  generator, `TextureParams` fields for a texturer. Only values that were measured or already are the model's defaults. The
  CLI, the API and `Job` do not read it.
- **Export defaults of a shape model**: `ModelSpec.export_defaults`, e.g. `{"alpha_mask": True}` for a generator
  whose textures carry transparent backdrops. `TextureParams.alpha_mask=None` takes the default of the model that made
  the shape (off for every other model and for uploaded meshes); the UI's checkbox follows it.

## Rules every model follows

- **Memory.** It must run on a 6 GB GPU and a 16 GB machine at its defaults, on CUDA **and** ROCm (Radeon 780M):
  - **GPU: peak reserved by PyTorch's caching allocator ≤ 5.0 GiB** (`torch.cuda.max_memory_reserved()`, the
    `peak_reserved_gib` of `engine.Timer`). That is the cap the engine sets on the 6 GB laptop (VRAM − 1 GiB, left for
    the CUDA context and the driver), and what an allocation fails against. CuMesh and cubvh allocate from the same pool
    (patches/cumesh-09, cubvh-02); anything a model allocates outside PyTorch counts on top and must be declared.
  - The device peak (`cudaMemGetInfo`, `device_peak_gib`) is recorded as well, but it is not the criterion: it adds the
    CUDA context (0.3–0.5 GiB) and, on Windows and WSL2, every other process on the GPU (the desktop), so the same run
    reads 0.5–1 GiB higher there than on a headless Linux machine.
  - **RAM: process RSS ≤ 8 GiB**.
  The RSS limit is per process (the whole app, with weight streaming on), the reference being TRELLIS.2
  1024_cascade at 6.2 GiB. No model ships
  before that is measured on both, not even as "experimental". Declare the measured peaks in `Requirements`.
  Tools in the fork:
  - weight streaming: `shims/streaming_models.StreamedModule(module, "x.safetensors", name)`: weights stay on the
    `meta` device at rest, `.to("cuda")` reads them straight from the file, `.cpu()` drops them;
  - `engine.release_memory()` (gc + empty_cache + malloc_trim) after each sub-step;
  - `engine.Timer` / `ctx.stage(name)` to record peaks; `engine.DevicePeak` for the device peak;
  - TRELLIS.2-based models: `runtime.engine()` gives the shared engine (streaming, lean and tiled decoders,
    memory pool) instead of loading a second pipeline.
- **One model on the GPU at a time.** A call leaves no weights on the GPU when it returns. RAM caches are allowed
  within the declared `ram_gib`; `unload()` drops them (the framework calls it when another model needs room).
- **Offline at run time.** Weights come from the local Hugging Face cache at a **pinned revision**, listed in
  `Requirements.weights`, and declared as a `model_weights.Item` (files, real sizes, SHA-256, license, gated) so that
  `fetch()` can download them. No network access in `generate()`.
- **Deterministic.** Same input, params and seed → same output on the same machine. Record the seed in `info`.
- **Backends and platforms** declared in `Requirements` (`cuda`, `rocm`; `linux`, `wsl`, `windows`). The UI lists
  a model as ready only where `ModelSpec.check()` passes (backend, platform, `available()`, weights of `needs`).
- **Licenses.** Code and weights MIT, Apache-2.0 or BSD for anything in the default path. Anything else needs an
  explicit decision before it is added. Record the model in `LICENSES_INVENTORY.md`. Excluded: RMBG (any
  version), Hunyuan-licensed code or weights.
- **Nothing private in the repository**: no local paths, host names or catalog images.

## Saved artifacts (resume from any stage)

The framework (`stages/artifacts.py`) saves every stage result under the job folder; the models do not write
there themselves, except the GLB a texturer writes to `output` and files in `ctx.workdir`.

```
<job>/input.png
<job>/background/<model>[-<n>]/rgba.png        meta.json
<job>/shape/<model>-s<seed>[-<n>]/mesh.glb     state.pt (if any)   preview.glb   meta.json
<job>/texture/<model>[-<n>]/model.glb          meta.json
<job>/texture/<model>[-<n>]/post/<post>[-<n>]/model.glb   meta.json
```

Every run writes a new folder (`-2`, `-3`... from the second on), so a result is never overwritten and the results
made from it keep pointing at it. Jobs saved before this rule (one `background/<model>` and one `post/<post>` folder,
rewritten by each run) open as they are.

`meta.json` records the model key, params, the parent artifact, per-step timings and memory peaks. A shape
artifact can also come from an uploaded mesh (`shape/upload-<n>/mesh.glb`, no state).

## Command line

```
python -m stages.registry                                      # list models
python -m stages.cli background birefnet IMAGE JOB
python -m stages.cli shape trellis2_512 JOB [--seed 42]        # uses JOB's latest background artifact
python -m stages.cli texture trellis2_mesh JOB [--mesh FILE] [--faces 200000] [--texture-size 2048]
python -m stages.cli post reproject JOB
```
