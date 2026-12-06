# TRELLIS.2 on consumer GPUs — AMD with ROCm (including integrated GPUs) and NVIDIA with CUDA — with permissively licensed components

Patches, shims and scripts to run [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (image → 3D
GLB with PBR textures) on AMD GPUs through ROCm installed from pip, with no sudo needed for the
Python environment, and on NVIDIA GPUs with CUDA, on Linux, WSL2 or native Windows. Verified on a
**Radeon 780M integrated GPU (gfx1103)** with 32 GB of shared RAM and on an **RTX 3060 Laptop GPU with
6 GB of VRAM** (WSL2 and native Windows 11).

> Community project, not affiliated with or endorsed by Microsoft or AMD. TRELLIS.2 is a Microsoft
> project; ROCm and Radeon are trademarks of Advanced Micro Devices, Inc.

Main result: with weight streaming a full generation uses **~4–5 GiB of process RAM** (plus ~3 GiB of
GPU memory), with no loss of quality compared with the original pipeline. All three pipelines,
including `1024`, run on a 6 GB laptop GPU: the ten hardest `1024` objects of the regression suite all
complete on the RTX 3060 Laptop (WSL2 and Windows), with a GPU peak of 2.7–3.3 GiB and 4.8 GiB for the
largest; before, five of them did not fit in 6 GB ([1024 on 6 GB](#1024-on-6-gb)).

| Pipeline (texture 2048, 500k faces, simple object) | Radeon 780M | RTX 3060 Laptop, WSL2 | RTX 3060 Laptop, Windows | Process RAM | GPU peak (allocated) |
|---|---|---|---|---|---|
| `512` | 3:17 | 1:36 | 1:56 | 4.0–4.5 GiB | 2.6 GiB |
| `1024` (direct, no 512 models) | 10:58 | 4:01 | 4:13 | 5.1–5.4 GiB | 2.9 GiB |
| `1024_cascade` | 11:10 | 4:07 | 4:33 | 4.6–5.0 GiB | 2.9 GiB |

The 780M `1024` times were measured before the UV unwrapping fix (below), which took the `512` run
from 3:47 to 3:17. The WSL2 and Windows runs alternated on the same machine: sampling takes the same time, the export
(CPU-bound) is 30–50% slower on Windows. Time depends heavily on the object: a complex object took 8:49
at 512 on the 780M, and a large one (a pair of tall boots) 41 minutes at 1024 with a GPU peak of
6.7 GiB. On the laptop the sampling time varies by up to 2× between runs because of thermal throttling
(GPU at 88–93 °C) and other programs using the GPU. Without streaming the same 512 generation used 17.4 GB of RAM and 40 s of loading (now 6 s).
The times above were measured before the export moved to the GPU ([below](#export-on-the-gpu)), which
saves 15–50 s per generation on the RTX 3060 and 4–16 s on the 780M, and brings the Windows export
close to WSL2 (30–42 s against 28–43 s).

## Requirements

AMD (`BACKEND=rocm`):

- Linux with an AMD GPU supported by the ROCm 10.2 pip wheels (verified: gfx1103; the HIP build
  patches have been used by others on gfx1100–1102 and gfx1201).
- Access to `/dev/kfd` and `/dev/dri` (user in the `render` group), `git`, `gcc`/`g++`, [`uv`](https://docs.astral.sh/uv/).
- **Radeon 780M / 760M (Phoenix, Hawk Point)**: without a firmware fix the GPU resets under load
  (`MES failed to respond to msg=REMOVE_QUEUE`). See [firmware-gc11.0.1/](firmware-gc11.0.1/README.md):
  upstream GC 11.0.1 firmware + kernel parameter `amdgpu.cwsr_enable=0` (needs sudo and a reboot;
  rollback included).

NVIDIA on Linux or WSL2 (`setup.sh`, `BACKEND=cuda`):

- NVIDIA driver, a CUDA 12.x toolkit with `nvcc` (12.4 matches the pinned PyTorch 2.6.0+cu124; set
  `CUDA_HOME` if it is not `/usr/local/cuda`), `git`, `gcc`/`g++`, `uv`.
- Verified: RTX 3060 Laptop GPU (6 GB, sm_86) under WSL2 with Ubuntu 24.04 and CUDA 12.4.
- flash-attn, the attention of the original TRELLIS.2, needs an RTX 30 or newer (compute capability
  8.0+); older GPUs run with PyTorch SDPA ([Attention backend](#attention-backend)).

NVIDIA on native Windows (`setup.ps1`):

- NVIDIA driver; CUDA Toolkit 12.4 (the components `nvcc`, `cudart`, `thrust` and the
  cuBLAS/cuSPARSE/cuSOLVER/cuRAND/cuFFT development headers are enough, ~1 GB); Visual Studio Build
  Tools **2019 or 2022** with "Desktop development with C++" (CUDA 12.4 rejects newer MSVC versions);
  `git`; `uv`.
- Verified: the same RTX 3060 Laptop GPU on Windows 11 with Build Tools 2019 (MSVC 14.29).

Both:

- Disk: ~6–11 GB for the environment, 11.5–14 GB for the models (only those of the chosen pipeline).
- A Hugging Face account that accepted the DINOv3 license (`hf auth login`).

## Install

```bash
GPU_ARCH=gfx1103 ./setup.sh          # AMD: venv, ROCm PyTorch, pinned sources + patches, HIP builds
./setup.sh                           # NVIDIA (detected through nvidia-smi): CUDA PyTorch, CUDA builds
source env.sh
python download_models.py --pipelines 512      # add 1024 and/or 1024_cascade if needed
```

The backend is detected (NVIDIA if `nvidia-smi` works, otherwise ROCm) or forced with
`BACKEND=rocm|cuda`; it is recorded in the venv and `env.sh` picks it up. `setup.sh` takes
~4 minutes on the 780M, ~10–20 minutes on a 4-core laptop (use `MAX_JOBS=4` with little RAM), and
ends with a check: extensions import, `cubvh` is absent, no copyleft module is loaded. After updating
this repository, run it again: it resets the sources in `third_party/` to their pinned commits and
applies every patch from scratch (edits made by hand there are discarded).

On NVIDIA, `setup.sh` also installs flash-attn 2.7.3, the version and attention backend of the original
TRELLIS.2, from the official prebuilt wheel for PyTorch 2.6 / CUDA 12 / Python 3.12 (SHA-256 checked,
~190 MB, no compilation). `FLASH_ATTN=build ./setup.sh` compiles it instead (hours; for other Python
versions), `FLASH_ATTN=0` skips it. If it cannot be installed the setup continues and generation uses
PyTorch SDPA ([Attention backend](#attention-backend)).

On native Windows, from PowerShell in a short path (for example `C:\trellis2`; the builds create long
file names):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # venv, CUDA PyTorch, triton-windows, MSVC builds (~10 min)
. .\env.ps1
python download_models.py --pipelines 512
python generate.py IMAGE.png OUT.glb
```

flash-attn has no official Windows wheel, so on native Windows generation uses PyTorch SDPA by default;
`setup.ps1 -FlashAttnWheel <file or URL>` installs a flash-attn 2.7.3 wheel for PyTorch 2.6 / CUDA 12 /
Python 3.12 that you have built or trust, and `env.ps1` then selects it automatically. This option is
untested on Windows so far; the verified Windows configuration is the default, SDPA.

`env.local.ps1` plays the role of `env.local.sh`. The repository keeps LF line endings on every
platform (`.gitattributes`), whatever `core.autocrlf` says; before that file existed, a clone with
the Git for Windows default (`autocrlf=true`) got CRLF patches and `setup.ps1` stopped at the first
one. `setup.ps1` now applies an LF copy of each patch, so such an older clone also works after `git pull`.

**WSL2**: keep the repository and the models inside the Linux filesystem (e.g. `~/trellis2-consumer`), not
under `/mnt/c`: weight streaming reads the checkpoints at every generation, and Windows drives are
much slower from WSL. The virtual disk of WSL grows with use; `wsl --manage <distro> --set-sparse true`
lets Windows reclaim the space freed inside it.

Site-specific settings (for example `export HF_HOME=/data/huggingface` to keep the models on another
disk) go in an optional `env.local.sh` next to `env.sh`; it is sourced automatically and not versioned.

## Usage

```bash
source env.sh
python generate.py IMAGE.png OUT.glb --pipeline 512 --texture-size 2048 --decimation 500000
python preview_glb.py OUT.glb OUT_preview.png      # 4 views, no OpenGL needed
```

| Option | Values | Notes |
|---|---|---|
| `--pipeline` | `512` (default), `1024`, `1024_cascade` | loads only the models the pipeline needs |
| `--stream` / `--no-stream` | default on | weights read from disk straight into GPU memory only while needed |
| `--profile` | `low-vram` (default), `all-gpu` | `all-gpu` (with `--no-stream`) runs out of memory at 512 with 13 GiB of GTT |
| `--rembg` | `birefnet` (default, MIT), `rmbg2` | RMBG-2.0 is CC BY-NC (non-commercial use only) |
| `--rembg-dtype` | `fp16` (default), `fp32` | |
| `--max-chart-faces` | 10000 (default), 0 = never | UV unwrapping: split larger clusters before xatlas (below) |
| `--decimation` | target face count (default 200000) | only affects the export (~20 s), not the generation |
| `--normal-map` / `--no-normal-map` | default on | bake the full-resolution surface into a normal map (below) |
| `--remove-hidden` / `--no-remove-hidden` | default on | drop the inner surface built by remeshing, never seen from outside (below) |
| `--alpha-mask` / `--no-alpha-mask` | default off | remove transparent backdrops: glTF alpha mask, cutoff 0.1 (below) |
| `--simplifier` | `auto` (default), `cumesh`, `meshopt` | final simplification: `auto` = meshoptimizer at or below 50k faces, CuMesh above (below) |
| `--one-sided-remesh` / `--no-one-sided-remesh` | default off | remesh only the outer side of the band: no inner surface inside thick parts (below) |
| `--remesh-project F` | 0 (default) to 1 | move the remeshed surface back from its one-voxel offset onto the extracted surface (below) |
| `--bvh` | `gpu` (default), `cpu` | export closest-point queries: MIT cubvh on the GPU, or libigl on the CPU (previous behavior; also `TRELLIS_BVH=cpu`) (below) |
| `--texture-fill` | `gpu` (default), `telea` | fill of the texels outside the UV charts; `telea` = OpenCV inpainting (previous behavior) (below) |
| `--decode-tiles` | `auto` (default), `off`, `force` | decode the last VAE levels region by region on large objects: same output, lower GPU peak; `off` = whole object (previous behavior) (below) |
| `--decode-tile-voxels N` | default: from the usable GPU memory (250k–2M) | last-level voxels per decoder tile (estimated) |
| `--attn` | `auto` (default), `flash_attn`, `sdpa` | attention backend, dense and sparse; `auto` = flash-attn on NVIDIA when installed (as the original), SDPA otherwise; also `ATTN_BACKEND` (below) |
| `--seed`, `--steps` | 42, 12 | |

Each run writes a JSON report with per-stage time and memory peaks, streaming loads and BVH queries.
`bench_runs.sh` (AMD) also logs system memory and GPU clock, power and temperature.

## Web UI

```bash
source env.sh
python app.py                                   # http://127.0.0.1:7860
python app.py --host 0.0.0.0 --auth user:pass   # from other devices on the local network
```

- **Generate**: upload an image, pick pipeline, seed, texture size, target faces (from 5k), normal map
  and hidden-surface removal (and, under Advanced, export on the GPU or the CPU); the UI shows the
  image after background removal, progress, the resulting GLB in an interactive 3D viewer, a download
  button and per-stage time and memory. Advanced also holds the final simplification (auto, CuMesh or
  meshoptimizer).
  Choosing a pipeline sets its recommended values (`ModelSpec.recommended`; the seed and the image are never touched). Your
  changes stay until you choose another one or press "Set the recommended values again"; the Staged tab does the same.
- **Staged**: the same job in three phases, each in its own tab with its own model and its result saved: background
  removal → shape → texture and export (plus an opt-in photo reprojection). Every tab reads from left to right: the
  input and the settings, then the output and the pictures of all the job's results. Stop after any phase, look at the
  result, change model or settings and continue from there; use your own mesh to texture it. See
  [Staged mode](#staged-mode).
- **Models**: every model is in the menus, with its download size when its weights are missing and greyed out, with the
  reason, when it cannot run on this machine. A run that needs missing weights opens a window first: download, disk,
  license, free space; then it downloads them (stop and resume) and starts. The app also starts with no weights at all.
- **History**: every result on disk, newest first: textured models (also the GLBs outside a job, under `outputs/` or the
  `--gallery` folders), shapes and cut-outs. Select one to look at it, download it and see what it was made from and with.
  "Open in the Staged tab" opens a result of a staged job in its phase, with the results before it and its settings. A TRELLIS.2 result of
  Generate opens with its settings too: it kept no shape, so "Generate shape" makes it again from the photo, and then only
  the texture, for example, can be changed.

The engine is loaded once with all downloaded pipeline types: with streaming, idle models take no RAM
(about 1 GiB for the whole idle app). The 3D viewer renders in the browser of whoever is looking, so
the server does no preview rendering; gallery thumbnails are rendered on the CPU. One generation runs
at a time; further requests wait in a queue. Jobs are saved in `outputs/app/<timestamp>/`
(input, background-removed image, GLB, report, thumbnail). Gradio usage statistics are disabled.
The API (the "Use via API" link) follows the page: `/open_job` is gone with the list of jobs (History replaces it), and
`/start_shape` and `/start_texture` work on the cut-out and the mesh that the session uses, which are no longer parameters
(`tests/stages/ui_smoke.py` is an example).
Without `--auth`, anyone who can reach the port can generate: bind to `0.0.0.0` only on trusted networks.

## Staged mode

The normal mode turns an image into a GLB in one go. The staged mode (the **Staged** tab of the web UI, or
`python -m stages.cli`) splits the same work into stages, each with a choice of models:

| Stage | Models | Saved result |
|---|---|---|
| 1. Background removal | BiRefNet (MIT, the normal mode's) | `background/<model>[-<n>]/rgba.png` |
| 2. Shape | TRELLIS.2 `512`, `1024`, `1024_cascade`; TripoSG (optional, characters and faces); Pixal3D (optional, faces and portraits); or an uploaded mesh (`.glb`, `.obj`, `.ply`) | `shape/<model>-s<seed>/mesh.glb` (+ `state.pt`, `preview.glb`) |
| 3. Texture and export | TRELLIS.2 native (for TRELLIS.2 shapes); TRELLIS.2 on any mesh; Pixal3D native (for Pixal3D shapes) | `texture/<model>/model.glb` |
| + Photo reprojection (opt-in, off by default) | front view of the photo blended into the texture, optional face landmarks | `texture/<model>/post/reproject[-<n>]/model.glb` |

Every stage writes its result and a `meta.json` (model, parameters, parent result, time, GPU and RAM peaks) into
the job folder (`outputs/staged/<timestamp>/`). A later stage takes any earlier result, so you can generate three
shapes with different seeds and texture the one you like, or texture the same shape at two face budgets. The face
budget, the simplifier (meshoptimizer at or below 50k faces), the normal map, the hidden-surface removal and the
texture size are the normal mode's export options, now in stage 3.

In the Staged tab the newest result of a phase is the input of the next one. A click on another picture shows that
result; "Continue to Shape" and "Use for Texture" make it the input of the next phase. An external mesh is loaded in the
texture phase ("Use an external mesh").

The texture phase lists only the models that work on the mesh in use. TRELLIS.2 is one entry with two ways, and a line says
which one runs: it continues from the saved state of a TRELLIS.2 shape (registry key `trellis2`), or it encodes any other
mesh (`trellis2_mesh`; under Advanced also for a TRELLIS.2 shape).

There is no job to create by hand: the first run on an image (background removal, or an external mesh) creates it. "New job" appears only with a job open and empties the page; a run in progress goes on and its result is
saved in its own job. Changing the input image closes the open job, which stays in the list.

**Same result as the normal mode.** TRELLIS.2 shape + native texture gives the normal mode's GLB byte for byte for
the same image, pipeline, seed and export options: stage 2 keeps the shape latent, the texture conditioning and the
random generator's state, stage 3 continues from there with the same calls (`tests/stages/native_equivalence.py`;
verified at `512` and `1024_cascade` on the RTX 3060, the same GPU peak as the normal mode). A different seed in
stage 3 samples another texture on the same shape.

**TRELLIS.2's texture on any mesh.** The mesh (from another image-to-3D model, or modelled by hand) is voxelized and
encoded with TRELLIS.2's shape encoder, TRELLIS.2 samples a texture latent on it from the image, and the export bakes
it onto the mesh. Upstream TRELLIS.2 has a pipeline for this (`Trellis2TexturingPipeline`); here it runs on this
fork's engine instead:
- weight streaming and the memory pool, as in the normal mode;
- a lean shape encoder (`shims/lean_encoder.py`): the same latent bit for bit (checked on 6 meshes,
  `tests/stages/encoder_check.py`), 37–46% lower peak (face close-up 6.1 → 3.3 GiB): the original keeps the
  neighbour maps of every resolution level until the end, builds a zero-padded copy of its input for the skip
  connection and keeps its input next to the normalized copy;
- the texture decoder gets its subdivision from the mesh's own voxels, so it decodes tile by tile like the normal
  mode's (shims/tiled_decoder.py);
- this fork's export (face budget, meshoptimizer, normal map, hidden faces): on a remesh of the given surface by
  default, or on the surface itself (option *Remesh before simplifying* off). The GLB comes back in the mesh's own
  position and scale.

6 meshes made by other image-to-3D systems (Step1X-3D, TripoSG: two objects of the regression suite, two product
photos, two character portraits including a face close-up), 200k faces, texture 2048, latent resolution 1024, on an
RTX 3060 with the PyTorch allocator capped at 5.0 GiB (the 6 GB laptop's budget):

| Mesh | Voxels | Upstream pipeline: GPU reserved peak | This fork: GPU reserved peak | Time upstream → here |
|---|---|---|---|---|
| shoe | 2.2M | 3.8 GiB | 3.0 GiB | 52 → 50 s |
| product photo 1 | 3.8M | 5.9 GiB | 3.3 GiB | 104 → 73 s |
| portrait (braids) | 4.4M | 7.0 GiB | 3.5 GiB | 108 → 91 s |
| product photo 2 | 6.0M | 9.4 GiB | 3.8 GiB | 161 → 126 s |
| bonsai | 6.7M | 9.7 GiB | 3.9 GiB | 140 → 141 s |
| face close-up | 7.6M | 7.3 GiB | 4.1 GiB | 131 → 121 s |

Reserved peak: PyTorch's caching allocator (the budget the 6 GB cap enforces); the device peak adds the CUDA
context, 0.15–0.3 GiB more here. On the 6 GB laptop under native Windows (earlier encoder build) the face
close-up stayed within the cap, with the reprojection, in 247 s.
Upstream's times come from other RTX 3060 machines (the same meshes and settings), so they compare only roughly.
Process RAM 4.4–5.3 GiB. The textures look the same as upstream's from four sides. The peak grows with the number of
voxels the mesh covers at resolution 1024 (the encoder's first level); a mesh much denser than the face close-up
may not fit 6 GB (use latent resolution 512).

It needs TRELLIS.2's shape encoder: `python download_models.py --pipelines 1024_cascade --with-shape-encoder`
(0.7 GB; latent resolution 1024 uses the 1024 or 1024_cascade texture model, 512 the 512 one).

**TripoSG shapes (optional).** For characters and faces, where TRELLIS.2's shape is weak (close-up portraits come out
as cubes or flat cards), stage 2 offers TripoSG: its published weights (MIT) run by our own clean-room implementation
(`stages/triposg/`, no FlashVDM), the same meshes as the official code bit for bit on the RTX 3060 where both were
run. Shape only: texture it with TRELLIS.2 on any mesh. Allocator reserved peak on one face close-up: 3.1 GiB (RTX
3060 12 GB, Linux), 3.7 GiB (6 GB laptop, Windows), 4.8 GiB (Radeon 780M); about 2 min per image on an RTX 3060 and
9–13 min on the Radeon 780M. The whole staged process peaked at 4.0–6.0 GiB of RAM on that one image. Its weights are
an extra download, 7.95 GB on top of the base models: `python download_models.py --with-triposg` also downloads those
first if they are missing (DINOv3 access required). An environment set up before scikit-image was added to
`requirements-lock.txt` needs setup.sh (setup.ps1) again. Details: `stages/triposg/README.md`.

**Pixal3D shapes and textures (optional).** A TRELLIS.2-family model that follows the photo closely on the visible
side (faces, close-ups): a stage 2 model with its own native texture in stage 3 (`models/pixal3d/`). Its weights (MIT)
are an extra download of 23.3 GB, of which 12.4 GB stay after conversion (16.7 GB on disk at the peak, measured):
`python download_models.py --pixal3d` also downloads the base models first if they are missing (DINOv3 access
required). `setup.sh` and `setup.ps1` install its two packages (MoGe-2 and utils3d-moge); an environment set up
without them needs setup.sh (setup.ps1) again. It is offered on Linux and native Windows, not under WSL2 (not measured
there). The pinned Pixal3D `pipeline.json` names RMBG-2.0 in its rembg field, which our code never reads: background
removal for Pixal3D is always BiRefNet.

**Photo reprojection (opt-in).** The input photo is projected onto the texels its camera sees and blended into the
base color (screened Poisson on the texture atlas; metallic, roughness, normal map and geometry untouched). The
camera is fitted to the silhouette and to the generated texture; with *Align faces with landmarks* (MediaPipe Face
Landmarker, Apache-2.0, installed separately by `tools/setup_landmarks.sh` / `.ps1` in its own environment) 478
face points place the camera and warp the photo's face onto the mesh's. When the fit is not trusted (silhouette IoU
below 0.88 or texture correlation below 0.12, unless the landmarks agree; a subject that fills the whole frame
without landmarks; landmarks that disagree by more than a quarter of the eye distance) the GLB is left unchanged and
the reason is reported. It sharpens fronts and faces where the shape matches the photo (portraits made with
TripoSG geometry: eyes, skin and make-up from the photo); it does not remove the photo's lighting, which ends up in
the texture; sides and back keep the generated texture. Time: 20–30 s per GLB, GPU peak about 1.6 GiB.

**Command line.**

```bash
python -m stages.registry                                            # models, and why some are unavailable
python -m stages.cli background birefnet JOB --image IMAGE.png      # creates JOB
python -m stages.cli shape trellis2_512 JOB --seed 42
python -m stages.cli texture trellis2 JOB --faces 200000 --texture-size 2048
python -m stages.cli texture trellis2_mesh JOB --mesh MESH.glb --opt resolution=1024
python -m stages.cli post reproject JOB --opt landmarks=true
```

**Downloads.** `model_weights.py` holds what every model needs (pinned revision, real size, license) and the one
download function behind `download_models.py`: it checks the free disk space first, and a stopped download resumes.

**More models.** Each stage's models are modules of the `stages` package, registered at start-up; a model is either
ready, waiting for its weights, or unable to run here (backend, platform, packages): `python -m stages.registry` tells
which. The interface, the memory rules (6 GB GPU, 8 GiB RAM, CUDA and ROCm) and the license rules a model must meet
are in [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md). The normal mode's model choice lists any other shape model
registered here (its shape, then TRELLIS.2's texture).

## What changes compared with TRELLIS.2

| Component | Change | Why |
|---|---|---|
| `patches/trellis2-01` | `sdpa` backend for sparse attention | flash_attn/xformers are CUDA-only |
| `patches/trellis2-17` | attention backend chosen at startup: flash-attn on NVIDIA when installed, as the original; SDPA on ROCm, without flash-attn or before compute capability 8.0 | same samples as the original on NVIDIA (below) |
| `patches/trellis2-02` | free decoder and export intermediates | memory peaks |
| `patches/trellis2-03` | BiRefNet in fp16 | 4× faster, half the memory, equivalent masks |
| `patches/trellis2-04` | no `easydict` (LGPL) and `plyfile` (GPL) at runtime | licensing |
| `patches/trellis2-05`, `flexgemm-01` | C++20 on Linux (required by PyTorch 2.15), C++17 on Windows; MSVC fixes (`.template` in a generic lambda, no GCC-only `1e-6d` literals, explicit `int64_t` tensor sizes) | build |
| `patches/cumesh-01` | HIP build; MSVC build (`thrust::tuple`); **CuMesh's bundled cubvh removed**, `cuBVH` on libigl (MPL-2.0) | that cubvh derives from instant-ngp (NVIDIA research-only license) |
| `patches/cumesh-02` | free remeshing intermediates | memory peaks |
| `patches/cumesh-03`, `trellis2-06` | split oversized UV clusters before xatlas (`max_chart_faces`) | export time (below) |
| `patches/trellis2-07` | tangent-space normal map of the full-resolution surface + glTF vertex tangents | low-poly output (below) |
| `patches/trellis2-08` | drop the hidden inner surface built by remeshing before the final simplification | face budget (below) |
| `patches/trellis2-18`, `shims/meshopt_simplify.py` | at or below 50k faces the final simplification is done by meshoptimizer (MIT, CPU) instead of CuMesh | fewer holes, sharper texture at low face counts (below) |
| `patches/cumesh-04`, `cubvh-01` | `cuBVH` on the GPU with the MIT cubvh (built separately, optional), libigl as fallback; MSVC include order | export time (below) |
| `patches/trellis2-09` | texels outside the UV charts filled on the GPU instead of OpenCV's Telea inpainting | export time (below) |
| `patches/cumesh-05`, `trellis2-10` | one-sided remesh (`--one-sided-remesh`): no inner surface inside thick parts | face budget (below) |
| `patches/cumesh-06` | remesh projection (`--remesh-project`) that never flips or collapses a face | accuracy (below) |
| `patches/flexgemm-02`, `engine.write_glb` | fixed launch configuration of the texture-bake kernel; textures encoded in parallel, normal map lossless | export time, identical output except the normal map (below) |
| `patches/flexgemm-03` | fixed launch configuration of the sparse convolutions, no autotuning and no autotune cache | same output on every install, no tuning wait on first use (below) |
| `patches/trellis2-19` | normal-map normals of the full-resolution mesh that do not depend on the winding of its faces | fewer pits and speckles in the normal map (below) |
| `patches/cumesh-07`, `trellis2-11` | deterministic export: the same state gives the same GLB, byte for byte | reproducibility (below) |
| `patches/trellis2-13` | contiguous q/k/v before SDPA on ROCm | AOTriton is 2.4× slower on strided views (Performance notes) |
| `shims/nvdiffrast` | `rasterize`/`interpolate` in pure PyTorch | no HIP port of nvdiffrast's rasterizer, its GL backend needs EGL; non-commercial license |
| `shims/streaming_models.py` | weight streaming (below) | memory on integrated GPUs |
| `shims/lean_decoder.py`, `patches/cumesh-08` | same decoder and remeshing outputs with lower peaks (below) | `1024` on 6 GB |
| `engine.py` (used by `generate.py` and `app.py`) | per-pipeline model selection, frozen weights, chunked FP32 LayerNorm, `malloc_trim`, allocator settings | memory |

### Attention backend

On NVIDIA the default is flash-attn, called exactly as in the original TRELLIS.2 (same package and version,
same functions: `flash_attn_func` for the dense attention, `flash_attn_varlen_func` and
`flash_attn_varlen_qkvpacked_func` for the sparse attention, same tensor layouts and dtypes). The reason is
measured: with flash-attn, generation is bit-identical to the original, stage by stage, through the
decoders and the cleanup of the export, on the same GPU (RTX 3060, two test objects at `1024_cascade`).
PyTorch SDPA is not, even forced to its own FlashAttention kernel: of 90 attention calls recorded during a
generation (30 per function) and replayed through both, 70 differ from flash-attn, by 3–5e-5 relative L2
error (median per function) and up to 8e-5, because the kernels accumulate in a different order. Replayed
through flash-attn in this repository's environment, all 90 are bit-identical. These rounding differences are
amplified by the 12 sampling steps into a different sample of the same object: same object and quality,
different small details, with a geometric difference from the original (mean distance 0.003, volume IoU
0.95) of the same size as the one between the original run on two GPU models. With flash-attn the final
GLB matched the original's within the original's own run-to-run noise (mean distance 0.0002, IoU 1.00);
the remaining differences come from the export (BVH, rasterizer, deterministic simplification; below).

The choice is made once at startup (`patches/trellis2-17`) and printed, e.g.
`[ATTENTION] Using backend: flash_attn (auto: flash_attn 2.7.3)`:

- `ATTN_BACKEND` unset (`env.sh`/`env.ps1` leave it unset) or `auto`: flash-attn on an NVIDIA GPU with
  compute capability 8.0+ when the package imports; otherwise PyTorch SDPA, with the reason in the same
  line (`ROCm`, `flash_attn not importable (...)`, `flash_attn needs compute capability 8.0+`).
- `ATTN_BACKEND=sdpa` (or `--attn sdpa` in `generate.py`/`app.py`) forces SDPA on every backend;
  `SPARSE_ATTN_BACKEND` overrides the sparse attention alone, as upstream.
- On ROCm nothing changes: SDPA (AOTriton kernels) in both paths.
- Native Windows: SDPA by default (no official flash-attn wheel); flash-attn there is untested.

Each run's report records the backends (`"attention": {"dense": ..., "sparse": ..., "flash_attn": ...}`).
flash-attn is BSD-3-Clause.

### Weight streaming

On an APU the CPU and GPU share RAM: the original `low_vram` mode keeps every weight in RAM and makes a
copy in GPU memory while a model runs. With streaming, models are built without random initialization
and without weights ("meta" tensors, zero memory); when the pipeline calls `.to(cuda)` the weights are
read from the `.safetensors` file straight into GPU memory (≈0.5 s for 2.4 GiB from the page cache) and
`.cpu()` frees them. Buffers computed at construction stay resident; if a parameter were missing from
the file, the original loader is used instead.

### 1024 on 6 GB

The earlier claim that `1024` runs on 6 GB was measured on a simple object. The regression suite's ten
hardest `1024` cases, run on an RTX 3060 12 GB with the PyTorch allocator capped at 5.5 GiB to emulate
the laptop, showed otherwise at 090985c: five of them (bowl, tubular chair, birdcage, bonsai, glass
goblet) ran out of memory in the VAE decoders, asking for 0.9–2.5 GiB while 1.1–3.2 GiB was reserved
but free. Without the cap the largest object (bonsai: 10.8M voxels at the last decoder level, 22M
faces) peaked at 8.5 GiB in the texture decoder. On the real laptop the driver does not fail: under
WSL2 and Windows it pages GPU memory to system RAM, and such a run takes many times longer.

What changed (none of it changes what is computed):

- `shims/lean_decoder.py`: the shape and texture decoders free and chunk their temporaries. The
  ConvNeXt MLP (4× wide) and the output head run in row blocks; SiLU and residuals in place; the
  upsampling blocks release their input once the skip branch is upsampled and run the 8×-wide conv1
  once per child slot; the weights of finished levels (streamed) and dead neighbour maps are released;
  mesh extraction builds neighbour voxels only for the flagged edges; the shape meshes wait in RAM
  while the texture decoder runs. Bonsai at `1024`: decoder peak **8.47 → 4.60 GiB**, outputs
  (vertices, faces, voxel attributes) bitwise identical on the RTX 3060 and on the 780M.
- `shims/tiled_decoder.py`: on large objects the decoders' last levels run region by region (see
  [Tiled decoders](#tiled-decoders) below). Bonsai at `1024`: decoder peak **4.6 → 1.4–1.5 GiB**,
  outputs bitwise identical, GLB byte-identical.
- `patches/cumesh-08`: remeshing builds the dual-contouring neighbour voxels only for the flagged
  edges, in blocks, and frees its sample points early: bonsai's remesh peak 6.0 → 4.1 GiB, output
  bitwise identical. The decoder mesh waits in RAM during the export, which makes its own GPU copy.
- Allocator: on Linux with CUDA, `env.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (freed memory is not stranded in fixed segments). Where the driver pages to RAM (WSL2, native
  Windows), `engine.py` caps the PyTorch allocator 1 GiB below the VRAM (`TRELLIS_GPU_RESERVE_GIB`,
  `-1` disables), so that it returns its cached blocks instead of growing past the VRAM. WSL2 answers
  a failed growth of an expandable segment with "device not ready" instead of out-of-memory, so the
  export (which also allocates outside PyTorch: CuMesh, the BVH) switches to plain segments there.
  Windows has no expandable segments; `env.ps1` sets `garbage_collection_threshold:0.8,max_split_size_mb:256`
  instead (with the cap, bonsai fails at 5.0 GiB without them and fits with them). ROCm keeps the
  default allocator: with expandable segments CuMesh's HIP copies fail ("invalid argument").

Results at `1024` (seed 42, defaults: texture 1024, 200k faces), the ten hardest objects of the
regression suite. "Peak" is the PyTorch allocator peak over generation and export, in GiB.

| Object | RTX 3060 12 GB capped at 5.5 GiB: 090985c → now (peak) | RTX 3060 Laptop 6 GB, WSL2 (peak) | RTX 3060 Laptop 6 GB, Windows (peak) |
|---|---|---|---|
| bonsai | out of memory (also uncapped on 12 GB) → 6:43 (4.7) | 11:43 (4.7) | 18:56 (4.8) |
| bowl | out of memory → 4:08 (3.6) | 6:48 (3.3) | 6:50 (3.3) |
| birdcage | out of memory → 3:30 (3.5) | 5:31 (3.2) | 5:25 (3.2) |
| tubular chair | out of memory → 2:42 (3.0) | 4:05 (3.0) | 3:55 (3.0) |
| glass goblet | out of memory → 3:25 (3.2) | 5:14 (3.2) | 5:10 (3.2) |
| office chair | 2:35 (3.0) | 3:56 (3.0) | 3:44 (3.0) |
| laced shoe | 2:03 (2.9) | 3:02 (2.9) | 2:54 (2.9) |
| tripod stool | 1:57 (2.8) | 2:37 (2.8) | 2:19 (2.8) |
| brass spectacles | 1:13 (2.7) | 1:34 (2.7) | 1:38 (2.7) |
| serpent horn | 1:37 (2.8) | 2:07 (2.8) | 2:20 (2.8) |

- Speed is unchanged where the old code fitted: uncapped on the 12 GB card, 090985c → now, bowl 4:00 →
  4:08, birdcage 3:31 → 3:30, goblet 3:23 → 3:25 (single runs). Uncapped, 090985c reserved up to 9.6
  GiB for these objects (allocated 3.9–4.9), and bonsai failed on 12 GB asking for 2.5 GiB with 5.9 GiB
  reserved but free; it now completes uncapped in 6:44.
- `1024_cascade`, capped at 5.5 GiB: bonsai and bowl ran out of memory (bonsai also uncapped); now 7:02
  (peak 4.4) and 4:22 (3.3). The cascade's upsampling pass stops once its output coordinates are known
  (bonsai, decode-only on the 780M: 7.7 → 2.6 GiB, coordinates bitwise identical).
- On the laptop the old code does not always fail visibly: under WSL2, birdcage with 090985c took 5:37
  (5:31 now) while reserving 8.7 GiB on the 6 GB card, i.e. paged to RAM without a large slowdown on
  this object; on complex objects that paging has taken 50+ minutes.
- The laptop runs are slower than the 12 GB desktop card (power and thermal limits; the README's other
  laptop times vary by up to 2× for the same reason). Bonsai, by far the largest object (22M faces before
  remeshing, 39M after), still exceeds the laptop's VRAM during the export, where the BVH and CuMesh
  allocate outside PyTorch: there the driver pages to RAM (export 166 s instead of 35 s; on Windows the
  generation of bonsai also slows down, 16 min instead of 9). Fixed since: [one memory pool for the
  export](#one-memory-pool-for-the-export).
- Radeon 780M: no change in speed (`512` bowl 4:32 → 4:34, `1024` serpent horn 7:33 → 7:36), less shared
  memory reserved at `1024` (4.6 → 3.1 GiB). Decoding bonsai's `1024` latents alone took 9:03 at 8.5
  GiB with 090985c (and ran out of 13 GiB of GTT on a second try, with 5.1 GiB reserved but free); now
  1:02–1:56 at 4.6 GiB.

#### Tiled decoders

The lean decoders above still hold several tensors of the last level at once, so their peak grows
with the object: 4.6 GiB for bonsai, and an object twice as large would not fit in 6 GB again. The
decoders are local, though: every block is a per-voxel operation (LayerNorm over the channels, Linear,
SiLU, splitting a voxel into its children) or a 3×3×3 sparse convolution; there is no attention and no
normalization over the voxel set. `shims/tiled_decoder.py` uses that:

- the first levels run on the whole object, as before, up to the upsampling block of the 256³ level
  (at `1024`); from there each tile takes a cube of voxels plus a border as wide as the reach of the
  remaining convolutions (5 voxels at 256³; after each upsampling the working set is cropped to what
  is still needed: 7 voxels at 512³, 1 at 1024³), and keeps only the voxels that descend from its cube;
- the kept voxels of all tiles partition the output, and each one's row in the original order follows
  from its parent's row and its rank among the parent's children (prefix sums of the child counts),
  so the output comes out in the same order as before;
- inside the tiles two kernels would otherwise change the last bits, because they pick their algorithm
  by row count: FlexGEMM's split-K (upstream autotunes it per row count; `patches/flexgemm-03` fixes it
  to 1) is turned off, which is the kernel the whole-object run uses at these sizes, and every Linear
  runs on at least 16384 rows (zero-padded):
  cuBLAS picks other kernels for a few thousand rows for some of the decoders' shapes;
- the mesh extraction writes its triangles straight into their final tensor, and the decoder output is
  released before it.

`auto` (default) tiles when the estimated last-level voxel count is above the tile size. The tile
size follows the GPU memory the process can still use (its allocator cap, or the free device memory
plus what PyTorch holds): ~300 bytes per voxel of the largest tile on top of 2 GiB, between 250k and
2M voxels (2M was the fastest size measured: bonsai's decoders 6.6 + 6.4 s at a 1.6/1.9 GiB peak,
against 7.0 + 6.8 s and 1.4/1.4 GiB with 1M; the 6 GB laptop and the 5.5 GiB cap both get 2M).
`--decode-tile-voxels N` sets it; `--decode-tiles off` (or `TRELLIS_DECODE_TILES=off`) restores
whole-object decoding. The measurements below used 1M. Decoder outputs (vertices, faces, subdivisions, voxel attributes) are bitwise identical to
whole-object decoding on the ten `1024` objects and four `512` objects tested on the RTX 3060, for tiles
of 1M and 100k voxels, and on three `1024` objects on the 780M
(`tests/tiling/decode_check.py`); the GLBs of the full runs below are byte-identical.

Full runs at `1024` on the RTX 3060 12 GB capped at 5.5 GiB, whole object → tiled. GPU peaks are
PyTorch allocated GiB per phase; time is the whole generation.

| Object (last-level voxels) | Decoder shape | Decoder texture | Sampling | Remesh | Export | Time |
|---|---|---|---|---|---|---|
| bonsai (10.8M) | 4.61 → 1.43 | 4.61 → 1.53 | 3.64 | 4.46 | 4.74 | 6:53 → 6:55 |
| bowl (5.6M) | 2.39 → 1.25 | 2.39 → 1.30 | 3.26 | 2.41 | 2.93 | 4:02 → 4:03 |
| birdcage (5.0M) | 2.15 → 1.21 | 2.15 → 1.26 | 3.18 | 2.32 | 2.84 | 3:34 → 3:35 |

- The decoders cost 0.5–0.8 s more each (bonsai: 7.1 → 7.9 s shape, 6.2 → 6.9 s texture), within the
  noise of the whole run. They are no longer the peak of the pipeline: the export is (remesh and BVH;
  CuMesh and cubvh also allocate outside PyTorch, so the device holds more than these numbers).
- Regression suite (full tier, same card and cap): tier time −1.3%, no memory increase; four `1024`
  cases that ran out of memory at 090985c fit the cap. The GLBs of the cases it reported as changed
  (their baselines are from 090985c) are byte-identical to main's on the same host.
- RTX 3060 Laptop 6 GB, under WSL2 (allocator capped at 5.0 GiB by `engine.py`), tiled: decoder peaks
  bonsai 1.43/1.53, bowl 1.25/1.30, birdcage 1.33/1.26 GiB; with whole-object decoding bonsai **ran out
  of memory** in the decoder in the same session (4.57 GiB allocated + 0.21 reserved against the 5.0
  GiB cap; the earlier run in the table above fitted, which is how close it was). The laptop was at
  88 °C and 0.7 GHz during these runs, so its times (bonsai 16:04, bowl 8:25, birdcage 8:19) are not
  comparable with the table above. Its export still pages GPU memory to RAM on bonsai (3.5 min).
- Same laptop, native Windows (cap 5.0 GiB): tiled decoder peaks bonsai 1.44/1.53, bowl 1.26/1.31,
  birdcage 1.22/1.26 GiB allocated, against 4.81/4.53 for bonsai decoded whole; the Windows allocator
  (no expandable segments) still reserves 2.6–4.2 GiB in the decoders. Bonsai's GLB is byte-identical
  with and without tiles. Times: bonsai 20:34 tiled against 19:25 whole (sampling +52 s, the two
  decoders 47 s against 88 s), bowl 8:29, birdcage 6:51.
- Before `patches/flexgemm-03`, the first run after installing autotuned FlexGEMM's kernels (two minutes
  for bonsai's shape decoder on the RTX 3060), with or without tiles: 116 s whole, 118 s tiled. There is
  no tuning step any more.

Growth with the object, decoders alone (bonsai's latents and a synthetic object made of two bonsai side
by side, 21.6M voxels at 2048³; RTX 3060 12 GB, not capped):

| | bonsai (10.8M voxels) | two bonsai (21.6M) |
|---|---|---|
| whole object, shape / texture | 4.59 / 4.49 GiB | 9.45 / 8.96 GiB |
| tiled (1M voxels per tile), shape / texture | 1.41 / 1.51 GiB | 2.27 / 2.47 GiB |
| tiled, time shape + texture | 8.1 + 6.8 s | 13.6 + 13.3 s |

What still grows with the object (~0.9 GiB per 10.8M voxels) is the size of the output itself (the
decoded mesh and voxel attributes, held until the decoder returns) and the levels that still run on
the whole object, up to 256³. `TRELLIS_DECODE_TILE_FROM=-3:0` also tiles the 256³ ConvNeXt blocks (two
bonsai: 2.27/2.47 → 2.14/2.35 GiB, decoders ~20% slower); the output is identical with either start.

#### One memory pool for the export

CuMesh (remeshing, simplification, UV charts) and the BVH (cubvh) allocated their buffers with
`cudaMalloc`, outside PyTorch: the allocator cap of `engine.py` did not see them, and on the laptop
bonsai's export went past the VRAM (paging) while PyTorch reported 4.7 GiB. Now:

- `patches/cumesh-09` and `cubvh-02`: every device buffer of CuMesh (cub's temporary storage included)
  and the BVH's triangles and nodes are allocated from PyTorch's caching allocator
  (`c10::cuda::CUDACachingAllocator::raw_alloc`). One pool for the whole process: the cap covers the
  export, freed blocks are reused instead of going back to the driver, the reported peaks include
  everything, and running out of memory raises `torch.OutOfMemoryError`. The same source builds for HIP.
- With everything counted, bonsai's export peaked at 7.6 GiB, 5.7 GiB of it in the first
  simplification of the remeshed mesh (54M vertices): `patches/cumesh-10` builds the edge list with a
  double-buffer sort into buffers of the exact size (it held three 3F-sized arrays and cub's internal
  copy of the keys, 4.4 GiB) and drops a stale 0.8 GiB copy in the adjacency sort; `cumesh-11` and
  `trellis2-14` release the BVH's GPU copy after its last query of the remesh (it uploads itself again
  for the texture bake) and keep the original mesh and the attribute volume in RAM until they are
  needed again. Same data everywhere: the GLBs are byte-identical.

Export of the same decoded mesh (`tests/memory/export_check.py`), before → after; "device" is the
memory in use on the GPU (PyTorch or not, CUDA context included), sampled every 20 ms:

| Object | RTX 3060: PyTorch peak | RTX 3060: device peak | RTX 3060: time | Radeon 780M: device peak | 780M: time |
|---|---|---|---|---|---|
| bonsai | 4.70 (+ CuMesh/BVH outside) → 4.36 | 6.90 → 5.82 (4.95 capped at 5.0 GiB) | 43 → 39 s | 9.76 → 8.13 | 81 → 68 s |
| bowl | 2.91 → 2.75 | 4.17 → 3.50 | 24 → 24 s | | |
| birdcage | 2.82 → 2.68 | 4.24 → 3.29 | 22 → 21 s | 6.26 → 5.39 | 40 → 35 s |

- Full runs, RTX 3060 Laptop 6 GB (allocator capped at 5.0 GiB by `engine.py`), tiled decoders →
  also one pool: bonsai's export no longer pages to RAM. WSL2: export 208 → 43 s, whole run 16:04 →
  12:15; native Windows: export 228 → 47 s, whole run 20:34 → 12:21. The export peaks at 4.35–4.37 GiB
  allocated, everything included (4.83–4.93 reserved). Bowl and birdcage: export 31 → 27 s (WSL2), 32
  → 29 s and 28 → 24 s (Windows). All GLBs byte-identical to the runs without the pool.
- Under WSL2 the export used to switch to plain (non-expandable) allocator segments because the
  allocations outside PyTorch could push the VRAM over its size; with one pool it stays on expandable
  segments (`engine.py` checks `cumesh.TORCH_ALLOCATOR`): with plain segments bonsai ran out of memory
  under the 5.0 GiB cap, 1.0 GiB reserved but free.
- Regression suite (RTX 3060 capped at 5.5 GiB): export time −7.4% over the tier, no memory increase
  although the peaks now include CuMesh and the BVH; all 40 GLBs byte-identical to the run without the
  pool.
- If CuMesh runs out of memory halfway through an operation, the temporary buffers it already holds are
  not returned to the pool (they were not freed before either); in a long-running web UI that memory
  stays reserved until the process restarts.

### UV unwrapping time

Before baking the texture, `to_glb` clusters the faces on the GPU and gives each cluster to xatlas.
xatlas processes each cluster on a single thread, with a cost that grows faster than linearly with its
size: when the fast clustering leaves one very large cluster the whole export waits for it. It depends
on the generated shape, not on the GPU: on one `1024_cascade` mesh (474k faces) a single cluster held
191k faces and xatlas took 5–15 minutes, on both test machines. Clusters larger than
`max_chart_faces` are now split into spatially compact parts (deterministic k-means on face
centroids). On that mesh:

| | xatlas time | output vertices (seams) | UV utilization | texel density CV |
|---|---|---|---|---|
| original | 482 s | 339,531 | 0.540 | 0.194 |
| split at 10k faces (default) | 5.6 s | 313,522 | 0.550 | 0.117 |
| split at 20k faces | 21 s | 326,791 | 0.554 | 0.157 |

Geometry is unchanged; only the layout of the texture atlas differs. `--max-chart-faces 0` restores
the original behavior.

### Low-poly output with a normal map

TRELLIS.2 does not generate a mesh directly: it generates a sparse voxel field, extracts a mesh with
millions of faces from it, then remeshes and simplifies it to the target face count during the export.
The face count therefore does not change the generation time, and the original export bakes only base
color, metallic and roughness, so the fine geometric detail is lost when the target is low.

The export now also bakes a tangent-space normal map: every texel is already mapped back to the
full-resolution surface to sample its color, and its normal is read at that same point and expressed in
the frame of the simplified mesh (glTF convention, with `TANGENT` vertex attributes so viewers use the
same frame). It adds 2–3 seconds to the export.

- Check on a bumpy sphere (327,680 faces) simplified to ~3,000 faces, decoding the GLB as the glTF
  specification prescribes: mean angle to the full-resolution normals 1.4° with the normal map, 10.4°
  without (13.4° if the green channel is read inverted, so the orientation convention is the right one).
- The decoder winds every quad by its grid axis, not by inside and outside, so neighbouring faces of the
  full-resolution mesh can have opposite normals (6–20% of the two-face edges on nine decoded meshes), and a plain sum
  cancelled there: pits and speckles in the normal map. `patches/trellis2-19` sums, per vertex, the area-weighted
  products n nᵀ of the unit face normals, which do not depend on the winding. At a texel each corner then takes the
  normal it has for the sampled face: its neighbours turned to that face's side and weighted by the cosine of their
  angle to it. Nearly parallel faces count as in a plain average; a perpendicular one counts zero, so on a sharp edge
  each face keeps its own normal, with no jump at 90° (a first version oriented the neighbours by the sign of a dot
  product with the vertex's largest face, which cannot orient a perpendicular face: 70° of change on a right-angle
  edge when only the neighbour was flipped). On the same decoded mesh only the normal texture changes; geometry, UVs,
  tangents and the other textures stay byte-identical (six objects, RTX 3060, first version).
  The normals are computed a block of faces at a time: on a 22M-face mesh (RTX 3060) the step takes 0.7 GiB on top of
  its inputs instead of 2.1 before trellis2-19, in 0.34 s instead of 0.10 s, and the export's allocated peak is the one of
  before (bonsai at `1024`, full pipeline: 4.36 GiB). Its reserved peak under a 5.5 GiB cap is 5.00 GiB, against 4.71
  without `patches/flexgemm-03`; part of it is cache the allocator keeps when there is room: under a 5.0 GiB cap the same
  run reserves 4.79 GiB and writes the same GLB, byte for byte. `tests/normal_map/winding_check.py`
  (CPU, seconds) flips half of the faces of two meshes at random and checks that the baked normals stay the same, then
  flips the faces of a sharp edge one at a time at 90° and around it and checks the sampled face's normal. The memory
  and time figures above are of the first version.
- A pair of boots at `512`: generation 4:28 (the same image at `1024` took 40 minutes), export ~20 s.
  At 20k faces with the normal map, seams, wrinkles and laces are sharper than at 100k faces without
  it, in a 2.4 MB GLB (measured with the normal map still lossy).
- The normal map is stored as lossless WebP (`engine.write_glb`); base color and metallic-roughness stay lossy.
  Lossy WebP halves the chroma resolution, and a normal map's channels are a direction, not a color: at texture
  1024 it turned the normals by 1.7°, 3.0° and 21.6° on average on the three objects below, with visible smudges on smooth
  surfaces; now the pixels read back are identical. The file is larger and takes longer to write (RTX 3060, 200k
  faces, the bake of `patches/trellis2-19`, median of three exports, lossy → lossless):

  | object | GLB at 1024 | write at 1024 | GLB at 2048 | write at 2048 |
  |---|---|---|---|---|
  | bronze cat, `512` | 8.6 → 9.5 MB | 0.33 → 0.78 s | 9.3 → 11.9 MB | 0.76 → 2.28 s |
  | metal object, `512` | 8.2 → 9.4 MB | 0.37 → 0.77 s | 9.2 → 13.4 MB | 0.80 → 2.44 s |
  | bonsai, `1024` | 17.7 → 19.8 MB | 0.63 → 0.62 s | 20.8 → 29.3 MB | 1.97 → 2.51 s |

### Low face budgets: meshoptimizer

A quality improvement over the original export, not an equivalence: at low face counts the GLB has
fewer holes and a texture closer to the full-resolution object.

The remesh builds a closed shell about one voxel thick (the surface offset to both sides). Below ~50k
faces CuMesh's simplifier, which only checks that a collapse does not flip a face, folds the two layers of
this shell through each other and opens gaps in thin parts: in our tests the gaps grew as the face count
fell (a padded jacket from 0.25% of its silhouette at 500k to 1.4% at 10k, a wicker basket from 8% to 28%),
the same with the original code. [meshoptimizer](https://github.com/zeux/meshoptimizer) (v1.3, MIT) keeps
the layers apart much better.

At or below 50k faces (`MESHOPT_MAX_FACES`) the export now reduces the remeshed mesh with CuMesh to
max(10 × target, 200k) faces, then with meshoptimizer to the target (on the CPU, in the same process;
`--simplifier` forces either). Above 50k nothing changes: the 40-case regression suite at the default
200k gives byte-identical GLBs. Hidden-face removal is applied to the 10×-target mesh before
meshoptimizer; below 10k faces (`MESHOPT_HIDDEN_MIN_FACES`) it is skipped, because there its cuts open
into see-through holes as meshoptimizer coarsens the surface.

Twelve objects (garments, a basket, trees, a crossbow, armor and others) exported from the same generated
state with the app's settings, against the CuMesh export before this change (RTX 3060; texture compared
with the 500k export, back faces culled as glTF viewers show them):

| Faces | Gaps, median | Texture PSNR, median gain (range) | Distance p95 | Large boundary rings, sum |
|---|---|---|---|---|
| 50k | 0.39% → 0.23% | +2.6 dB (+0.6 to +3.8) | ×0.90 | 1583 → 5307 |
| 20k | 0.66% → 0.28% | +3.4 dB (+1.7 to +7.0) | ×0.59 | 551 → 2583 |
| 10k | 1.10% → 0.36% | +3.4 dB (+1.4 to +6.0) | ×0.45 | 266 → 1689 |
| 5k | 1.86% → 0.42% | +3.5 dB (+0.6 to +7.0) | ×0.42 | 167 → 0 |
| 2k | 4.22% → 0.63% | +3.8 dB (+1.2 to +7.8) | ×0.29 | 29 → 0 |

- The texture is closer to the full-resolution object on every object at every budget. At 5k and 2k
  CuMesh leaves large holes in garments and the basket; meshoptimizer keeps them closed.
- Gaps are lower or equal on 10 of 12 objects. The exceptions: the trees, whose foliage meshoptimizer
  keeps but leaves more gaps in at 10k–20k (13% → 16% at 20k), and the crossbow, whose string
  meshoptimizer keeps, so the background between it and the stock counts as a gap.
- No zero-area faces (CuMesh leaves 1–36 per object, as does the original export).
- Boundary rings come from hidden-face removal (see below) and are not visible from outside;
  see-through pixels with back faces culled stay at most 0.03% of the silhouette (10k). With
  `--no-remove-hidden` the meshoptimizer path has no boundary rings and no see-through pixels, at the
  cost of a coarser surface on thick objects (budget spent on the inner surface).
- Faces seen from both sides (Blender, `doubleSided` viewers) show more of the inner layer, with the same
  texture as the outer one: the texture compared with both sides drawn differs by at most 0.2 dB.
- Cost: the same export time (±1 s; 3 s less at 5k and below) and the same GPU peak; the process RAM
  peak is not higher (meshoptimizer works on at most 500k faces).
- At 2k faces the bake shows dark patches on one thick garment, with either simplifier.

meshoptimizer is compiled by `setup.sh` without `-march=native` and with `-ffp-contract=off`, so the
result does not depend on the CPU. `setup.ps1` builds it with MSVC (verified on native Windows 11); that
build can end a few faces apart from the gcc one (20 000 against 19 993 on the same mesh at 20k), and each
build always gives the same result. Without the library, `auto` falls back to CuMesh with a warning.

### Transparent backdrops (opt-in)

TRELLIS.2 and the models derived from it bake an alpha channel into the base color, but the GLB declares the
material `OPAQUE`, so viewers ignore it: texels with alpha near 0 are drawn as solid, usually black, surfaces. Some
generations carry a transparent backdrop as part of the mesh, a plane or shell behind the subject (on generated
characters up to 41% of the surface), which then shows as a black panel. *Remove transparent backdrops*
(`--alpha-mask`; a checkbox in the web UI) declares the material `MASK` with `alphaCutoff` 0.1 when the base
color has transparent texels: texels below 10% opacity are cut out, and the rest stays opaque. The cutoff is low
enough to keep tinted glass (a goblet, a watch glass), whose alpha is well above it. It is **off by default**
because some objects are generated with painted glass at alpha≈0 (an alarm clock's dial glass disappears with
it). With it off, the GLB is not touched (byte-identical to before); with it on, only the material in the GLB's
JSON changes. A shape model whose outputs often carry backdrops can switch it on by default for its shapes
(`ModelSpec.export_defaults`).

### Hidden inner surface

The export remeshes the extracted surface with dual contouring of its unsigned distance at a one-voxel
offset. This repairs holes and non-manifold parts, but it also offsets the surface to its inner side:
wherever a part has a thickness, a second surface lies inside the material. Nobody can see it, yet the
simplifier spends faces on it: in our tests only 50–66% of the faces of a 20k-face GLB were visible
from any direction.

Before the final simplification the export now drops the faces that (1) are not seen from outside
(orthographic views from 162 directions; faces sharing a vertex with a seen face are kept) and (2) face
either a thin space, closed again by the original surface within 1/32 of the object size, or a cavity
not connected to the outside (empty space flood-filled from the borders of a 512³ grid, ignoring holes
narrower than about 4 voxels). Condition (2) keeps the walls of open cavities, such as the inside of a
boot or a helmet, that views from far away do not reach. The surface is first simplified to 3× the
target, so faces are large enough for a reliable visibility test.

| 20k faces, `512` | visible faces before | after | silhouette pixels lost* |
|---|---|---|---|
| bust (example image) | 51% | 98% | 371 ppm |
| boots | 59% | 80% | 1,509 ppm |
| helmet (example image) | 57% | 72% | 2,108 ppm |
| stroller (example image) | 66% | 93% | 2,824 ppm |

\* coverage of 162 views compared with the original export; two original exports at 20k and 19k faces
differ by 3,613 ppm, so silhouettes are preserved. What remains invisible is mostly the inside of open
cavities. The export takes 6–11 s more. Note: CuMesh's `remove_faces` keeps the flagged faces (its
docstring says the opposite).

With meshoptimizer (50k faces and below) the hidden faces are dropped on the mesh reduced to 10× the
target, before meshoptimizer, and not at all below 10k faces ([above](#low-face-budgets-meshoptimizer)).

### One-sided remesh

`--one-sided-remesh` removes the inner surface where it is made instead of afterwards
(`patches/cumesh-05`, `trellis2-10`). Dual contouring extracts the zero level of the unsigned distance
minus one voxel; the inner surface is where that field turns positive again inside the material. The
remesh now finds the grid vertices on that side and makes the field negative there, so only the outer
side is extracted:

1. connectivity: the narrow band's sparse grid is linked along lattice lines (two consecutive vertices
   beyond the band are always joined by empty space, even across gaps); what does not reach the border
   of the domain is inside. Exact for closed surfaces, at full resolution, without a dense grid;
2. parity, for surfaces with holes (the meshes decoded from O-Voxel have thousands): crossings with the
   surface are counted by ray casting along the lattice lines; a vertex is inside when at least 4 of its
   6 axis half-lines cross the surface an odd number of times, none crosses it zero times and no ray
   along the 26 lattice directions escapes (narrow open pockets stay); then a majority filter and a
   second connectivity pass for what the parity left enclosed.

The outer surface is unchanged: before simplification, 0–0.03% of the visible area of the two-sided
remesh is farther than a quarter voxel from the one-sided one (at most 2.2 voxels; four objects, `512`).
Needs the GPU BVH (cubvh) for the ray queries; with libigl only step 1 runs.

Measured on the same pre-export states (A = previous default: two-sided + hidden-surface removal; C =
one-sided only; D = both); visible faces from 26 orthographic directions; times on the Radeon 780M:

| `512`, 20k / 200k faces | visible faces A | C | D | export A | C | D |
|---|---|---|---|---|---|---|
| bust (example image) | 96% / 97% | 98% / 97% | 98% / 98% | 13 / 19 s | 9 / 13 s | 13 / 20 s |
| bowl (CC0 photo, open cavity) | 100% / 100% | 100% / 100% | 100% / 100% | 17 / 24 s | 9 / 12 s | 15 / 21 s |
| boots | 68% / 68% | 74% / 47% | 85% / 77% | 19 / 23 s | 14 / 16 s | 21 / 26 s |

On objects with closed walls one-sided alone is enough and the export is faster (no hidden-surface pass).
On the boots, hidden-surface removal still takes 26–30% of the faces after the one-sided remesh (narrow
open pockets of the folded cuffs, the inside of the shafts, small leftovers where holes join the inside
of a part to the outside), so it stays on. At `1024_cascade` the classification is slow (36 s on an RTX
3060) and removes little (11% of the remesh), so the option is off by default and meant for `512`.

For low-poly assets `512` is usually enough: the extra detail of `1024` is mostly lost in the
simplification. Generation time depends on the object: objects that fill more of the volume produce
more voxels, and the cost of the attention layers grows faster than linearly with their number.

### Remesh offset

The remesh extracts the surface one voxel outside the extracted one (1/512 of the object at `512`):
measured from the GLB, the mean distance to the extracted surface is 0.9–1.0 voxel, against 0.02–0.2
without remeshing. Thin parts get two voxels thicker and edges round off by one voxel.

`--remesh-project F` moves every remeshed vertex the fraction F of the way to its closest point on the
extracted surface, as TRELLIS.2's `remesh_project` does (its own example uses 0). The projection is
guarded (`patches/cumesh-06`): where it would flip a face or shrink it below 10% of its area, as in
concave folds and across thin parts, the step of that face's vertices is halved, up to four times.
That cuts flipped faces by about ten times (0.06% → 0.004% on the boots at 0.9) and leaves none
collapsed.

Use it with `--one-sided-remesh`. With the two-sided remesh both offset surfaces are pulled onto the
same surface: 6–19% of the GLB lies on top of another layer and fewer faces are visible.

| `512`, one-sided + hidden removal | mean offset (voxels), 20k / 200k faces | visible original → GLB, p95 | visible faces |
|---|---|---|---|
| bust, F = 0 / 0.5 / 0.9 | 0.87 / 0.40 / 0.22 — 0.99 / 0.49 / 0.10 | 1.43 / 0.94 / 0.58 — 1.14 / 0.62 / 0.21 | 98 / 97 / 97% — 97 / 98 / 98% |
| bowl, F = 0 / 0.5 / 0.9 | 0.99 / 0.48 / 0.13 — 1.00 / 0.50 / 0.10 | 1.21 / 0.72 / 0.32 — 1.05 / 0.54 / 0.14 | 100% — 100% |
| boots, F = 0 / 0.5 / 0.9 | 0.99 / 0.64 / 0.51 — 1.01 / 0.52 / 0.15 | 2.12 / 1.66 / 1.61 — 1.45 / 0.98 / 0.65 | 75 / 76 / 75% — 56 / 66 / 70% |

The surface follows the extracted one more closely, facets included: the angle between GLB faces and the
extracted surface grows by up to 1.2° on average (bust, boots; not on the bowl). Where thin parts
collapse onto one surface the welded mesh has more non-manifold edges (boots at 200k: 795 → 1,653). F = 1 is not recommended: on the boots
11% of the GLB ends up on top of another layer. The default stays 0.

### Export on the GPU

The export asks two questions millions of times about the full-resolution mesh: how far a point is from
it (to build the remeshing grid) and which is its closest point (to bake color, material and normals
into the texture). Both now run on the GPU with the MIT [cubvh](https://github.com/ashawkey/cubvh),
built as a separate package (`patches/cumesh-04`); libigl on the CPU stays as the fallback. The texels
outside the UV charts, which are read only where bilinear filtering and mipmaps cross a seam, are filled
on the GPU (16 steps of 3×3 growth, then push-pull) instead of OpenCV's Telea inpainting
(`patches/trellis2-09`).

The result is the same, measured on every export of the table below:

- distances: largest difference 1.2e-7 over 8–33 million real queries per export (float32 rounding);
  the closest point moves by more than 1e-5 on 0.0002–0.0008% of the texels, all ties (two faces at the
  same distance, distances equal within 2.3e-10);
- texture: the texels inside the UV charts are bit-identical; at the seams the GPU fill is closer to the
  neighbouring chart texels than Telea (mean difference along the chart borders, base color: 0.5–1.1
  instead of 1.7–3.4 out of 255; lower for every material channel and the normal map too);
- GLB: a GPU export differs from a CPU export of the same mesh as much as two CPU exports differ from
  each other (mean surface distance 7e-6–1.3e-4 in both cases). The face count varies between runs on
  both paths (the GPU simplification is not deterministic): on one object two CPU exports had 463k and
  500k faces.
- GPU memory: same peak (2.1–2.5 GiB during the export).

Export time (`to_glb` + GLB writing, texture 2048, 500k faces target) on the same generated mesh, mean
of 2 runs on the laptop and 1–3 on the 780M, previous CPU path → GPU:

| Object, pipeline | RTX 3060 Laptop, WSL2 | RTX 3060 Laptop, Windows | Radeon 780M |
|---|---|---|---|
| simple object, `512` | 46 → **31 s** (total 1:32 → 1:17, −16%) | 55 → **37 s** (total 1:52 → 1:34, −16%) | 35 → **31 s** (total 3:23 → 3:18, −2%) |
| boots, `512` | 50 → **28 s** (total 2:33 → 2:12, −14%) | 73 → **38 s** (total 3:06 → 2:31, −19%) | 47 → **36 s** (total 5:13 → 5:03, −3%) |
| complex object, `512` | 59 → **30 s** (total 3:06 → 2:37, −16%) | 71 → **30 s** (total 3:22 → 2:41, −20%) | 61 → **45 s** (total 9:26 → 9:10, −3%) |
| simple object, `1024` | 68 → **43 s** (total 3:39 → 3:15, −11%) | 91 → **42 s** (total 4:06 → 3:17, −20%) | 54 → **40 s** (total 10:41 → 10:27, −2%) |

"Total" = background removal + generation + export, without model loading (one generation per object
and system, so the export runs compare the same mesh). On the laptop single runs vary by up to 12 s
with the GPU temperature.

The gain is smaller on the 780M: its 8-core CPU runs libigl and Telea faster than the laptop's
4-core CPU, and its GPU is slower. To go back to the previous behavior: `--bvh cpu --texture-fill telea`
(`TRELLIS_BVH=cpu` for the BVH alone), or "CPU (previous behavior)" under Advanced in the UI (Generate, for every
model, and the texture phase of the Staged tab; `--export-device cpu` in `stages/cli.py`). cubvh is
optional: if it does not build, `setup.sh`/`setup.ps1` print a warning and the export uses libigl.
On Windows it builds after one change (`patches/cubvh-01`: Thrust included before PyTorch's headers,
the same `cuda::` ambiguity as in CuMesh).

Two more savings with byte-identical output (RTX 3060, `512`, 200k faces, texture 1024):

- the bake's Triton kernel (FlexGEMM's trilinear `grid_sample_3d`) was autotuned on the number of
  texels, which is different at every export, so all 12 launch configurations were benchmarked every
  time: 1.5 s, against 4 ms for the sampling itself. `patches/flexgemm-02` fixes the configuration
  autotuning picked most often (>80% of the cached keys on an RTX 3060 and a 780M). Each output value
  sums its 8 neighbours in the same order whatever the block sizes: all 12 configurations give
  bit-identical results. The autotune cache also stopped growing by one entry per export (since
  `patches/flexgemm-03` there is no autotune cache);
- the WebP textures (base color, metallic-roughness, normal map) are encoded in parallel before trimesh
  writes the GLB (`engine.write_glb`): 0.45–0.6 → 0.36–0.41 s, measured when all three were lossy. Base color
  and metallic-roughness still use the same PIL call as trimesh (same bytes); the normal map is now lossless, a
  deliberate change of the output (see "Low-poly output with a normal map").

Checked end to end: with the simplification replayed (it is not deterministic) and the vertex normals and
tangents accumulated in float64 (CuMesh and `to_glb` sum them with float atomics, whose order changes
from run to run), the GLB is byte-identical before and after, on three objects. Without those two,
two runs of the previous export differ from each other already.
### Deterministic export

The export used to give a slightly different GLB at every run of the same generated mesh (two runs:
191,254 and 192,567 faces). CuMesh fills its adjacency lists (vertex → faces, edges, boundary edges;
chart → edges) through atomic slot counters, so their order changed from run to run, and so did every
float sum taken over them: the quadrics of the simplification, hence which edges collapse, the vertex
normals and the chart perimeters of the UV clustering. `to_glb`'s own vertex normals and tangents were
summed with float atomics (`index_add_`) too.

- `patches/cumesh-07`: every adjacency list is sorted (one radix sort of `vertex << 32 | id` keys) and
  the chart perimeters are summed in that order;
- `patches/trellis2-11`: the normals of the full-resolution mesh are summed in 64-bit fixed point
  (integer sums do not depend on the order) and the tangents in a fixed order.

Two exports of the same state now give byte-identical GLBs (bust, boots and bowl at `512`, boots at
`1024_cascade`, RTX 3060). The result is one of the meshes the export could already produce: against the
previous export it differs as much as two previous runs differed from each other (mean surface distance
0.012–0.05 voxel, same 99th percentile). Cost: the simplification takes 0.1–0.4 s more at `512` and ~1 s
more at `1024_cascade` (about 2% of the export); same GPU memory peak.

### Fixed FlexGEMM configurations

Upstream FlexGEMM picks the launch configuration of its sparse-convolution kernels (block sizes, and
how many parts split-K divides each sum into) by timing every candidate, the first time it meets a
shape. It keeps the winners in an autotune file. This had three costs:

- **a wait on first use**: 50–110 s extra in the shape decoder on the first object of an install, and
  again, shorter, on objects of new sizes (4 objects, two pipelines each: 124 shapes tuned, ~190 s);
- **different output on each install**: the winner follows the timing noise. Two installs on the
  same GPU model (RTX 3060) disagreed on 6.6% of the shapes, which changed the GLB bytes of 3 of 4
  objects at `512`. The order of earlier objects mattered too;
- **almost nothing gained**: against a fixed configuration, 0.5–1% of the generation time.

`patches/flexgemm-03` fixes one configuration per platform, the one autotuning picked most often for
these decoders:

- CUDA: B1=128 B2=128 BK=32, 4 warps, 4 stages (RTX 3060);
- HIP: the same blocks, waves_per_eu 2, 8 warps, 2 stages (Radeon 780M);
- split-K = 1 (picked for 95–98% of the shapes on both).

By default no autotune file is read or written. `FLEX_GEMM_USE_AUTOTUNE_CACHE=1` and
`FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE=1` only turn the file's loading and saving back on; they do not bring
autotuning back, because the fixed kernels have a single candidate (for that, remove the patch and rerun
the setup). Do not load a file written by an older install: its split-K choices would replace the fixed
one. An old `cache/flex_gemm_autotune.json` is ignored and can be deleted.

Measured on an RTX 3060, 4 objects, `512` and `1024_cascade`, 2 runs each, against autotuning with a
complete autotune file:

- time: −1.1% at `512` and −0.5% at `1024_cascade`, that is equal within the noise; the decoders
  differ by 0.0–0.4 s;
- bytes: two fresh installs give identical GLBs.

Measured on a Radeon 780M, one object (the shoe) at `512`, 2 runs each, with the fixed configuration
applied in memory to an install without the patch:

- time: the decoders take 8.1 s in both cases. The whole generation is 1.5% slower on average (192 and
  201 s against 196 and 192 s); the difference is one slow run of the samplers, which the patch does not
  touch;
- bytes: identical GLBs. The tuned file used the fixed configuration already for 7 of this object's 9
  shapes, so the comparison covers 2 changed shapes only.

## Verification

- Streaming: every tensor of all 8 checkpoints identical to the original loader; a flow model's output
  bit-identical.
- `shims/nvdiffrast`: coverage and triangle ids identical to a brute-force reference rasterizer.
- libigl BVH vs cubvh on ~8M real queries (`compare_bvh.py`): distances identical within 6e-8.
- GPU export vs the previous CPU path on 3 objects (4 cases) × 3 systems: see [Export on the GPU](#export-on-the-gpu).
- Lean decoders (`shims/lean_decoder.py`): decoder outputs on bonsai's `1024` latents (10.8M voxels:
  mesh vertices and faces, voxel attributes and coordinates) and the `1024_cascade` upsampled
  coordinates bitwise identical to the original, on the RTX 3060 (CUDA) and the 780M (ROCm);
  `patches/cumesh-08`: remeshed vertices and faces bitwise identical on the same mesh.
- BiRefNet vs RMBG-2.0 on 16 images (`compare_rembg.py`): mean IoU 0.988.
- GLBs from identical runs differ slightly with the original code too (non-deterministic GPU operations).

## Performance notes

- Sampling is compute-bound: the 780M runs at ~2.4–2.5 GHz of 2.6 max, ~47 W, up to 90 °C. The RTX
  3060 Laptop draws 52–76 W and throttles at 88–93 °C (mean SM clock 0.7–1.5 GHz): cooling matters.
- On NVIDIA with SDPA (no flash-attn, or `ATTN_BACKEND=sdpa`), SDPA uses PyTorch's own flash/memory-
  efficient kernels. PyTorch's Windows wheels have no FlashAttention kernel: SDPA uses the memory-efficient
  or cuDNN kernels instead, at the same overall speed here. The NVIDIA times and memory peaks in this
  README were measured with SDPA, before flash-attn became the default. flash-attn costs nothing on an
  RTX 3060 12 GB capped at 5.5 GiB: over the 40-case regression suite (3 runs each, same machine) generation
  took 2551 s with flash-attn and 2563 s with SDPA (-0.4%), with the same GPU peak (4.07 GiB); the export
  time and peak follow the geometry of the sample, which differs (+4% and -0.2 GiB here). On the RTX 3060
  Laptop the 512 pipeline peaks at 3.71 GiB with either backend.
- Native Windows build notes (handled by `setup.ps1`): nvcc 12.4's `cudafe++` crashes on these sources
  with C++20, so Windows builds use C++17; CUB is pre-included (`NVCC_APPEND_FLAGS=--pre-include
  cub/cub.cuh`) because after PyTorch's headers (global `using namespace at`) MSVC finds `cuda::`
  ambiguous with `c10::cuda`; the venv is created from the real interpreter directory because uv's
  junctions are refused by elevated shells (os error 448). FlexGEMM's Triton kernels use
  `triton-windows` (MIT) and are compiled on first use, so the very first generation is slower.
- On Windows the reported "process RAM" is the working set, which also counts the memory-mapped
  checkpoint pages (~6 GiB peak at load instead of ~3 GiB on Linux); it is not extra allocated memory.
- PyTorch TunableOp: ~10% on the sparse-structure stage (fixed shapes), no net gain on the sparse
  stages of new objects; off by default.
- hipBLAS is preferred over hipBLASLt (`TORCH_BLAS_PREFER_HIPBLASLT=0`).
- On ROCm, attention copies q/k/v to contiguous tensors before SDPA (`patches/trellis2-13`, sparse and
  dense paths): they are strided views of the stacked qkv, on which AOTriton is 2.4× slower at 8–16k
  tokens (one call at 10k tokens on the 780M: 421 → 172 ms, bit-identical output). Radeon 780M:
  `1024` serpent horn 7:33 → 6:49 (shape sampling −16%, texture −11%), `512` bowl 4:32 → 4:21. CUDA's
  kernels run at the same speed either way (RTX 3060: 0.94–1.00×), so CUDA keeps the views;
  `TRELLIS_SDPA_CONTIGUOUS=1`/`0` forces either.

## Licensing

This repository is released under the [MIT License](LICENSE). The patches modify MIT-licensed
upstream projects whose notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
For every runtime dependency see [LICENSES_INVENTORY.md](LICENSES_INVENTORY.md). The default stack uses only components with
permissive licenses according to our review (MIT, BSD, Apache-2.0, MPL-2.0, NCSA; DINOv3 under its
own license). This is not legal advice: check for your own use case. Model weights are not included.

## Limitations

- Verified only on a Radeon 780M and an RTX 3060 Laptop GPU (WSL2 and native Windows); other AMD GPUs
  need a different `GPU_ARCH`. AMD on Windows is not supported.
- On 6 GB, objects much larger than the largest one tested (bonsai, 22M faces) may not fit. The
  decoders no longer limit the object size (tiled); the export's CuMesh and BVH buffers now count
  against the same cap, and bonsai's export fits the laptop (4.4 GiB). Its remeshed mesh (54M vertices)
  is what grows with the object now.
- `1536_cascade` untested. No preview/video rendering (nvdiffrec not included).
- Staged mode: the texture stage on external meshes and the photo reprojection are measured on an RTX 3060 with a
  5.0 GiB allocator cap (6 cases) and checked on the 6 GB laptop under native Windows (staged = normal mode byte for
  byte; the face close-up with reprojection within the cap); the Radeon 780M is not yet. The photo reprojection is verified on
  three portraits and earlier, as a prototype, on 24 characters and 4 objects: it can make a face worse where the
  mesh's face differs much from the photo's, and it bakes the photo's lighting into the texture.
- `--remesh-project` is verified on three objects at `512` on an RTX 3060 (CUDA) only.
- The deterministic export is verified with the CUDA build; the ROCm and MSVC builds of `cumesh-07` are
  not yet.
- The meshoptimizer path (50k faces and below) is measured with the CUDA build on an RTX 3060. The ROCm
  build on the Radeon 780M and the native Windows build on the RTX 3060 Laptop pass a smoke test (one
  object, 200k and 20k faces; on the 780M the 200k export is byte-identical to the CuMesh-only build). On trees it keeps more foliage but
  leaves more gaps in it at 10k–20k faces.
- Hidden-surface removal is verified on views from outside (orthographic, 162 directions) on four
  objects; a camera placed inside an object can see the holes it leaves.
- `--one-sided-remesh` is tuned and verified at `512`; at `1024_cascade` it is slow and gains little.
  Without the GPU BVH (cubvh) only its exact step runs, which leaves meshes with holes unchanged.

## Acknowledgments

- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft, and
  [CuMesh](https://github.com/JeffreyXiang/CuMesh) / [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM)
  by Jianfeng Xiang, which already include HIP build paths.
- The CuMesh HIP fixes (`rocprim::tuple`, host-callable `Vec3f`, NVCC-only flags) follow
  [egore/comfyui-trellis2-gguf-rocm](https://github.com/egore/comfyui-trellis2-gguf-rocm);
  [toastmanAu/trellis-2-rocm-comfyui](https://github.com/toastmanAu/trellis-2-rocm-comfyui) documents
  a ComfyUI-based ROCm setup for discrete RDNA3/RDNA4 GPUs.
- The gfx1103 MES reset workaround comes from the reports in
  [ROCm/TheRock#9253](https://github.com/ROCm/TheRock/issues/9253).
- [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and [libigl](https://github.com/libigl/libigl).
