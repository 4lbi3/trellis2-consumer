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
including `1024`, run on a 6 GB laptop GPU.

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

NVIDIA on native Windows (`setup.ps1`):

- NVIDIA driver; CUDA Toolkit 12.4 (the components `nvcc`, `cudart`, `thrust` and the
  cuBLAS/cuSPARSE/cuSOLVER/cuRAND/cuFFT development headers are enough, ~1 GB); Visual Studio Build
  Tools **2019 or 2022** with "Desktop development with C++" (CUDA 12.4 rejects newer MSVC versions);
  `git`; `uv`.
- Verified: the same RTX 3060 Laptop GPU on Windows 11 with Build Tools 2019 (MSVC 14.29).

Both:

- Disk: ~6–11 GB for the environment, 9–14 GB for the models (only those of the chosen pipeline).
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

On native Windows, from PowerShell in a short path (for example `C:\trellis2`; the builds create long
file names):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # venv, CUDA PyTorch, triton-windows, MSVC builds (~10 min)
. .\env.ps1
python download_models.py --pipelines 512
python generate.py IMAGE.png OUT.glb
```

`env.local.ps1` plays the role of `env.local.sh`.

**WSL2**: keep the repository and the models inside the Linux filesystem (e.g. `~/trellis2-rocm`), not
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
  and hidden-surface removal; the UI shows the
  image after background removal, progress, the resulting GLB in an interactive 3D viewer, a download
  button and per-stage time and memory.
- **Gallery**: every GLB under `outputs/` (newest first) with thumbnails; select one to inspect it in
  3D, download it and see the parameters of its run.

The engine is loaded once with all downloaded pipeline types: with streaming, idle models take no RAM
(about 1 GiB for the whole idle app). The 3D viewer renders in the browser of whoever is looking, so
the server does no preview rendering; gallery thumbnails are rendered on the CPU. One generation runs
at a time; further requests wait in a queue. Jobs are saved in `outputs/app/<timestamp>/`
(input, background-removed image, GLB, report, thumbnail). Gradio usage statistics are disabled.
Without `--auth`, anyone who can reach the port can generate: bind to `0.0.0.0` only on trusted networks.

## What changes compared with TRELLIS.2

| Component | Change | Why |
|---|---|---|
| `patches/trellis2-01` | `sdpa` backend for sparse attention | flash_attn/xformers are CUDA-only |
| `patches/trellis2-02` | free decoder and export intermediates | memory peaks |
| `patches/trellis2-03` | BiRefNet in fp16 | 4× faster, half the memory, equivalent masks |
| `patches/trellis2-04` | no `easydict` (LGPL) and `plyfile` (GPL) at runtime | licensing |
| `patches/trellis2-05`, `flexgemm-01` | C++20 on Linux (required by PyTorch 2.15), C++17 on Windows; MSVC fixes (`.template` in a generic lambda, no GCC-only `1e-6d` literals, explicit `int64_t` tensor sizes) | build |
| `patches/cumesh-01` | HIP build; MSVC build (`thrust::tuple`); **cubvh removed**, `cuBVH` on libigl (MPL-2.0) | cubvh derives from instant-ngp (NVIDIA research-only license) |
| `patches/cumesh-02` | free remeshing intermediates | memory peaks |
| `patches/cumesh-03`, `trellis2-06` | split oversized UV clusters before xatlas (`max_chart_faces`) | export time (below) |
| `patches/trellis2-07` | tangent-space normal map of the full-resolution surface + glTF vertex tangents | low-poly output (below) |
| `patches/trellis2-08` | drop the hidden inner surface built by remeshing before the final simplification | face budget (below) |
| `shims/nvdiffrast` | `rasterize`/`interpolate` in pure PyTorch | no HIP port of nvdiffrast's rasterizer, its GL backend needs EGL; non-commercial license |
| `shims/streaming_models.py` | weight streaming (below) | memory on integrated GPUs |
| `engine.py` (used by `generate.py` and `app.py`) | per-pipeline model selection, frozen weights, chunked FP32 LayerNorm, `malloc_trim` | memory |

### Weight streaming

On an APU the CPU and GPU share RAM: the original `low_vram` mode keeps every weight in RAM and makes a
copy in GPU memory while a model runs. With streaming, models are built without random initialization
and without weights ("meta" tensors, zero memory); when the pipeline calls `.to(cuda)` the weights are
read from the `.safetensors` file straight into GPU memory (≈0.5 s for 2.4 GiB from the page cache) and
`.cpu()` frees them. Buffers computed at construction stay resident; if a parameter were missing from
the file, the original loader is used instead.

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
- A pair of boots at `512`: generation 4:28 (the same image at `1024` took 40 minutes), export ~20 s.
  At 20k faces with the normal map, seams, wrinkles and laces are sharper than at 100k faces without
  it, in a 2.4 MB GLB.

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

For low-poly assets `512` is usually enough: the extra detail of `1024` is mostly lost in the
simplification. Generation time depends on the object: objects that fill more of the volume produce
more voxels, and the cost of the attention layers grows faster than linearly with their number.

## Verification

- Streaming: every tensor of all 8 checkpoints identical to the original loader; a flow model's output
  bit-identical.
- `shims/nvdiffrast`: coverage and triangle ids identical to a brute-force reference rasterizer.
- libigl BVH vs cubvh on ~8M real queries (`compare_bvh.py`): distances identical within 6e-8.
- BiRefNet vs RMBG-2.0 on 16 images (`compare_rembg.py`): mean IoU 0.988.
- GLBs from identical runs differ slightly with the original code too (non-deterministic GPU operations).

## Performance notes

- Sampling is compute-bound: the 780M runs at ~2.4–2.5 GHz of 2.6 max, ~47 W, up to 90 °C. The RTX
  3060 Laptop draws 52–76 W and throttles at 88–93 °C (mean SM clock 0.7–1.5 GHz): cooling matters.
- On NVIDIA, SDPA uses PyTorch's own flash/memory-efficient kernels; no flash-attn build is needed.
  PyTorch's Windows wheels have no FlashAttention kernel: SDPA uses the memory-efficient or cuDNN
  kernels instead, at the same overall speed here.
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

## Licensing

This repository is released under the [MIT License](LICENSE). The patches modify MIT-licensed
upstream projects whose notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
For every runtime dependency see [LICENSES_INVENTORY.md](LICENSES_INVENTORY.md). The default stack uses only components with
permissive licenses according to our review (MIT, BSD, Apache-2.0, MPL-2.0, NCSA; DINOv3 under its
own license). This is not legal advice: check for your own use case. Model weights are not included.

## Limitations

- Verified only on a Radeon 780M and an RTX 3060 Laptop GPU (WSL2 and native Windows); other AMD GPUs
  need a different `GPU_ARCH`. AMD on Windows is not supported.
- `1536_cascade` untested. No preview/video rendering (nvdiffrec not included).
- Hidden-surface removal is verified on views from outside (orthographic, 162 directions) on four
  objects; a camera placed inside an object can see the holes it leaves.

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
